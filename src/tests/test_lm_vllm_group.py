"""Songs decoded together by the vLLM runtime: each song's requests go to one AsyncLLM from their
own thread. A fake engine stands in for vLLM, so no GPU or model is needed."""

import asyncio
import os
from pathlib import Path
from threading import Barrier, Event, Lock, Thread
import time
import unittest
from unittest.mock import Mock, patch

from acemusic.backend.pytorch.lm import MAX_NUM_SEQS, AceMusicFlashLoopLM, _use_inproc_engine
from acemusic.lm.stages import Cancel, LMStages, Paused

FIRST, LAST, EOS = 1000, 1999, 7


class Output:
    def __init__(self, ids, finish_reason):
        self.token_ids, self.finish_reason, self.stop_reason = ids, finish_reason, None


class Reply:
    def __init__(self, request_id, ids, finished):
        self.request_id, self.finished, self.num_cached_tokens = request_id, finished, 0
        self.outputs = [Output(list(ids), "stop" if finished else None)]


class FakeAsyncLLM:
    """Yields one music token per step per request; records what ran at the same time."""

    def __init__(self, tokens=5, step=0.01):
        self.tokens, self.step = tokens, step
        self.active, self.peak, self.aborted, self.params = set(), 0, [], {}
        self.pauses = self.resumes = 0
        self.paused = asyncio.Event()

    async def generate(self, prompt, sampling, request_id):
        self.params[request_id] = sampling
        self.active.add(request_id)
        self.peak = max(self.peak, len(self.active))
        try:
            ids = []
            for index in range(self.tokens):
                await asyncio.sleep(self.step)
                # Each request's tokens depend on its own seed only, as with vLLM's per-request generators.
                ids.append(FIRST + (sampling["seed"] * 10 + index) % (LAST - FIRST))
                yield Reply(request_id, ids, index == self.tokens - 1)
        finally:
            self.active.discard(request_id)

    async def abort(self, request_id):
        self.aborted.append(request_id)

    async def pause_generation(self, mode, clear_cache):
        self.pauses += 1

    async def resume_generation(self):
        self.resumes += 1

    def shutdown(self):
        pass


class Tokenizer:
    eos_token_id = EOS

    def convert_tokens_to_ids(self, token):
        return {"<|im_end|>": 8}.get(token)


def runtime(engine):
    """The vLLM runtime with its engine replaced; everything else is the real class."""
    model = object.__new__(AceMusicFlashLoopLM)
    model.Sampling = dict
    model.tokenizer = Tokenizer()
    model.first, model.last = FIRST, LAST
    model.context, model.apc, model.split_vocab = 24576, False, False
    model.holding = Lock()
    model._draft_checkpoint = Mock()
    model.start_loop()
    model.engine = engine
    return model


def music_state():
    return {"stage": "music", "prefix": [1, 2, 3], "ids": [], "music_tokens": []}


class VLLMGroupTest(unittest.TestCase):
    def setUp(self):
        self.engine = FakeAsyncLLM()
        self.model = runtime(self.engine)
        self.addCleanup(self.model.close)

    def sample(self, state, seed, cancel=None, events=None):
        cancel = cancel or Cancel(Path("unused"))
        emit = (lambda event, **values: events.append((event, values))) if events is not None else (lambda *a, **k: None)
        return self.model.sample(state, seed=seed, limit=100, cancel=cancel, emit=emit)

    def test_reports_a_batch_size_above_one(self):
        self.assertGreater(AceMusicFlashLoopLM.max_batch, 1)
        self.assertEqual(AceMusicFlashLoopLM.max_batch, MAX_NUM_SEQS)
        self.assertTrue(AceMusicFlashLoopLM.concurrent_rows)

    def test_songs_are_in_flight_together_and_keep_their_own_seed(self):
        states = [music_state() for _ in range(4)]
        results = [None] * 4
        threads = [
            Thread(target=lambda i=i: results.__setitem__(i, self.sample(states[i], seed=i + 1))) for i in range(4)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(self.engine.peak, 4)
        self.assertEqual(results, [("stop", None)] * 4)
        alone = music_state()
        self.sample(alone, seed=2)
        # The same seed gives the same tokens alone as in the group.
        self.assertEqual(alone["ids"], states[1]["ids"])
        self.assertEqual(alone["music_tokens"], states[1]["music_tokens"])
        seeds = sorted(params["seed"] for params in self.engine.params.values())
        self.assertEqual(seeds, [1, 2, 2, 3, 4])
        # Every request carries its own window-penalty settings.
        for params in self.engine.params.values():
            self.assertEqual(params["extra_args"]["ace_window"], 50)

    def test_resumed_stage_history_is_per_request(self):
        resumed = music_state()
        resumed["ids"] = [FIRST] * 3
        fresh = music_state()
        threads = [Thread(target=self.sample, args=(resumed, 1)), Thread(target=self.sample, args=(fresh, 2))]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        history = {params["seed"]: params["extra_args"]["ace_stage_history"] for params in self.engine.params.values()}
        self.assertEqual(history, {1: 3, 2: 0})

    def test_cancel_stops_only_its_own_song(self):
        self.engine.tokens = 40
        cancelled = Cancel(Path("unused"))
        other = music_state()
        events, errors = [], []

        def cancel_after_first_token(event, **values):
            if event == "delta":
                cancelled.set()

        def first():
            try:
                self.model.sample(music_state(), seed=1, limit=100, cancel=cancelled, emit=cancel_after_first_token)
            except Paused:
                errors.append("paused")

        threads = [Thread(target=first), Thread(target=self.sample, args=(other, 2, None, events))]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(errors, ["paused"])
        self.assertEqual(len(other["ids"]), 40)
        # Both requests are aborted on exit (a no-op for the finished one); the paused one first.
        self.assertEqual(len(self.engine.aborted), 2)

    def test_a_pause_holds_the_engine_once_for_the_group(self):
        self.engine.tokens = 20
        self.model.paused_seconds = 0.0
        self.model.controls.hold.set()
        threads = [Thread(target=self.sample, args=(music_state(), seed)) for seed in (1, 2, 3)]
        for thread in threads:
            thread.start()
        while self.engine.pauses == 0:
            pass
        self.model.controls.hold.clear()
        for thread in threads:
            thread.join()
        self.assertEqual((self.engine.pauses, self.engine.resumes), (1, 1))


class ConcurrentRunGroupTest(unittest.TestCase):
    def test_jobs_run_at_once_without_a_row_group(self):
        """With concurrent_rows every job runs ``run`` in its own thread, all at the same time."""
        meeting = Barrier(3, timeout=5)
        seen = Event()

        class Runtime(LMStages):
            concurrent_rows = True
            max_batch = 4

            def run(self, job, emit):
                self.rows.group and seen.set()
                meeting.wait()
                emit("delta", seed=job["options"]["seed"])
                return {"status": "complete"}

        events = []
        jobs = [{"options": {"seed": seed}} for seed in (1, 2, 3)]
        Runtime().run_group(jobs, lambda event, **values: events.append((event, values)))
        self.assertFalse(seen.is_set())
        self.assertEqual(sorted(v["job"] for e, v in events if e == "result"), [0, 1, 2])
        self.assertEqual(sorted((v["job"], v["seed"]) for e, v in events if e == "delta"), [(0, 1), (1, 2), (2, 3)])


class FakeInprocLLMEngine:
    """Fake synchronous vLLM ``LLMEngine`` driven by ``_InprocEngineLoop``."""

    def __init__(self, tokens=5):
        self.tokens = tokens
        self.requests = {}
        self.peak = 0
        self.batch_sizes = []
        self.aborted = []
        self.params = {}

    def add_request(self, request_id, prompt, sampling):
        self.params[request_id] = sampling
        self.requests[request_id] = []
        self.peak = max(self.peak, len(self.requests))

    def has_unfinished_requests(self):
        return bool(self.requests)

    def abort_request(self, request_ids):
        self.aborted.extend(request_ids)
        for rid in request_ids:
            self.requests.pop(rid, None)

    def step(self):
        self.batch_sizes.append(len(self.requests))
        outputs = []
        for rid in list(self.requests):
            ids = self.requests[rid]
            index = len(ids)
            seed = self.params[rid]["seed"]
            ids.append(FIRST + (seed * 10 + index) % (LAST - FIRST))
            finished = len(ids) >= self.tokens
            if finished:
                self.requests.pop(rid, None)
            outputs.append(Reply(rid, ids, finished))
        return outputs


class InprocVLLMGroupTest(unittest.TestCase):
    def setUp(self):
        self.engine = FakeInprocLLMEngine()
        model = object.__new__(AceMusicFlashLoopLM)
        model.Sampling = dict
        model.tokenizer = Tokenizer()
        model.first, model.last = FIRST, LAST
        model.context, model.apc, model.split_vocab = 24576, False, False
        model.loop = None
        model.llm = None
        model.holding = Lock()
        model.paused_seconds = 0.0
        model._draft_checkpoint = Mock()
        model.engine = self.engine
        model.start_inproc_loop()
        self.model = model
        self.addCleanup(self.model.close)

    def sample(self, state, seed, cancel=None):
        cancel = cancel or Cancel(Path("unused"))
        return self.model.sample(state, seed=seed, limit=100, cancel=cancel, emit=lambda *a, **k: None)

    def test_inproc_is_opt_in_by_default(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ACEMUSIC_VLLM_INPROC", None)
            os.environ.pop("ACEMUSIC_VLLM_MULTIPROC", None)
            self.assertFalse(_use_inproc_engine())
        with patch.dict(os.environ, {"ACEMUSIC_VLLM_INPROC": "1"}, clear=False):
            os.environ.pop("ACEMUSIC_VLLM_MULTIPROC", None)
            self.assertTrue(_use_inproc_engine())
        with patch.dict(os.environ, {"ACEMUSIC_VLLM_INPROC": "1", "ACEMUSIC_VLLM_MULTIPROC": "1"}, clear=False):
            self.assertFalse(_use_inproc_engine())

    def test_inproc_batches_concurrent_songs_and_preserves_seeds(self):
        # Hold stepping until all 4 concurrent submissions are registered so the engine
        # deterministically executes a 4-request batch inside engine.step().
        self.model.controls.hold.set()
        states = [music_state() for _ in range(4)]
        threads = [Thread(target=self.sample, args=(states[i], i + 1)) for i in range(4)]
        for thread in threads:
            thread.start()
        deadline = time.monotonic() + 5.0
        while self.engine.peak < 4 and time.monotonic() < deadline:
            time.sleep(0.005)
        self.assertEqual(self.engine.peak, 4)
        self.assertEqual(self.engine.batch_sizes, [])
        self.model.controls.hold.clear()
        for thread in threads:
            thread.join(timeout=5)
        self.assertEqual(max(self.engine.batch_sizes), 4)
        self.assertGreater(self.model.paused_seconds, 0.0)
        alone = music_state()
        self.sample(alone, 2)
        self.assertEqual(alone["ids"], states[1]["ids"])

    def test_inproc_cancel_aborts_with_list_and_leaves_zero_queued_entries(self):
        self.engine.tokens = 40
        cancelled = Cancel(Path("unused"))

        def cancel_first(event, **values):
            if event == "delta":
                cancelled.set()

        with self.assertRaises(Paused):
            self.model.sample(music_state(), seed=1, limit=100, cancel=cancelled, emit=cancel_first)
        # Wait briefly for the async abort command to drain on the inproc thread.
        for _ in range(50):
            if self.engine.aborted:
                break
            time.sleep(0.01)
        self.assertEqual(len(self.engine.aborted), 1)
        self.assertEqual(len(self.model.inproc._queues), 0)


if __name__ == "__main__":
    unittest.main()
