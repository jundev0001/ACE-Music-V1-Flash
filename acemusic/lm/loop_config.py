"""Read the serving depth and the checkpoint's loop boundary configuration."""

import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4


def loop_depth():
    """The weights use two core visits unless launch selects one or three."""
    value = os.environ.get("ACEMUSIC_LOOP_DEPTH", "2")
    if value not in ("1", "2", "3"):
        raise ValueError("ACEMUSIC_LOOP_DEPTH must be 1, 2 or 3")
    return int(value)


def ortho_epsilon(directory):
    """The projection epsilon of orthogonal injection, or None when the config selects additive injection."""
    path = Path(directory) / "config.json"
    config = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    if config.get("injection") != "orthoinj":
        return None
    epsilon = float(config["ortho_eps"])
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError(f"Expected a positive finite ortho_eps in {path}")
    return epsilon


class DraftCheckpoint:
    """A process-owned view of shared draft weights with this target's logical taps."""

    def __init__(self, checkpoint, drafter, depth):
        self.path = None
        self._directory = None
        if drafter is None:
            return
        source = Path(drafter).resolve()
        config_path = source / "config.json"
        if not config_path.is_file():
            return
        config = json.loads(config_path.read_text(encoding="utf-8"))
        taps_by_depth = config.get("target_layer_ids_by_depth", {})
        if ortho_epsilon(Path(checkpoint) / "loop") is None:
            if depth == 2 and not taps_by_depth:
                self.path = source
            return
        taps = taps_by_depth.get(str(depth))
        if taps is None:
            return
        default = config.get("target_layer_ids", [])
        if (
            not taps
            or len(taps) != len(default)
            or any(type(i) is not int or not 0 <= i < 16 + 8 * depth for i in taps)
        ):
            raise ValueError(f"Invalid DSpark taps for depth {depth} in {config_path}")
        logical_layers = 16 + 8 * depth
        if taps == default and config.get("num_target_layers") == logical_layers:
            self.path = source
            return

        # vLLM hashes speculative_config.model into its torch_compile / AOT cache key.
        # A random TemporaryDirectory misses that cache on every launch (~2 min recompile).
        # Keep a deterministic per-depth view inside the drafter folder (ignored by the
        # dotfile skip below), falling back to a temporary directory only if read-only.
        config.update(target_layer_ids=taps, num_target_layers=logical_layers)
        rendered = json.dumps(config)
        persistent = source / f".loop-depth-{depth}"
        try:
            persistent.mkdir(exist_ok=True)
            self._populate_view(source, persistent, rendered)
            self.path = persistent
            return
        except OSError:
            pass

        self._directory = TemporaryDirectory(prefix="acemusic-draft-")
        view = Path(self._directory.name)
        self._populate_view(source, view, rendered)
        self.path = view

    @staticmethod
    def _populate_view(source: Path, view: Path, rendered_config: str):
        expected = set()
        for item in source.iterdir():
            if item.name == "config.json" or item.name.startswith("."):
                continue
            expected.add(item.name)
            link = view / item.name
            target = item.resolve()
            if link.exists() or link.is_symlink():
                try:
                    if link.samefile(target):
                        continue
                except OSError:
                    pass
                link.unlink()
            try:
                link.symlink_to(target, target_is_directory=item.is_dir())
            except FileExistsError:
                if not link.samefile(target):
                    raise
            except OSError:
                # On Windows a file hardlink needs no symlink privilege.
                if not item.is_file():
                    raise
                try:
                    link.hardlink_to(target)
                except FileExistsError:
                    if not link.samefile(target):
                        raise
        for existing in view.iterdir():
            if existing.name == "config.json" or existing.name.startswith(".") or existing.name in expected:
                continue
            if existing.is_dir() and not existing.is_symlink():
                continue
            existing.unlink()
        cfg_file = view / "config.json"
        if not cfg_file.is_file() or cfg_file.read_text(encoding="utf-8") != rendered_config:
            tmp_cfg = view / f".config.{os.getpid()}.{uuid4().hex}.tmp"
            try:
                tmp_cfg.write_text(rendered_config, encoding="utf-8")
                tmp_cfg.replace(cfg_file)
            except OSError:
                tmp_cfg.unlink(missing_ok=True)
                raise

    def close(self):
        """Release this worker's local config after the inference engine exits."""
        if self._directory is not None:
            self._directory.cleanup()
            self._directory = None
