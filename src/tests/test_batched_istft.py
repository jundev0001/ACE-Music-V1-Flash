"""Bit-exactness test for batched stereo inverse STFT in ``AceMusicFlashAudioDecoder``."""

import importlib.util
import unittest

if not importlib.util.find_spec("torch"):
    raise unittest.SkipTest("the PyTorch environment provides torch")

import torch  # noqa: E402
from torch.nn import functional as F  # noqa: E402

from acemusic.backend.pytorch.audio_decoder import AceMusicFlashAudioDecoder  # noqa: E402
from acemusic.backend.pytorch.audio_decoder_model import istft_center_true  # noqa: E402


class BatchedStereoIstftTest(unittest.TestCase):
    def test_batched_stereo_istft_is_bit_identical_to_sequential_channels(self):
        torch.manual_seed(123)
        frames = 16
        spec_frames = frames * 4
        left = torch.randn(1, 2, spec_frames, 2048, dtype=torch.float32)
        right = torch.randn(1, 2, spec_frames, 2048, dtype=torch.float32)
        window = torch.hann_window(4096)

        decoder = object.__new__(AceMusicFlashAudioDecoder)
        decoder.device = torch.device("cpu")
        decoder.half = False
        decoder.chunk = 128
        decoder.samples_per_latent = 1920
        decoder.window = window
        decoder.model = lambda x: (left, right)
        decoder.forward = decoder.model

        latent = torch.zeros(frames, 128, dtype=torch.float32)
        actual = decoder._decode_chunk(latent)

        # Original sequential L/R channel reference.
        ref_channels = []
        for channel in (left, right):
            channel = channel.float()
            spectrum = torch.complex(channel[:, 0], channel[:, 1]).transpose(1, 2)
            spectrum = F.pad(spectrum, (0, 0, 0, 1))
            ref_channels.append(istft_center_true(spectrum, 4096, 480, 4096, window, frames * 1920)[0])
        expected = torch.stack(ref_channels, dim=1)

        self.assertTrue(actual.is_contiguous())
        self.assertEqual(actual.shape, expected.shape)
        self.assertTrue(torch.equal(actual, expected))


if __name__ == "__main__":
    unittest.main()
