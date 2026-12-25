"""Tests for fe_utils."""

import os
import struct
import tempfile

from lingvo import compat as tf
from lingvo.core import py_utils
from lingvo.core import test_utils
import numpy as np

from sidlingvo import fe_utils


def _write_pcm16_wav(path: str, sample_rate: int, samples: np.ndarray) -> None:
  """Writes a mono 16-bit PCM WAV file with an explicit RIFF sample rate."""
  data = samples.astype(np.int16).tobytes()
  byte_rate = min(sample_rate * 2, 0xFFFFFFFF)
  with open(path, "wb") as f:
    f.write(b"RIFF")
    f.write(struct.pack("<I", 36 + len(data)))
    f.write(b"WAVEfmt ")
    f.write(struct.pack("<IHHIIHH", 16, 1, 1, sample_rate, byte_rate, 2, 16))
    f.write(b"data")
    f.write(struct.pack("<I", len(data)))
    f.write(data)


class FrontendTest(test_utils.TestCase):

  def test_frontend(self):
    """Test the frontend."""
    input_signal = np.random.randn(1, 16000)
    input_paddings = fe_utils.np.zeros(input_signal.shape[:2])

    fe = fe_utils.get_frontend_layer()
    result = fe.FProp(
        fe.theta,
        py_utils.NestedMap(src_inputs=input_signal, paddings=input_paddings),
    )
    with self.session():
      features = self.evaluate(result.src_inputs[0, :, :, 0])
    self.assertEqual(features.shape, (33, 512))

  def test_get_int_samples_16k(self):
    """Test reading a 16 kHz WAV without resampling."""
    orig_samples = np.arange(1000, dtype=np.int16)
    with tempfile.TemporaryDirectory() as tmpdir:
      wav_path = os.path.join(tmpdir, "audio_16k.wav")
      _write_pcm16_wav(wav_path, 16000, orig_samples)
      samples = fe_utils.get_int_samples(wav_path)
    self.assertEqual(samples.shape, (1, 1000))
    self.assertEqual(samples.dtype, np.int16)
    np.testing.assert_array_equal(samples[0], orig_samples)

  def test_get_int_samples_resamples_valid_rates(self):
    """Test resampling WAV files with valid sample rates."""
    with tempfile.TemporaryDirectory() as tmpdir:
      for sr, expected_len in [(8000, 2000), (44100, 363), (192000, 84)]:
        wav_path = os.path.join(tmpdir, f"audio_{sr}.wav")
        _write_pcm16_wav(wav_path, sr, np.zeros(1000, dtype=np.int16))
        samples = fe_utils.get_int_samples(wav_path)
        self.assertEqual(samples.shape, (1, expected_len))
        self.assertEqual(samples.dtype, np.int16)

  def test_get_int_samples_rejects_invalid_sample_rates(self):
    """Test rejecting WAV sample rates outside [8000, 192000] Hz."""
    with tempfile.TemporaryDirectory() as tmpdir:
      cases = [
          (0, 100),
          (1, 100000),
          (7999, 100),
          (192001, 100),
          (1000000, 100),
      ]
      for sr, num_samples in cases:
        wav_path = os.path.join(tmpdir, f"bad_{sr}.wav")
        _write_pcm16_wav(wav_path, sr, np.zeros(num_samples, dtype=np.int16))
        with self.assertRaisesRegex(
            ValueError, "Unsupported WAV sample_rate"
        ):
          fe_utils.get_int_samples(wav_path)


if __name__ == "__main__":
  tf.test.main()
