"""Audio loading: formats soundfile cannot read (M4A/AAC) decode through ffmpeg."""

import subprocess
import unittest

import torch

from irodori_tts.audio_io import load_audio, save_wav

try:
    import imageio_ffmpeg
except ImportError:  # pragma: no cover
    imageio_ffmpeg = None

try:
    import soundfile as sf
except ImportError:  # pragma: no cover
    sf = None


@unittest.skipIf(imageio_ffmpeg is None or sf is None, "needs imageio-ffmpeg and soundfile")
class LoadAudioM4ATest(unittest.TestCase):
    def test_load_audio_reads_m4a_via_ffmpeg(self):
        import tempfile
        from pathlib import Path

        sample_rate = 24000
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            wav_path = save_wav(tmp_dir / "tone.wav", torch.zeros(1, sample_rate // 2), sample_rate)
            m4a_path = tmp_dir / "tone.m4a"
            subprocess.run(
                [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-v", "error", "-i", str(wav_path),
                 str(m4a_path)],
                check=True,
            )
            # The test only means something if soundfile really cannot read M4A.
            with self.assertRaises(Exception):
                sf.read(str(m4a_path))

            wav, sr = load_audio(m4a_path)
            self.assertEqual(sr, sample_rate)
            self.assertEqual(wav.ndim, 2)
            self.assertEqual(wav.shape[0], 1)
            self.assertGreater(wav.shape[1], 0)


if __name__ == "__main__":
    unittest.main()
