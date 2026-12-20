import contextlib
import io
import tempfile
import unittest
import wave
from pathlib import Path
from unittest import mock

import numpy as np
import pynbs

import preview

RATE = 44100


def tone(path, seconds, lead=0.0):
    """A recording: `lead` s of silence, then `seconds` s of a 441 Hz tone."""
    t = np.arange(int(seconds * RATE)) / RATE
    data = np.concatenate([np.zeros(int(lead * RATE)), 0.5 * np.cos(2 * np.pi * 441 * t)])
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes((data * 32767).astype("<i2").tobytes())


class PreviewTest(unittest.TestCase):
    def render(self, notes, sounds):
        """notes: [(tick at 100 t/s, key)]; sounds: {file name: tone() arguments} -> the rendered samples."""
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            folder = Path(tmp, "sounds")
            folder.mkdir()
            for name, args in sounds.items():
                tone(folder / name, *args)
            song = pynbs.new_file(tempo=100)
            song.notes.extend(pynbs.Note(tick=t, layer=0, instrument=0, key=k) for t, k in notes)
            src, dst = Path(tmp, "a.nbs"), Path(tmp, "a.wav")
            song.save(str(src))
            preview.main([str(src), str(dst), "--sounds", str(folder)])
            with wave.open(str(dst)) as w:
                return np.frombuffer(w.readframes(w.getnframes()), "<i2") / 32767

    def test_notes_sound_when_the_macro_plays_them_and_an_octave_up_is_half_as_long(self):
        out = self.render([(4, 45), (54, 57)], {"F#12.wav": (0.2, 0.1)})

        def heard(a, b):
            return np.abs(out[int(a * RATE):int(b * RATE)]).max(initial=0) > 0.05

        self.assertFalse(heard(0, 0.049))
        self.assertTrue(heard(0.05, 0.051))  # tick 4 -> 0.05 s; the recording's lead-in silence is cut
        self.assertFalse(heard(0.252, 0.549))
        self.assertTrue(heard(0.55, 0.551))
        self.assertAlmostEqual(len(out) / RATE, 0.65, delta=0.002)

    def test_a_note_with_its_own_recording_is_not_pitch_shifted(self):
        out = self.render([(4, 57)], {"F#12.wav": (0.2,), "F#24.wav": (0.3,)})
        self.assertAlmostEqual(len(out) / RATE, 0.35, delta=0.002)

    def test_notes_the_macro_skips_are_silent(self):
        out = self.render([(4, 45), (54, 20)], {"F#12.wav": (0.2,)})
        self.assertAlmostEqual(len(out) / RATE, 0.25, delta=0.002)


class NoNoteBlockStudioTest(unittest.TestCase):
    """Someone else's computer: no ffmpeg and no Note Block Studio."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        for patch in (mock.patch.object(preview, "NBS_DIR", self.tmp / "none"),
                      mock.patch.object(preview.shutil, "which", return_value=None)):
            patch.start()
            self.addCleanup(patch.stop)

    def test_a_wav_is_read_also_in_stereo_and_at_another_rate(self):
        left = np.concatenate([np.zeros(4800), 0.5 * np.cos(2 * np.pi * 441 * np.arange(9600) / 48000)])
        with wave.open(str(self.tmp / "a.wav"), "wb") as w:
            w.setnchannels(2)
            w.setsampwidth(2)
            w.setframerate(48000)
            w.writeframes((np.stack([left, left], 1) * 32767).astype("<i2").tobytes())
        data = preview.decode(self.tmp / "a.wav")
        self.assertAlmostEqual(len(data) / RATE, 0.2, delta=0.001)  # the silence before it is cut
        np.testing.assert_allclose(data[:2000], 0.5 * np.cos(2 * np.pi * 441 * np.arange(2000) / RATE), atol=0.02)

    def test_another_format_says_what_it_needs(self):
        (self.tmp / "a.ogg").write_bytes(b"OggS")
        with self.assertRaisesRegex(RuntimeError, "a.ogg.*16-bit .wav"):
            preview.decode(self.tmp / "a.ogg")

    def test_a_folder_without_recordings_plays_the_games_note(self):
        (self.tmp / "empty").mkdir()
        tone(self.tmp / "F#12.wav", 0.2)
        with mock.patch.object(preview, "STAND_IN", self.tmp / "F#12.wav"), \
                contextlib.redirect_stdout(io.StringIO()):
            samples = preview.load_samples(self.tmp / "empty")
        self.assertAlmostEqual(len(samples[45]) / RATE, 0.2, delta=0.001)

    def test_with_no_recordings_at_all_a_plain_tone_as_long_as_the_games_note_plays(self):
        (self.tmp / "empty").mkdir()
        with mock.patch.object(preview, "STAND_IN", self.tmp / "none.wav"), \
                contextlib.redirect_stdout(io.StringIO()) as said:
            samples = preview.load_samples(self.tmp / "empty")
        self.assertAlmostEqual(len(samples[45]) / RATE, 1.74, delta=0.01)
        self.assertAlmostEqual(len(samples[57]) / RATE, 1.74, delta=0.01)  # every row as long, as in the game
        pitch = np.argmax(np.abs(np.fft.rfft(samples[57]))) * RATE / len(samples[57])
        self.assertAlmostEqual(pitch, 740, delta=2)  # an octave over F#12
        self.assertLessEqual(np.abs(samples[45]).max(), 1)
        self.assertIn("plain tone", said.getvalue())


if __name__ == "__main__":
    unittest.main()
