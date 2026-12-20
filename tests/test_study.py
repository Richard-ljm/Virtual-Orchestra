import tempfile
import unittest
from pathlib import Path
import json
import numpy as np
import soundfile as sf
from orchestra.data import ROOT, RATE, Clip, manifest, read_stereo, remix
from orchestra.dsp import (BAND, calibrate, check_pair, render, rest_gate, spectrum,
                            statistics, waveform)
from orchestra.evaluation import measurements, regions
from orchestra.experiment import choose_examples
from orchestra.export import audition, blind_set, tracks_for
from orchestra.separator import Woodwinds, estimate

GAINS = {"M1": 0.5, "M2": [0.5]*6}


class StudyTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.x = np.random.default_rng(17).normal(0, 0.1, (RATE, 2)).astype("f")

    def test_split(self):
        clips = manifest(ROOT / "manifest.csv")
        self.assertEqual([sum(c.split == s for c in clips)
                          for s in ("fit", "validation", "test")], [26, 18, 60])
        self.assertFalse(any(c.work == "Mozart" and c.split != "test" for c in clips))

    def test_partition_errors(self):
        src = (ROOT / "manifest.csv").read_text()
        for old, replacement in [("810,822", "763,775"), ("Mozart,test", "Mozart,fit"),
                                 ("30,42", "10,22"), ("t0030", "t0000")]:
            path = self.path / "bad.csv"
            path.write_text(src.replace(old, replacement, 1))
            with self.assertRaises(ValueError):
                manifest(path)

    def test_clarinets_are_summed(self):
        files = {}
        for part, mult in [("Clarinet_1", 2), ("Clarinet_2", -0.5), ("Bass", 1)]:
            files[part] = self.path / (part + ".wav")
            sf.write(files[part], self.x * mult, RATE, subtype="FLOAT")
        b, c = remix(files, Clip("a", "Mozart", "test", 0, 1))
        np.testing.assert_array_equal(b, self.x)
        np.testing.assert_allclose(c, 1.5*self.x)
        with self.assertRaises(ValueError):
            read_stereo(files["Bass"], 0, RATE+1)
        self.assertEqual(read_stereo(files["Bass"], RATE, 8, True).sum(), 0)

    def test_wrong_audio_format(self):
        p = self.path / "wrong.wav"
        for x, rate in [(self.x[:, 0], RATE), (self.x, 44100)]:
            sf.write(p, x, rate)
            with self.assertRaises(ValueError):
                read_stereo(p, 0, 40)

    def test_known_solution_and_stereo_pooling(self):
        x = self.x
        values = calibrate(statistics(x, x * 0.3))
        self.assertAlmostEqual(values["M1"], 0.3, places=5)
        np.testing.assert_allclose(values["M2"], 0.3, atol=1e-6)
        stereo = np.repeat(x[:, :1], 2, axis=1)
        g = calibrate(statistics(stereo, stereo * np.array([0.1, 0.9])))
        np.testing.assert_allclose(g["M2"], 0.5, atol=1e-6)

    def test_bounded_and_empty_bands(self):
        a = calibrate(np.array([[-1, 4, 0, 0, 0, 0], [2, 2, 0, 0, 0, 0]], float))
        np.testing.assert_allclose(a["M2"], [0, 1, .75, .75, .75, .75])
        self.assertEqual(calibrate(np.zeros((2, 6)))["M1"], 0)

    def test_roundtrip_and_same_gain(self):
        x = self.x[:-123]
        np.testing.assert_allclose(waveform(spectrum(x), len(x)), x, atol=3e-7)
        for method, factor in (("M0", 1), ("M1", .5), ("M2", .5), ("full", 0)):
            y, removed = render(x, x, method, GAINS)
            np.testing.assert_allclose(y, factor*x, atol=3e-7)
            check_pair(x, y, removed)
        with self.assertRaises(ValueError):
            check_pair(x, x, x)

    def test_two_distinct_bands(self):
        t = np.arange(RATE) / RATE
        x = np.stack([np.sin(2*np.pi*f*t) for f in (350, 1600)], axis=1).astype("f")
        y, _ = render(x, x, "M2", {"M2": [0, 0, 0, 1, 1, 1]})
        np.testing.assert_allclose(y[5000:-5000, 0], x[5000:-5000, 0], atol=.001)
        self.assertLess(abs(y[5000:-5000, 1]).max(), .001)
        self.assertEqual(BAND[-1], 5)

    def test_active_error_and_rest(self):
        b = np.tile(self.x, (4, 1))
        c = np.zeros_like(b)
        c[:RATE] = self.x
        x = b+c
        masks = regions(c, b)
        self.assertEqual(masks[0].sum(), RATE)
        self.assertFalse(masks[1][:RATE + RATE//2].any())
        scores = measurements(x, b, x-c*.5, c*.5, b*.01, masks)
        self.assertAlmostEqual(scores["improvement_db"], 6.0206, places=4)
        self.assertEqual(scores["rest_change_pct"], 0)
        self.assertAlmostEqual(scores["background_only_change_pct"], 1., places=5)
        zero = np.zeros_like(b)
        scores = measurements(b, b, b, zero, zero, regions(zero, b))
        self.assertIsNone(scores["improvement_db"])
        self.assertFalse(regions(zero, zero)[1].any())

    def test_gate_preserves_entry_and_rest(self):
        gate = rest_gate(6*RATE, 0, 1, 5)
        self.assertTrue((gate[:RATE] == 1).all())
        self.assertTrue((gate[2*RATE:4*RATE] == 0).all())
        self.assertTrue((gate[5*RATE:] == 1).all())
        self.assertLess(np.max(np.abs(np.diff(gate[:, 0]))), .001)

    def test_cache_is_input_specific(self):
        def fake(x, gain):
            return x * gain
        a, _ = estimate(fake, self.x, self.path, "x")
        same, hit = estimate(fake, self.x, self.path, "x")
        changed, _ = estimate(fake, -self.x, self.path, "x")
        self.assertIsNone(hit)
        np.testing.assert_array_equal(a, same)
        np.testing.assert_array_equal(-a, changed)

    def test_level_matched_export_and_blind_order(self):
        tracks = tracks_for(self.x, self.x, GAINS)
        folder = self.path / "samples/example"
        audition(folder, tracks, ["M1", "M2", "full"], dict(**GAINS, sample_rate=RATE))
        meta = json.loads((folder / "metadata.json").read_text())
        self.assertEqual(meta["samples"], RATE)
        blind_set(folder.parent, self.path / "blind")
        for i, name in enumerate(meta["blind_order"], 1):
            samples, rate = sf.read(self.path / f"blind/example/{i}.flac")
            self.assertEqual(rate, RATE)
            np.testing.assert_allclose(samples, .25*tracks[name], atol=1/32768)

    def test_test_results_cannot_select_demos(self):
        rows = [dict(split="validation", id=str(i), method="M2", improvement_db=d,
                     rest_change_pct=i) for i, d in enumerate([0, 3, -1])]
        rows.append(dict(split="test", id="holdout", method="M2", improvement_db=-10,
                         rest_change_pct=999))
        self.assertEqual(set(choose_examples(rows)), {"0", "1", "2"})

    @unittest.skipUnless((ROOT / "models/woodwinds.pth").exists(), "Install the model for inference checks")
    def test_published_model_and_centered_impulse(self):
        import torch
        torch.set_num_threads(4)
        model = Woodwinds(ROOT / "models/woodwinds.pth")
        out = model(self.x)
        self.assertTrue(np.isfinite(out).all())
        self.assertEqual(self.x.shape, out.shape)
        self.assertGreater(np.abs(out).max(), 0)
        model.mask = torch.ones_like
        impulse = np.zeros((7*RATE + 131, 2), dtype="f")
        impulse[[1000, 5*RATE+1000, -500], 0] = 1
        out = model(impulse)
        np.testing.assert_array_equal(np.flatnonzero(out[:, 0] > .8), np.flatnonzero(impulse[:, 0]))
        self.assertEqual(np.max(np.abs(out[:, 1])), 0)
