import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from orchestra.data import ROOT, Clip, manifest, check_clips
from orchestra.dsp import check_pair, render, spectrum
from orchestra.neural import GainNet, fit, load_net, objective, predict, training_pair


class NeuralTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(4)
        self.x = np.random.default_rng(3).normal(0, 0.05, (24000, 2)).astype("f")

    def test_new_passages(self):
        clips = manifest(ROOT / "manifest.csv")
        self.assertEqual(len(check_clips(clips)), 20)
        with self.assertRaises(ValueError):
            check_clips(clips + [Clip("bad", "Mozart", "test", 12, 24)])

    def test_loss_matches_complex_residual(self):
        x = self.x
        d, c = np.roll(x, 30, axis=0), x * .6
        _, stats = training_pair(x, d, c)
        gains = torch.full((1, len(stats), 6), .45, requires_grad=True)
        loss = objective(gains, torch.from_numpy(stats[None]))
        expected = np.sum(abs(spectrum(c-.45*d))**2) / np.sum(abs(spectrum(x))**2)
        self.assertAlmostEqual(loss.item(), float(expected), places=5)
        loss.backward()
        self.assertTrue(torch.isfinite(gains.grad).all())
        self.assertGreater(gains.grad.abs().sum().item(), 0.)

    def test_render_without_truth(self):
        x = self.x
        net = GainNet()
        self.assertEqual(sum(p.numel() for p in net.parameters()), 1622)
        y, r, g = predict(x, x*.5, net)
        check_pair(x, y, r)
        self.assertTrue(np.isfinite(g).all() and np.all((g>=0) & (g<=1)))
        self.assertEqual(g.shape[1], 6)
        y0, _ = render(x, np.zeros_like(x), "M3", {}, net)
        np.testing.assert_array_equal(x, y0)
        with self.assertRaises(ValueError):
            render(x, x, "M3", {})

    def test_fit_statistics_and_saved_checkpoint(self):
        pair = training_pair(self.x, self.x*.4, self.x*.3)
        dev = training_pair(self.x*10, self.x*.2, self.x*.1)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            net = fit([pair], [dev], p, {})
            np.testing.assert_allclose(net.center.numpy(), pair[0].mean(0), atol=1e-5)
            restored = load_net(p / "m3.pt")
            torch.testing.assert_close(net(torch.zeros(2,30)), restored(torch.zeros(2,30)))

    def test_published_checkpoint(self):
        net = load_net(ROOT / "results/m3.pt")
        a = predict(self.x, self.x*.3, net)[2]
        self.assertTrue(np.isfinite(a).all() and np.std(a, axis=0).max() > 0)
