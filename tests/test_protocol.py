from pathlib import Path
import tempfile
import unittest

import h5py
import numpy as np
from scipy.interpolate import CubicSpline
import torch

from architecture.CoSF import evaluate_spectrum, m2abcd
from data import Patches, load_split, measure
from evaluate import subsets, summarize
from spectral import boundary_residuals, natural_dense, natural_coefficients, objective, wavelengths
from train import schedule


class ProtocolTests(unittest.TestCase):
    def test_frozen_splits_and_queries(self):
        for dataset, sizes in (("cave", [185, 20]), ("lib", [488, 10, 15])):
            spec = load_split(dataset)
            keys = ("train", "validation") if dataset == "cave" else ("train", "val", "test")
            self.assertEqual([len(spec[k]) for k in keys], sizes)
            knots, queries = wavelengths(dataset, spec, "cpu")
            groups = list(subsets(dataset, spec).values())
            torch.testing.assert_close(queries[groups[0]], knots)
            self.assertFalse(set(groups[0]).intersection(groups[1]))
            torch.testing.assert_close(queries[sorted(groups[0] + groups[1])], queries[groups[2]])
            self.assertEqual(len(torch.unique(queries[groups[2]])), len(groups[2]))
            self.assertEqual([len(v) for v in groups], [28, 243, 271, 297] if dataset == "cave" else [26, 175, 201])

    def test_natural_reference_and_gradients(self):
        for dataset in ("cave", "lib"):
            x, q = wavelengths(dataset, load_split(dataset), "cpu")
            x, q = x.double(), q.double()
            y = torch.randn(1, len(x), 2, 3, dtype=torch.float64, requires_grad=True)
            target = CubicSpline(x.numpy(), y.detach().numpy(), bc_type="natural", axis=1)(q.numpy())
            pred = natural_dense(y, x, q)
            np.testing.assert_allclose(pred.detach().numpy(), target, atol=1e-10)
            pred.sum().backward()
            self.assertTrue(torch.isfinite(y.grad).all())
            coef = natural_coefficients(y.permute(0, 2, 3, 1), x)
            for v in boundary_residuals(coef, x).values():
                self.assertLess(float(v.detach().abs().max()), 1e-10)

    def test_learned_cubic_and_loss(self):
        x = torch.tensor([410., 413., 421., 430.], dtype=torch.float64)
        y = torch.tensor([.1, .2, .3, .4], dtype=x.dtype).reshape(1, 4, 1, 1)
        m = torch.randn(1, 1, 1, 4, dtype=x.dtype, requires_grad=True)
        coef = m2abcd(y.permute(0, 2, 3, 1), m, x.diff())
        q = x[[3, 0, 1, 1, 2]]
        torch.testing.assert_close(evaluate_spectrum(y, coef, x, q), y[:, [3, 0, 1, 1, 2]])
        with self.assertRaises(ValueError):
            evaluate_spectrum(y, coef, x, [409.])
        dense = evaluate_spectrum(y, coef, x, [412., 417.])
        objective(y, dense, coef, y, torch.zeros_like(dense), x, "lib").backward()
        self.assertGreater(float(m.grad.abs().sum()), 0.)

    def test_shift_and_mask(self):
        for count in (26, 28):
            nodes = torch.zeros(2, count, 3, 4)
            nodes[:, -1, 1, 2] = 1
            y = measure(nodes, torch.full((3, 4), .25))
            self.assertEqual(tuple(y.shape), (2, 3, 4 + 2*(count-1)))
            self.assertTrue(torch.all(y[:, 1, 2*count] == .25))
            self.assertEqual(float(y.sum()), .5)

    def test_lib_native_layout_and_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Patches(Path(tmp), "lib", Path(tmp)/"cache")
            name = p.split["train"][0]
            src = p.source("train", name)
            src.parent.mkdir()
            with h5py.File(src, "w") as f:
                grid = np.array(p.split["wavelengths_nm"])
                f["wavelengths_all"] = grid
                f["wavelengths_choose"] = grid[::8]
                a = f.create_dataset("spectral_gt", (204, 512, 512), dtype="f", chunks=(1, 32, 32))
                a[200, 22, 11] = .75
            patch = p.patch("train", name, 10, 20)
            self.assertEqual(patch.shape, (201, 256, 256))
            self.assertEqual(patch[200, 1, 2].item(), .75)
            _, dst = p.paths("train", name)
            dst.parent.mkdir(parents=True)
            mm = np.lib.format.open_memmap(dst, mode="w+", dtype=np.float32, shape=p.shape)
            mm[200, 11, 22] = .75
            mm.flush()
            torch.testing.assert_close(p.patch("train", name, 10, 20), patch)

    def test_refinement_keeps_adam_moments(self):
        p = torch.nn.Parameter(torch.ones(1))
        opt = torch.optim.Adam([p], lr=4e-5)
        first = schedule(opt, 300)
        for _ in range(215):
            opt.zero_grad()
            p.sum().backward()
            opt.step()
            first.step()
        moment = opt.state[p]["exp_avg"].clone()
        second = schedule(opt, 86, restart=True)
        self.assertEqual(opt.state[p]["step"].item(), 215)
        torch.testing.assert_close(moment, opt.state[p]["exp_avg"])
        self.assertEqual(opt.param_groups[0]["lr"], 1e-5)
        for _ in range(86):
            opt.step()
            second.step()
        self.assertAlmostEqual(opt.param_groups[0]["lr"], 1e-6)

    def test_file_weighted_metric(self):
        rows = [dict(scene=s, psnr_db=v, ssim=1, sam_rad=0, mrae=0, rmse=0)
                for s, v in (("a", 20), ("a", 24), ("b", 30))]
        files = summarize(rows, ("scene",))
        self.assertEqual(summarize(files, ())[0]["psnr_db"], 26)


if __name__ == "__main__":
    unittest.main()
