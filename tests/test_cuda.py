"""Small end-to-end checks. Set COSF_GPU_TEST=1 to run on a CUDA host."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import scipy.io
import torch

from train import parse_args, train


@unittest.skipUnless(os.getenv("COSF_GPU_TEST") == "1", "opt-in CUDA check")
class TrainingSmokeTest(unittest.TestCase):
    def test_save_and_resume(self):
        """Synthetic inputs only. No external data or long training."""
        for dataset in ("cave", "lib"):
            with self.subTest(dataset=dataset), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                out = root / "results"
                c = 28 if dataset == "cave" else 201
                mask_dir = root / "TSA_simu_data" if c == 28 else root
                mask_dir.mkdir(exist_ok=True)
                mask = np.random.default_rng(888).random((256, 256), dtype=np.float32)
                scipy.io.savemat(mask_dir / "mask.mat", {"mask": mask})
                if c == 28:
                    phi = np.zeros((256, 310, 28), np.float32)
                    for i in range(28):
                        phi[:, 2*i:2*i+256, i] = mask
                    scipy.io.savemat(mask_dir / "mask_3d_shift.mat", {"mask_3d_shift": phi})
                argv = ["train.py", dataset, "--data-root", tmp, "--output", str(out),
                        "--epochs", "2", "--batch-size", "1", "--samples", "1"]
                sample = torch.rand(1, c, 256, 256, device="cuda") * .2

                def validation(part, device):
                    self.assertEqual(part, "val")
                    yield "synthetic", 0, sample

                with patch("data.Patches.batch", return_value=sample), \
                     patch("data.Patches.patches", side_effect=validation):
                    with patch("sys.argv", argv + ["--stop-after", "1"]):
                        train(parse_args())
                    self.assertTrue((out/"best_val.pth").exists())
                    with patch("sys.argv", argv + ["--resume"]):
                        train(parse_args())
                state = torch.load(out / "last.pth", map_location="cpu", weights_only=True)
                self.assertEqual(state["epoch"], 2)
                self.assertEqual(state["scheduler"]["last_epoch"], 2)
                self.assertTrue(all(s["step"].item() == 2 for s in state["optimizer"]["state"].values()))
                self.assertTrue(torch.isfinite(torch.tensor(state["best_validation_psnr"])))
