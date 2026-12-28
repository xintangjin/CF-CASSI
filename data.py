"""File lists, measurement simulation and optional CPU-side patch caches."""
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import scipy.io
import torch

from spectral import natural_dense

HERE = Path(__file__).resolve().parent


def load_split(dataset):
    spec = json.loads((HERE / "splits" / f"{dataset}.json").read_text())
    keys = ("train", "validation") if dataset == "cave" else ("train", "val", "test")
    names = [name for key in keys for name in spec[key]]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate file ID in the frozen split")
    return spec


def mask_files(root, dataset):
    if dataset == "cave":
        return [root / "TSA_simu_data" / name for name in ("mask.mat", "mask_3d_shift.mat")]
    return [root / "mask.mat"]


def masks(root, dataset, device):
    paths = mask_files(root, dataset)
    raw = torch.tensor(scipy.io.loadmat(paths[0])["mask"], device=device, dtype=torch.float32)
    if raw.shape != (256, 256) or not raw.isfinite().all():
        raise ValueError(f"Invalid mask in {paths[0]}")
    if dataset == "cave":
        shifted = scipy.io.loadmat(paths[1])["mask_3d_shift"]
        if shifted.shape != (256, 310, 28) or not np.isfinite(shifted).all():
            raise ValueError(f"Invalid mask in {paths[1]}")
        phi = torch.tensor(shifted.transpose(2, 0, 1).copy(), device=device, dtype=torch.float32)[None]
    else:
        phi = raw.new_zeros(1, 26, 256, 306)
        for i in range(26):
            phi[:, i, :, i * 2:i * 2 + 256] = raw
    energy = phi.square().sum(1)
    return raw, (phi, torch.where(energy == 0, torch.ones_like(energy), energy))


def measure(nodes, raw, snr=None, generator=None):
    b, c, h, w = nodes.shape
    # Keep the two original reduction orders for reproducible float32 measurements.
    if c == 28:
        shifted = nodes.new_zeros(b, c, h, w + 2 * (c - 1))
        for i in range(c):
            shifted[:, i, :, 2*i:2*i+w] = nodes[:, i] * raw
        y = shifted.sum(1)
    else:
        y = nodes.new_zeros(b, h, w + 2 * (c - 1))
        for i in range(c):
            y[:, :, 2*i:2*i+w] += nodes[:, i] * raw
    if snr is not None:
        noise = torch.randn(y.shape, generator=generator, device=y.device, dtype=y.dtype)
        y = y + y.square().mean((1, 2), keepdim=True).sqrt() * 10**(-snr/20) * noise
    return y


def targets(dataset, split, patch, knots, queries):
    if dataset == "cave":
        return patch, natural_dense(patch, knots, queries)
    return patch[:, split["measurement_indices"]], patch


def check_lib(f, split):
    grid = np.asarray(f["wavelengths_all"]).ravel()
    selected = np.asarray(f["wavelengths_choose"]).ravel()
    if (f["spectral_gt"].shape != (204, 512, 512) or grid.shape != (201,)
            or selected.shape != (26,) or not np.allclose(grid, split["wavelengths_nm"], atol=1e-7, rtol=0)
            or not np.allclose(selected, grid[split["measurement_indices"]], atol=1e-7, rtol=0)):
        raise ValueError(f"Unexpected native cube or wavelength grid in {f.filename}")


class Patches:
    def __init__(self, root, dataset, cache=None):
        self.root = root
        self.dataset = dataset
        self.split = load_split(dataset)
        self.cache = cache
        self.cave = dataset == "cave"
        self.shape = (28, 1024, 1024) if self.cave else (201, 512, 512)
        self.verified = set()

    def source(self, part, name):
        if self.cave:
            return self.root / "cave_1024_28" / f"scene{name}.mat"
        return self.root / part / f"{name}.mat"

    def paths(self, part, name):
        src = self.source(part, name)
        info = src.stat()
        key = hashlib.sha256(f"{src.resolve()}:{info.st_size}:{info.st_mtime_ns}".encode()).hexdigest()
        dst = self.cache / self.dataset / f"{name}_{key}.npy" if self.cache else None
        return src, dst

    def read(self, src, x, y, size):
        if self.cave:
            mat = scipy.io.loadmat(src)
            cube = mat["img_expand" if "img_expand" in mat else "img"]
            if cube.shape != (1024, 1024, 28):
                raise ValueError(f"Unexpected CAVE cube shape in {src}")
            a = cube[x:x+size, y:y+size].astype(np.float32).transpose(2, 0, 1) / 65536.
        else:
            with h5py.File(src) as f:
                if src not in self.verified:
                    check_lib(f, self.split)
                    self.verified.add(src)
                a = f["spectral_gt"][:201, y:y+size, x:x+size].transpose(0, 2, 1)
        return np.ascontiguousarray(a, dtype=np.float32)

    def patch(self, part, name, x, y):
        src, dst = self.paths(part, name)
        if dst is not None and dst.exists():
            image = np.load(dst, mmap_mode="r", allow_pickle=False)
            if image.shape != self.shape or image.dtype != np.float32:
                raise ValueError(f"Invalid cache {dst}")
            a = np.array(image[:, x:x+256, y:y+256], order="C", copy=True)
        else:
            a = self.read(src, x, y, 256)
        if not np.isfinite(a).all():
            raise ValueError(f"Non-finite data in {src}")
        return torch.from_numpy(a)

    def prepare(self):
        if self.cache is None:
            raise ValueError("Specify --cache for prepare")
        (self.cache / self.dataset).mkdir(parents=True, exist_ok=True)
        for part in ("train", "validation" if self.cave else "val"):
            for name in self.split[part]:
                src, dst = self.paths(part, name)
                if not dst.exists():
                    a = self.read(src, 0, 0, self.shape[-1])
                    if not np.isfinite(a).all():
                        raise ValueError(f"Non-finite data in {src}")
                    tmp = dst.with_suffix(".tmp.npy")
                    np.save(tmp, a, allow_pickle=False)
                    tmp.replace(dst)
                self.patch(part, name, 0, 0)
                print(part, name, flush=True)

    def batch(self, rng, count, device):
        patches = []
        for _ in range(count):
            name = rng.choice(self.split["train"])
            x, y = rng.integers(self.shape[-1] - 255, size=2)
            a = self.patch("train", name, int(x), int(y))
            a = torch.rot90(a, int(rng.integers(4)), (-2, -1))
            if rng.integers(2):
                a = a.flip(-1)
            if rng.integers(2):
                a = a.flip(-2)
            patches.append(a)
        return torch.stack(patches).to(device)

    def patches(self, part, device):
        if self.cave and part == "test":
            for i in range(1, 11):
                name = f"scene{i:02d}"
                a = scipy.io.loadmat(self.root / "TSA_simu_data" / "Truth" / (name + ".mat"))["img"]
                if a.shape != (256, 256, 28) or not np.isfinite(a).all():
                    raise ValueError(f"Invalid KAIST scene {name}")
                yield name, 0, torch.tensor(a.transpose(2, 0, 1).copy(), device=device, dtype=torch.float32)[None]
            return
        if self.cave:
            part = "validation"
        d = self.shape[-1] - 256
        for name in self.split[part]:
            for i, (x, y) in enumerate(((0, 0), (0, d), (d, 0), (d, d))):
                yield str(name), i, self.patch(part, name, x, y)[None].to(device)
