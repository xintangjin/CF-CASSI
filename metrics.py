"""Floating point metrics and the archived quantized KAIST protocol."""
import math
import h5py
import numpy as np
import torch
from torch.nn import functional as F


def metric_values(pred, truth, data_range, eps):
    error = pred - truth
    mse = error.square().mean().clamp_min(1e-12)
    dot = (pred * truth).sum(1)
    norm_pred, norm_truth = pred.square().sum(1).sqrt(), truth.square().sum(1).sqrt()
    valid = norm_truth > 1e-12
    cosine = dot / (norm_pred * norm_truth).clamp_min(1e-20)
    angles = cosine.clamp(-1, 1).acos()
    # A zero prediction against a nonzero reference has undefined direction;
    # assign pi/2 rather than falsely treating it as a perfect spectrum.
    angles = torch.where(norm_pred > 1e-12, angles, torch.full_like(angles, math.pi / 2))
    channels = pred.shape[1]
    axis = torch.arange(11, device=pred.device, dtype=pred.dtype) - 5
    kernel = torch.exp(-axis.square() / (2 * 1.5 ** 2))
    kernel = kernel / kernel.sum()
    vertical = kernel.view(1, 1, 11, 1).expand(channels, 1, 11, 1)
    horizontal = kernel.view(1, 1, 1, 11).expand(channels, 1, 1, 11)
    def blur(value):
        return F.conv2d(F.conv2d(value, horizontal, groups=channels), vertical, groups=channels)
    mu_p, mu_t = blur(pred), blur(truth)
    var_p, var_t = blur(pred.square()) - mu_p.square(), blur(truth.square()) - mu_t.square()
    cov = blur(pred * truth) - mu_p * mu_t
    c1, c2 = (.01 * data_range) ** 2, (.03 * data_range) ** 2
    ssim = ((2 * mu_p * mu_t + c1) * (2 * cov + c2) /
            ((mu_p.square() + mu_t.square() + c1) * (var_p + var_t + c2)))
    return {"psnr_db": float(10 * torch.log10(data_range ** 2 / mse)), "rmse": float(mse.sqrt()), "ssim": float(ssim.mean()),
            "sam_rad": float(angles[valid].mean()) if valid.any() else None,
            "sam_valid_pixel_fraction": float(valid.float().mean()),
            "mrae": float((error.abs() / truth.abs().clamp_min(eps)).mean())}


def legacy_curve_reference(path, knots):
    with h5py.File(path) as source:
        raw = np.asarray(source["curve"], dtype=np.float32)
    if raw.shape != (4, 27, 256, 256):
        raise RuntimeError(f"Unexpected Truth_curve shape {raw.shape} in {path}")
    coeff = torch.from_numpy(raw).to(knots.device).permute(3, 2, 1, 0)
    h = knots.diff()
    values = []
    for i in range(27):
        t = torch.linspace(0, h[i], steps=11, device=knots.device)
        a, b, c, d = coeff[:, :, i].unbind(-1)
        values.append(((d[..., None] * t + c[..., None]) * t + b[..., None]) * t + a[..., None])
    return torch.cat(values, -1).permute(2, 0, 1)[None]


def legacy_psnr(pred, ref):
    """Exact old torch_psnr order: round(*256), per-band PSNR, mean bands."""
    p = torch.round(pred * 256)
    r = torch.round(ref * 256)
    mse = (p - r).square().mean((-2, -1))
    per_band = torch.where(mse == 0, torch.full_like(mse, 45.),
                           10 * torch.log10((255. * 255.) / mse.clamp_min(1e-30)))
    return float(per_band.mean())


def legacy_ssim(pred, ref):
    """Same 11x11 Gaussian, zero padding and constants as old ssim_torch.py."""
    channels = pred.shape[1]
    x = torch.arange(11, device=pred.device, dtype=pred.dtype) - 5
    one = torch.exp(-x.square() / (2 * 1.5 ** 2))
    one = one / one.sum()
    window = torch.outer(one, one).view(1, 1, 11, 11).expand(channels, 1, 11, 11)
    def blur(value):
        return F.conv2d(value, window, padding=5, groups=channels)
    m1, m2 = blur(pred), blur(ref)
    v1, v2 = blur(pred.square()) - m1.square(), blur(ref.square()) - m2.square()
    cov = blur(pred * ref) - m1 * m2
    ssim = ((2 * m1 * m2 + .01 ** 2) * (2 * cov + .03 ** 2) /
            ((m1.square() + m2.square() + .01 ** 2) * (v1 + v2 + .03 ** 2)))
    return float(ssim.mean())
