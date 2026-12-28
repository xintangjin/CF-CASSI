"""Spectral grids, natural spline targets and the training objective."""
import torch

from architecture.CoSF import m2abcd, evaluate_spectrum

KNOTS = [453.3, 457.6, 462.1, 466.8, 471.6, 476.5, 481.6, 486.9, 492.4, 498.0,
         503.9, 509.9, 516.2, 522.7, 529.5, 536.5, 543.8, 551.4, 558.6, 567.5,
         575.3, 584.3, 594.4, 604.2, 614.4, 625.1, 636.3, 648.1]


def query_grid(knots):
    return torch.cat([knots[i] + torch.linspace(0, float(knots[i + 1] - knots[i]), 11,
                                                 device=knots.device) for i in range(len(knots) - 1)])


def natural_coefficients(values, knots):
    """One shared tridiagonal system, not one matrix per spatial pixel."""
    h = knots.diff().to(values)
    n = len(knots)
    matrix = torch.zeros(n, n, device=values.device, dtype=values.dtype)
    matrix[0, 0] = matrix[-1, -1] = 1
    i = torch.arange(1, n - 1, device=values.device)
    matrix[i, i - 1], matrix[i, i], matrix[i, i + 1] = h[:-1], 2 * (h[:-1] + h[1:]), h[1:]
    rhs = torch.zeros_like(values)
    rhs[..., 1:-1] = 6 * (values.diff(dim=-1)[..., 1:] / h[1:] - values.diff(dim=-1)[..., :-1] / h[:-1])
    second = torch.linalg.solve(matrix, rhs.reshape(-1, n).T).T.reshape_as(values)
    return m2abcd(values, second, h)


def boundary_residuals(coeff, knots):
    a, b, c, d = coeff.unbind(-1)
    h = knots.diff().to(coeff)
    right0 = ((d * h + c) * h + b) * h + a
    right1 = b + 2 * c * h + 3 * d * h.square()
    right2 = 2 * c + 6 * d * h
    return {"j0": right0[..., :-1] - a[..., 1:],
            "j1_per_nm": right1[..., :-1] - b[..., 1:],
            "j2_per_nm2": right2[..., :-1] - 2 * c[..., 1:],
            "left_curvature_per_nm2": 2 * c[..., 0],
            "right_curvature_per_nm2": right2[..., -1]}


def wavelengths(dataset, split, device):
    if dataset == "cave":
        knots = torch.tensor(KNOTS, device=device)
        return knots, query_grid(knots)
    grid = torch.tensor(split["wavelengths_nm"], device=device, dtype=torch.float32)
    return grid[split["measurement_indices"]], grid


def natural_dense(nodes, knots, queries):
    coeff = natural_coefficients(nodes.permute(0, 2, 3, 1), knots)
    return evaluate_spectrum(nodes, coeff, knots, queries)


def objective(nodes, dense, coeff, target_nodes, target_dense, knots, dataset):
    sparse = ((nodes - target_nodes).square() + 1e-6).sqrt().mean()
    spectral = (dense - target_dense).abs().mean()
    jumps = [v.abs().mean() for v in boundary_residuals(coeff, knots).values()]
    j0, j1, j2, left, right = jumps
    # Preserve the float32 summation order of each training run.
    if dataset == "cave":
        return sparse + spectral + j0 + j1 + (j2 + left + right)
    return sparse + spectral + sum(jumps)
