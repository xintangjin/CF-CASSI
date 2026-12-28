"""Independent clean evaluation for a validation-selected CoSF-3stg checkpoint."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from scipy.interpolate import PchipInterpolator

from architecture.CoSF import CoSF, evaluate_spectrum
from data import Patches, mask_files, masks, measure, targets
from metrics import legacy_curve_reference, legacy_psnr, legacy_ssim, metric_values
from spectral import natural_dense, wavelengths
from train import fingerprint, seed_all


def subsets(dataset, split):
    if dataset == "cave":
        return {"nodes_28": list(range(0, 297, 11)) + [296],
                "offgrid_243": [i for i in range(297) if i % 11 not in (0, 10)],
                "unique_271": [i for i in range(297) if i == 0 or i % 11],
                "stored_297": list(range(297))}
    indices = split["measurement_indices"]
    return {"measurement_26": indices,
            "nonmeasurement_175": sorted(set(range(201)) - set(indices)),
            "all_native_201": list(range(201))}


def interpolations(nodes, knots, queries):
    yield "natural", natural_dense(nodes, knots, queries)
    left = (torch.searchsorted(knots, queries, right=True) - 1).clamp(0, len(knots)-2)
    t = ((queries - knots[left]) / (knots[left+1] - knots[left]))[None, :, None, None]
    yield "linear", nodes[:, left] * (1-t) + nodes[:, left+1] * t
    y = nodes.permute(0, 2, 3, 1).cpu().numpy()
    p = PchipInterpolator(knots.cpu().numpy(), y, axis=-1)(queries.cpu().numpy())
    yield "pchip", torch.from_numpy(np.ascontiguousarray(p.transpose(0, 3, 1, 2))).to(nodes)


def load_model(path, dataset, root, knots, queries):
    state = torch.load(path, map_location="cpu", weights_only=True)
    config = state["config"]
    if config["stages"] != 3 or config.get("dataset", dataset) != dataset:
        raise ValueError("Expected a matching CoSF-3stg checkpoint")
    checks = config.get("hashes", {})
    for p in mask_files(root, dataset) + [Path(__file__).parent / "splits" / f"{dataset}.json"]:
        if p.name in checks and checks[p.name] != fingerprint(p):
            raise ValueError(f"Changed mask or split: {p}")
    weights = state["model"]
    if "knots" in weights:
        # Original training wrappers store the wavelength buffers and a model prefix.
        for key, expected in (("knots", knots), ("queries", queries)):
            torch.testing.assert_close(weights[key], expected.cpu(), rtol=0, atol=1e-5)
        weights = {k.removeprefix("model."): v for k, v in weights.items() if k not in ("knots", "queries")}
    model = CoSF(dim=len(knots), num_iterations=3).to(knots.device)
    model.load_state_dict(weights, strict=True)
    return model.eval(), state["epoch"]


def write_csv(path, rows):
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows, keys):
    result = []
    for key in sorted({tuple(r[k] for k in keys) for r in rows}):
        selected = [r for r in rows if tuple(r[k] for k in keys) == key]
        row = dict(zip(keys, key))
        for metric in ("psnr_db", "ssim", "rmse", "sam_rad", "mrae"):
            values = [r[metric] for r in selected if r[metric] is not None]
            row[metric] = float(np.mean(values)) if values else None
        result.append(row)
    return result


@torch.no_grad()
def evaluate(args):
    if not torch.cuda.is_available():
        raise RuntimeError("Evaluation requires CUDA")
    seed_all(3407)
    data = Patches(args.data_root, args.dataset)
    knots, queries = wavelengths(args.dataset, data.split, "cuda")
    raw, mask = masks(data.root, data.dataset, knots.device)
    model, epoch = load_model(args.checkpoint, data.dataset, data.root, knots, queries)
    groups = subsets(data.dataset, data.split)
    node_indices = next(iter(groups.values()))
    out = args.report
    out.mkdir(parents=True, exist_ok=False)
    rows, legacy = [], []
    for scene, patch, truth in data.patches("test", knots.device):
        sparse, target = targets(data.dataset, data.split, truth, knots, queries)
        nodes, coeff = model(measure(sparse, raw), mask, knots.diff())
        dense = evaluate_spectrum(nodes, coeff, knots, queries)
        if args.save_predictions:
            np.savez(out / f"{scene}_patch{patch}.npz", nodes=nodes.cpu().numpy(),
                     coefficients=coeff.cpu().numpy(), prediction=dense.cpu().numpy(),
                     knots_nm=knots.cpu().numpy(), queries_nm=queries.cpu().numpy())
        outputs = {"pem": dense}
        if args.same_nodes:
            outputs.update(interpolations(nodes, knots, queries))
        for method, pred in outputs.items():
            if not torch.isfinite(pred).all():
                raise RuntimeError(f"Nonfinite output at {scene}/{patch}/{method}")
            error = (pred[:, node_indices] - nodes).abs().max().item()
            if error > 1e-4:
                raise RuntimeError(f"Knot mismatch at {scene}/{patch}/{method}: {error}")
            for subset, bands in groups.items():
                row = dict(scene=scene, patch=patch, method=method, subset=subset, max_node_error=error)
                row.update(metric_values(pred[:, bands], target[:, bands], 1., 1e-6))
                rows.append(row)
        if data.cave:
            ref = target
            if args.truth_curve:
                ref = legacy_curve_reference(args.truth_curve / f"{scene}_curve.mat", knots)
                if not torch.isfinite(ref).all() or (ref[:, node_indices] - sparse).abs().max() > 2e-5:
                    raise ValueError(f"Stored curve does not match {scene}")
            legacy.append(dict(scene=scene, psnr_28_db=legacy_psnr(dense[:, node_indices], sparse),
                               psnr_297_db=legacy_psnr(dense, ref), ssim_297=legacy_ssim(dense, ref)))
        print(scene, patch, flush=True)
    per_scene = summarize(rows, ("scene", "method", "subset"))
    summary = summarize(per_scene, ("method", "subset"))
    write_csv(out / "per_patch.csv", rows)
    write_csv(out / "per_scene.csv", per_scene)
    write_csv(out / "summary.csv", summary)
    if legacy:
        means = {k: float(np.mean([r[k] for r in legacy])) for k in legacy[0] if k != "scene"}
        write_csv(out / "legacy_kaist.csv", legacy + [dict(scene="mean", **means)])
        print("Legacy KAIST", means)
    metadata = dict(dataset=data.dataset, epoch=epoch, checkpoint_sha256=fingerprint(args.checkpoint),
                    reference="natural cubic" if data.cave else "native spectral_gt[:201]",
                    legacy_reference=("stored curves" if args.truth_curve else "natural cubic") if data.cave else None,
                    scenes=len({r["scene"] for r in rows}), method_names=list(outputs), subsets=groups,
                    knots_nm=knots.tolist(), queries_nm=queries.tolist(), data_range=1.0, mrae_eps=1e-6)
    (out / "protocol.json").write_text(json.dumps(metadata, indent=2) + "\n")
    for r in summary:
        print(r)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=("cave", "lib"))
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True, help="New report directory")
    p.add_argument("--truth-curve", type=Path, help="Optional stored KAIST reference for legacy scores")
    p.add_argument("--same-nodes", action="store_true", help="Also query three fixed interpolants")
    p.add_argument("--save-predictions", action="store_true", help="Store PEM node, coefficient and image tensors")
    options = p.parse_args()
    if options.dataset == "lib" and options.truth_curve:
        p.error("--truth-curve applies only to KAIST")
    evaluate(options)
