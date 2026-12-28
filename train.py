"""Train the three-stage CF-CASSI model on CAVE or native LIB-HSI spectra."""
import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch

from architecture.CoSF import CoSF, evaluate_spectrum
from data import Patches, mask_files, masks, measure, targets
from spectral import objective, wavelengths

# epochs, random training crops per epoch, batch size, initial learning rate
DEFAULTS = {"cave": (300, 500, 4, 4e-4), "lib": (301, 5000, 1, 4e-5)}


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=DEFAULTS)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--output", type=Path, help="Run directory, default runs/<dataset>")
    p.add_argument("--cache", type=Path, help="Optional directory for preprocessed arrays")
    p.add_argument("--prepare-only", action="store_true", help="Build train and validation caches, then exit")
    p.add_argument("--resume", action="store_true", help="Continue the last completed epoch")
    p.add_argument("--epochs", type=int, help="Override the published schedule with a single cosine cycle")
    p.add_argument("--stop-after", type=int, help="Pause after this absolute epoch without changing the schedule")
    p.add_argument("--samples", type=int, help="Crops per epoch, divisible by batch size")
    p.add_argument("--batch-size", type=int)
    p.add_argument("--seed", type=int, default=3407)
    p.add_argument("--eval-every", type=int, default=5)
    p.add_argument("--noise-30", action="store_true", help="CAVE only, apply 30 dB noise to half the training batches in expectation")
    a = p.parse_args()
    n, crops, batch, lr = DEFAULTS[a.dataset]
    a.refine = a.dataset == "lib" and a.epochs is None
    a.epochs = n if a.epochs is None else a.epochs
    a.samples = crops if a.samples is None else a.samples
    a.batch_size = batch if a.batch_size is None else a.batch_size
    a.learning_rate = lr
    a.output = a.output or Path("runs") / a.dataset
    if min(a.epochs, a.samples, a.batch_size, a.eval_every) <= 0 or a.samples % a.batch_size:
        p.error("Positive epochs, samples, batch size and eval interval required. Samples must be divisible by batch size.")
    if a.stop_after is not None and not 1 <= a.stop_after <= a.epochs:
        p.error("--stop-after must be between 1 and the planned epoch count")
    if a.noise_30 and a.dataset != "cave":
        p.error("--noise-30 is for CAVE")
    return a


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_config(args):
    here = Path(__file__).resolve().parent
    files = mask_files(args.data_root, args.dataset) + [here / "splits" / (args.dataset + ".json")]
    return dict(dataset=args.dataset, seed=args.seed, stages=3, epochs=args.epochs,
                samples=args.samples, batch_size=args.batch_size, eval_every=args.eval_every,
                learning_rate=args.learning_rate, noise_30=args.noise_30,
                refine_at_215=args.refine, hashes={p.name: fingerprint(p) for p in files},
                sources={p.name: fingerprint(p) for p in (here/"train.py", here/"architecture/CoSF.py",
                                                         here/"data.py", here/"spectral.py")})


def save(path, state):
    temp = path.with_suffix(".tmp")
    torch.save(state, temp)
    temp.replace(path)


def schedule(optimizer, epochs, restart=False):
    if restart:
        # Retain the model and Adam moments. Reset only the LR and scheduler.
        for group in optimizer.param_groups:
            group["lr"] = group["initial_lr"] = 1e-5
    return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=1e-6)


@torch.no_grad()
def validate(model, data, raw, mask, knots, queries):
    model.eval()
    scores = []
    for _, _, gt in data.patches("val", knots.device):
        sparse, target = targets(data.dataset, data.split, gt, knots, queries)
        nodes, coeff = model(measure(sparse, raw), mask, knots.diff())
        dense = evaluate_spectrum(nodes, coeff, knots, queries)
        mse = (target - dense).square().mean().clamp_min(1e-12)
        score = -10 * torch.log10(mse) if data.cave else 10 * torch.log10(1.0 / mse)
        scores.append(float(score))
    result = float(np.mean(scores))
    if not math.isfinite(result):
        raise RuntimeError("Invalid validation PSNR")
    return result


def train(args):
    data = Patches(args.data_root, args.dataset, args.cache)
    if args.prepare_only:
        return data.prepare()
    if not torch.cuda.is_available():
        raise RuntimeError("Use a CUDA-enabled PyTorch installation and a compatible mamba-ssm build")
    config = make_config(args)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    last, best_path = out / "last.pth", out / "best_val.pth"
    if not args.resume and any(out.iterdir()):
        raise FileExistsError(f"Use a new output directory or --resume: {out}")
    if args.resume and (not last.exists() or not best_path.exists()):
        raise FileNotFoundError("Resume requires last.pth and best_val.pth in the same run directory")
    seed_all(args.seed)
    knots, queries = wavelengths(args.dataset, data.split, "cuda")
    raw, mask = masks(args.data_root, args.dataset, "cuda")
    model = CoSF(dim=len(knots), num_iterations=3).cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, betas=(0.9, 0.999))
    scheduler = schedule(optimizer, 300 if args.refine else args.epochs)
    start, best = 1, -math.inf
    if args.resume:
        state = torch.load(last, map_location="cpu", weights_only=True)
        if config != state["config"]:
            raise ValueError("Resume configuration, split, mask or source code changed")
        model.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        start, best = state["epoch"] + 1, state["best_validation_psnr"]
        print(f"Resuming at epoch {start}, best validation PSNR {best:.6f}", flush=True)
        del state
    else:
        (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        if not data.cave:
            seed_all(args.seed + 12345)

    for epoch in range(start, args.epochs + 1):
        if args.refine and epoch == 216:
            scheduler = schedule(optimizer, 86, restart=True)
        begin = time.perf_counter()
        lr = optimizer.param_groups[0]["lr"]
        model.train()
        rng = np.random.default_rng(np.random.SeedSequence([args.seed, epoch, 103 if data.cave else 101]))
        noise = torch.Generator(device="cuda").manual_seed(args.seed * 100000 + epoch)
        losses = []
        for step in range(1, args.samples // args.batch_size + 1):
            patch = data.batch(rng, args.batch_size, knots.device)
            sparse, target = targets(data.dataset, data.split, patch, knots, queries)
            snr = 30 if args.noise_30 and rng.random() < .5 else None
            y = measure(sparse, raw, snr, noise)
            optimizer.zero_grad(set_to_none=True)
            nodes, coeff = model(y, mask, knots.diff())
            dense = evaluate_spectrum(nodes, coeff, knots, queries)
            loss = objective(nodes, dense, coeff, sparse, target, knots, data.dataset)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at epoch {epoch}, step {step}")
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
            if step == 1 or step % 100 == 0:
                print(f"epoch {epoch} step {step} loss {losses[-1]:.6f}", flush=True)
            del patch, sparse, target, nodes, coeff, dense, loss
        scheduler.step()
        score = None
        if epoch in (1, args.epochs) or epoch % args.eval_every == 0:
            score = validate(model, data, raw, mask, knots, queries)
        improved = score is not None and score > best
        if improved:
            best = score
        state = dict(config=config, epoch=epoch, best_validation_psnr=best, model=model.state_dict(),
                     optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                     torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state())
        if improved:
            save(best_path, state)
        save(last, state)
        row = dict(epoch=epoch, lr=lr, train_loss=float(np.mean(losses)), validation_psnr=score,
                   best_validation_psnr=best, elapsed_s=time.perf_counter() - begin)
        with (out / "train.jsonl").open("a") as stream:
            stream.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)
        if args.stop_after and epoch >= args.stop_after:
            break


if __name__ == "__main__":
    train(parse_args())
