# CF-CASSI · CoSF-3stg

Training and evaluation for **Continuous Spectral Representation for Coded Aperture Snapshot Spectral Imaging Reconstruction**.

The three-stage model reconstructs discrete bands from a coded measurement. A single parameter estimation module (PEM) after the last denoiser produces a piecewise cubic spectrum. The backbone and PEM train jointly. Once the model has produced the coefficients, you can query additional wavelengths without running the backbone again.

| Experiment | Encoded bands | Evaluation grid | Model selection |
|---|---:|---|---|
| CAVE training → KAIST test | 28 | 297 stored samples, 271 distinct wavelengths | 20 held-out CAVE files |
| LIB-HSI | 26 | 201 native measured bands, including 175 outside the encoded set | 10 held-out LIB-HSI files |

Both experiments simulate a CASSI measurement with a mask and a two-pixel shift between encoded bands. LIB-HSI supplies real measured reference spectra. KAIST dense targets are spline-derived. The repository contains source code and split lists. Obtain the data separately. Pretrained weights and generated predictions are excluded.

## 1. Install and check

Run all commands from the repository root in Bash on Linux. Full training and inference use one NVIDIA GPU. The evaluation and smoke tests were run on an RTX 3090 with Python 3.10, PyTorch 2.11.0+cu128 and Mamba 2.3.2.post1. Use a compatible CUDA toolkit and compiler if Mamba builds from source.

```bash
git clone https://github.com/xintangjin/CF-CASSI.git
cd CF-CASSI
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip install --no-build-isolation 'mamba-ssm==2.3.2.post1'
python -m unittest discover -s tests -v
```

To test the entire training loop without downloading any data, run the opt-in CUDA test. It uses synthetic inputs, temporary checkpoints, validation, and a second step after restoring the first checkpoint for both spectral grids.

```bash
CUDA_VISIBLE_DEVICES=0 COSF_GPU_TEST=1 python -m unittest discover -s tests -v
```

## 2. CAVE training and KAIST evaluation

Use the **cave_1024_28** and **TSA_simu_data** packages listed in the [MST simulation data instructions](https://github.com/caiyuanhao1998/MST#readme). Set the data root to the directory containing both folders. The default layout is shown below.

```text
data/cave/
├── cave_1024_28/scene1.mat ... scene205.mat
└── TSA_simu_data/
    ├── mask.mat
    ├── mask_3d_shift.mat
    ├── Truth/scene01.mat ... scene10.mat
    └── Truth_curve/scene01_curve.mat ... scene10_curve.mat   (optional)
```

Training files contain `img_expand` or `img` with shape 1024 × 1024 × 28. We divide these values by 65536. KAIST test files contain `img` of shape 256 × 256 × 28 in the original normalized units. The mask keys are `mask` and `mask_3d_shift`. [The frozen split](splits/cave.json) assigns 185 files to training and 20 to validation, before cropping. Files above ID 205 are ignored. File IDs are disjoint. Independence of the original source scenes underlying the processed files has not been verified.

```bash
export CUDA_VISIBLE_DEVICES=0
CAVE=data/cave
python train.py cave --data-root "$CAVE" --cache cache --prepare-only
python train.py cave --data-root "$CAVE" --cache cache --output runs/cave \
  --seed 3407 --epochs 300 --samples 500 --batch-size 4 --eval-every 5
python evaluate.py cave --data-root "$CAVE" --checkpoint runs/cave/best_val.pth \
  --report runs/kaist-test
```

The optional cache needs about 23 GiB. Skip the first Python command to read MAT files directly. Each epoch uses 500 random training crops, or 125 optimizer steps at batch size four. Adam starts at 0.0004 and follows a 300-epoch cosine schedule. Validation averages four corner crops per validation file. Training and checkpoint selection never read KAIST test scenes. For the noise-augmented variant, add `--noise-30` to training and choose a separate output directory. Each batch then receives 30 dB Gaussian measurement noise with probability 0.5.

**Reading the scores.** The 27 intervals each store 11 samples, including both endpoints. There are 26 repeated endpoints and 243 strictly interior coordinates. The standard report uses floating-point predictions and natural cubic targets on the 28, 243, 271 and 297 subsets. The separate `legacy_kaist.csv` rounds predictions and references after multiplying by 256, uses a peak of 255, assigns 45 dB to exact bands and averages per-band PSNR. To use the original stored coefficient files for the legacy dense scores, run this alternative command.

```bash
python evaluate.py cave --data-root data/cave --checkpoint runs/cave/best_val.pth \
  --truth-curve data/cave/TSA_simu_data/Truth_curve --report runs/kaist-stored
```

The optional legacy files contain an HDF5 dataset `curve` of shape [4, 27, 256, 256]. Without them the script generates natural cubic references. Keep the two scoring conventions separate.

## 3. LIB-HSI training and evaluation

Start from the [LIB-HSI dataset](https://researchdata.edu.au/lib-hsi-rgb-building-facades/2006456). These commands expect the prepared MATLAB v7.3 cubes used in this experiment. The raw distribution may use another layout. [splits/lib.json](splits/lib.json) gives the exact file stems, wavelength grid in nm and zero-based indices.

```text
data/lib/
├── mask.mat
├── train/*.mat    (488 files)
├── val/*.mat      (10 files)
└── test/*.mat     (15 files)
```

Use the same 256 × 256 mask as in CAVE. Each cube must expose the following fields through h5py.

| Field | Shape or length | Interpretation |
|---|---|---|
| `spectral_gt` | [204, 512, 512] | Native band, column, row. Keep the original numerical scale. |
| `wavelengths_all` | 201 | Known coordinates for channels 0 through 200 |
| `wavelengths_choose` | 26 | Coordinates at indices 0, 8, …, 200 |

The three trailing channels have no wavelength coordinates in the experiment metadata. The 175 non-measurement bands contribute to dense training supervision. Files are disjoint across splits. Building or acquisition-sequence independence has not been established.

```bash
export CUDA_VISIBLE_DEVICES=0
LIB=data/lib
python train.py lib --data-root "$LIB" --cache cache --prepare-only
python train.py lib --data-root "$LIB" --cache cache --output runs/lib \
  --seed 3407 --samples 5000 --batch-size 1 --eval-every 5
python evaluate.py lib --data-root "$LIB" --checkpoint runs/lib/best_val.pth \
  --report runs/lib-test --same-nodes
```

The optional training and validation cache needs about 98 GiB. The default LIB schedule follows the archived run. Train through epoch 215 on the first 215 steps of a 300-epoch cosine schedule starting at 0.00004. At epoch 216 keep the model and Adam moments and start an 86-epoch cosine cycle at 0.00001. The final epoch is 301. The original run selected epoch 215 at the transition. The release fixes this transition in advance for repeatability. **Omit `--epochs` on LIB to use this schedule.** An explicit epoch count selects a single cosine cycle.

Evaluation uses four non-overlapping 256 × 256 patches per file. The optional `--same-nodes` comparison evaluates linear, natural cubic and PCHIP interpolation on exactly the same 26 reconstructed nodes. It runs the backbone once per patch and checks the knot error before reporting.

## 4. Checkpoints, resuming and outputs

Both runs use random 256 × 256 crops, rotations and flips, float32, Adam with betas (0.9, 0.999) and a minimum learning rate of 0.000001. The objective sums node Charbonnier loss (epsilon 0.001), dense L1, absolute jumps in value and the first two derivatives, and the two absolute endpoint curvatures. A small first-derivative jump can remain.

The trainer evaluates validation PSNR at epoch 1, every five epochs by default, and at the final epoch. The run directory contains `config.json`, `train.jsonl`, `last.pth` and `best_val.pth`. To continue from the last completed epoch, repeat the training command with `--resume`. Keep the same settings, masks, split and source files. For a planned pause, add `--stop-after 1` to the first invocation and remove that option on resume.

```bash
python train.py cave --data-root data/cave --cache cache --output runs/cave \
  --seed 3407 --epochs 300 --samples 500 --batch-size 4 --eval-every 5 --resume
python train.py lib --data-root data/lib --cache cache --output runs/lib \
  --seed 3407 --samples 5000 --batch-size 1 --eval-every 5 --resume
```

Use a new report directory for each evaluation. `per_patch.csv`, `per_scene.csv`, `summary.csv` and `protocol.json` preserve the aggregation and checkpoint identity. Add `--save-predictions` to export the predicted cube, reconstructed nodes, local cubic coefficients and wavelengths as NumPy archives. Standard PSNR uses peak 1 and patch MSE. SSIM uses an 11 × 11 Gaussian window, SAM is in radians and MRAE is a ratio with a denominator floor of 0.000001. We average patches within a file and then weight files equally.

## 5. Querying a trained model

The following example uses one KAIST measurement. Use a checkpoint created by this release or the equivalent three-stage training wrapper. No RGB input is needed.

```python
from pathlib import Path
import torch
from architecture.CoSF import evaluate_spectrum
from data import Patches, masks, measure
from evaluate import load_model
from spectral import wavelengths

data = Patches(Path("data/cave"), "cave")
knots, grid = wavelengths("cave", data.split, "cuda")
raw, mask = masks(data.root, "cave", "cuda")
model, epoch = load_model(Path("runs/cave/best_val.pth"), "cave", data.root, knots, grid)
_, _, scene = next(data.patches("test", "cuda"))
with torch.no_grad():
    nodes, coeff = model(measure(scene, raw), mask, knots.diff())
    images = evaluate_spectrum(nodes, coeff, knots, [500., 523., 600.])
print(images.shape)  # [1, 3, 256, 256]
```

Query wavelengths must lie within the encoded range. The model uses the full detector width to estimate curvature before cropping. Evaluating an existing curve at its knots reproduces the denoised values up to floating-point error. The intermediate stages pass discrete estimates forward.

## Attribution

This implementation builds on the [MST toolbox](https://github.com/caiyuanhao1998/MST), including its DAUHST design. See the [upstream MIT notice](MST-LICENSE.txt) for those portions. We use [Mamba](https://github.com/state-spaces/mamba) and [PyTorch Wavelet Toolbox](https://github.com/v0lta/PyTorch-Wavelet-Toolbox). Please follow the separate dataset terms when obtaining CAVE, KAIST and LIB-HSI.
