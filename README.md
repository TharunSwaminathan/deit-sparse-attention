# When to Trust Block Pooling?

**Evaluating and Combining Sparse Attention Rules in DeiT-Tiny**

Deep Learning final project — Group 2: Tharun Swaminathan Ravi Kumar, Dev Gurung and Jiong Zhang.

We compare four inference-time attention masking strategies on Oxford-IIIT Pet using one fine-tuned, non-distilled DeiT-Tiny checkpoint. The study investigates classification accuracy, approximation fidelity and layer-dependent block-pooling reliability at approximately matched attention sparsity. It does **not** implement an optimized sparse CUDA kernel or demonstrate an inference speedup.

## Results at a glance

All configurations use the same 37-class checkpoint and, for sparse attention, zero-based Transformer layers 3, 6 and 9. We mean-pool Q and K in nonoverlapping 2×2 spatial tiles to form 49 coarse blocks; the mask is expanded to original token pairs, with all CLS interactions retained. The eight frozen sparse configurations were calibrated on validation data at nominal 25% and 50% sparsity (±3 percentage points).

| Method | Test sparsity (%) | Top-1 accuracy (%) | Macro-F1 |
| --- | ---: | ---: | ---: |
| Dense | 0.00 | 91.44 | 0.9126 |
| Unmasked | 0.00 | 91.44 | 0.9126 |
| A_25 | 23.82 | 91.55 | 0.9137 |
| B_25 | 25.79 | 91.55 | 0.9137 |
| C_25 | 24.02 | 91.50 | 0.9131 |
| D_25 | 25.78 | 91.44 | 0.9126 |
| A_50 | 49.91 | 91.55 | 0.9137 |
| B_50 | 53.13 | 91.20 | 0.9101 |
| C_50 | 50.24 | 91.39 | 0.9121 |
| D_50 | 52.09 | 91.22 | 0.9103 |

A = Top-p; B = Top-p + similarity protection; C = Top-p union Top-k; D = hybrid + protection. Sparsity is measured over token pairs including CLS in the three modified layers, not the entire model. B_50 exceeds the test tolerance by 0.134 percentage points; no test-based recalibration was performed. All eight pointwise paired 95% bootstrap intervals include zero; this does not establish statistical equivalence or superiority.

Dense validation accuracy was 93.75%. A_50 could ideally avoid 44.63 MFLOPs/image (about 1.78% of the restricted model-wide matrix-product estimate). Measured median latency on a Tesla T4 was 4.739 ms for dense and 7.834 ms for A_50 (FP32, batch 1). Both QKᵀ and AV remain dense; masking adds overhead. See [official results review](docs/OFFICIAL_TEST_RESULTS_REVIEW.md) and [FLOP analysis](docs/IDEAL_FLOP_ANALYSIS.md).

## 1. Setup

Prerequisites: Git, Python 3.11–3.13 (recommended), and a compatible PyTorch/torchvision installation. CPU is sufficient for tests and a small validation demo; GPU is recommended for full evaluation. Python 3.13 was used in the recorded Windows and Colab runs. Install the CPU or CUDA build appropriate to your machine using the [PyTorch installation selector](https://pytorch.org/get-started/locally/) when necessary. Torch and torchvision must be a compatible pair.

Clone once and create a virtual environment. Run commands from the repository root throughout.

**Windows PowerShell** (activation is optional; explicit interpreter avoids execution-policy issues):

```powershell
git clone https://github.com/TharunSwaminathan/deit-sparse-attention.git
cd deit-sparse-attention
py -3.13 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install --upgrade pip
& $python -m pip install -r requirements.txt
& $python -m pip check
& $python -m pytest -q tests
& $python -m sparse_pet.smoke_test --layers 3,6,9 --device cpu
```

If Python 3.13 is unavailable, use an installed supported Python version to create the environment. For an existing clone, first check `git status`, switch to `main`, and pull with `git pull --ff-only origin main` instead of cloning again.

**Linux/macOS (bash):**

```bash
git clone https://github.com/TharunSwaminathan/deit-sparse-attention.git
cd deit-sparse-attention
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
python -m pytest -q tests
python -m sparse_pet.smoke_test --layers 3,6,9 --device cpu
```

The historical recorded suite passed 56 tests. The smoke test without a checkpoint uses random weights and checks native versus wrapped attention; it does not measure classification accuracy. A clean installation may resolve different dependency versions; run the tests and smoke check before inference.

## 2. Frozen checkpoint and dataset

- Model: `deit_tiny_patch16_224.fb_in1k` (ImageNet-1k pretrained, 37-way classifier).
- Final checkpoint: [`checkpoints/best.pt`](checkpoints/best.pt), the original full fine-tuned model. No retraining is needed. Expected SHA-256: `ca12f33e158e30c08279ff8be5bd5b2a69be75e688a01eee59195fc3f198cb06`.
- Frozen calibration: [`outputs/calibration_64_v4.json`](outputs/calibration_64_v4.json).
- Split manifest: [`outputs/split_manifest.json`](outputs/split_manifest.json). Do not regenerate it.
- [Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/): 2,944 train, 736 validation and 3,669 official test images. Raw images are not tracked. Use the existing dataset root or allow the evaluator to download the official data on the first run. The evaluator initializes both dataset splits, but only runs inference on the selected split.
- Evaluation preprocessing: model-resolved bicubic resize to 248, center crop to 224, ImageNet normalization.

Check the checkpoint before running (portable command; PowerShell users can substitute `& $python` for `python`):

```bash
python -c "import hashlib; from pathlib import Path; p=Path('checkpoints/best.pt'); h=hashlib.sha256(p.read_bytes()).hexdigest(); print(h); assert h=='ca12f33e158e30c08279ff8be5bd5b2a69be75e688a01eee59195fc3f198cb06', 'Checkpoint mismatch'"
```

## 3. Quick run: dense versus sparse on validation only

Run a 32-image functionality demo using the same checkpoint and image order. The first invocation uses `--download` for dataset setup; omit it if the dataset already exists. Results are written to a new local folder, not the archived result files. Do not commit raw images or transient output directories.

**Windows PowerShell** (reuse `$python` from setup):

```powershell
$demo = Join-Path $HOME ("deit-demo-" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $demo | Out-Null
$common = @("-m", "sparse_pet.evaluate", "--checkpoint", "checkpoints/best.pt", "--data-root", "data/downloads", "--manifest", "outputs/split_manifest.json", "--frozen-config", "outputs/calibration_64_v4.json", "--split", "val", "--batch-size", "16", "--workers", "0", "--max-images", "32")
& $python @common --download --variant dense --output "$demo/dense.json" --predictions-output "$demo/dense.csv"
if ($LASTEXITCODE -ne 0) { throw "Dense evaluation failed" }
& $python @common --label A_50 --output "$demo/A_50.json" --predictions-output "$demo/A_50.csv"
if ($LASTEXITCODE -ne 0) { throw "Sparse evaluation failed" }
& $python -m sparse_pet.paired_analysis --input-dir $demo --split val --manifest outputs/split_manifest.json --configurations dense A_50 --repetitions 10000 --seed 42 --output "$demo/paired_analysis.json"
```

**Linux/macOS (bash)** (virtual environment active):

```bash
demo=$(mktemp -d)
common=(-m sparse_pet.evaluate --checkpoint checkpoints/best.pt --data-root data/downloads --manifest outputs/split_manifest.json --frozen-config outputs/calibration_64_v4.json --split val --batch-size 16 --workers 0 --max-images 32)
python "${common[@]}" --download --variant dense --output "$demo/dense.json" --predictions-output "$demo/dense.csv" && \
python "${common[@]}" --label A_50 --output "$demo/A_50.json" --predictions-output "$demo/A_50.csv" && \
python -m sparse_pet.paired_analysis --input-dir "$demo" --split val --manifest outputs/split_manifest.json --configurations dense A_50 --repetitions 10000 --seed 42 --output "$demo/paired_analysis.json"
```

Read `scores.accuracy`, `scores.n` and `diagnostics.realized_sparsity` in the aggregate JSONs, and `comparisons.A_50` in the paired JSON. The recorded demo achieved 29/32 correct for both models (90.625%), 50.37% A_50 sparsity and zero predicted-class disagreements. This small ordered subset covers only four breeds and is not a representative scientific test. The evaluator selects CUDA if available, otherwise CPU. Results may vary with software/hardware. To evaluate the full 736-image validation split, omit `--max-images 32` and use a fresh output directory. Use `--label A_25`, `B_25`, `C_25`, `D_25`, `A_50`, `B_50`, `C_50`, `D_50` for frozen sparse settings; use `--variant dense` or `--variant unmasked` for controls, without `--label`.

## 4. Inspect and reproduce the official results

The completed held-out evaluation is already archived in [`official_test_result.zip`](official_test_result.zip). **No new inference is required to inspect the results or reproduce the paired statistical analysis.** Extract the archive to a fresh directory outside the repository:

```bash
python -m zipfile -e official_test_result.zip ../deit-official-results
python -m sparse_pet.paired_analysis --input-dir ../deit-official-results/raw --split test --manifest outputs/split_manifest.json --repetitions 10000 --seed 42 --output ../deit-official-results/paired_recomputed.json
```

PowerShell: use `& $python` instead of `python` if the environment is not activated. Choose an unused extraction directory if the example directory exists. The archive has ten prediction CSVs, ten aggregate JSONs, paired analysis, provenance, figures, logs, frozen configuration files and a SHA-256 manifest. All 50 listed file hashes and 36,690 predictions were checked in the independent audit.

For a new official run, use the safe launcher dry run first (no inference or download):

```bash
python scripts/run_official_test.py --checkpoint checkpoints/best.pt --data-root data/downloads --output-dir ../deit-new-official-run
```

Actual execution requires an explicit `--execute`, a clean checkout of a genuinely approved full Git revision, `--approved-revision`, a real `--approval-reference` and a fresh output directory outside the repository. Follow [official workflow](docs/OFFICIAL_TEST_WORKFLOW.md); its historical private-checkpoint path can be replaced with `checkpoints/best.pt`. Add `--download` only if needed at execution. Do not retune the test results, change the checkpoint, or regenerate the split. The original executed revision is `b1ebf0736004f8564c26803636467b451cf1ea16`; the later `main` branch contains submission artifacts. The generic recorded approval string is not independent evidence of a dated approval; dataset provenance and dated pre-run approval documentation remain unconfirmed in the audit.

**Colab:** [`final_evaluation.ipynb`](final_evaluation.ipynb) is the reusable notebook (official execution disabled by default). Select a GPU runtime and follow its setup cells. Its default Drive path is `MyDrive/DeiT_Final_Project/checkpoints/best.pt`; copy the verified checkpoint there or set `ORIGINAL_PT` to its actual path. Pin `CHECKOUT_COMMIT` to the intended full revision and supply genuine approval only for a new official run. The notebook is not the executed original; archived logs preserve the original run evidence. Colab-specific modules are supplied by Colab, not required for local CLI evaluation.

### Recorded environment and reproducibility scope

The original November 27 official evaluation used Python 3.13.16, PyTorch 2.14.1+cu130, torchvision 0.29.1+cu130, timm 1.0.31, NumPy 2.4.6 (runtime-reported), scikit-learn 1.6.1, Tesla T4, FP32, batch size 16 and workers 0. `session/package_versions.json` contains package metadata; its NumPy entry (1.26.4) differs from the runtime-reported version. Prefer `session/environment.json` and `raw/run_provenance.json` for the recorded runtime values. These records document the historical environment rather than guarantee an identical installation elsewhere. The portable requirements file is not an exact lockfile. The separate T4 latency benchmark used batch 1, 10 warm-ups and 30 synchronized timed repetitions with diagnostics disabled. The evaluator's optional `--benchmark` flag instead uses 5 warm-ups and 20 repetitions; it is not an exact replay of the historical T4 benchmark.

## 5. Research files and submitted deliverables

| Path | Contents |
| --- | --- |
| [`sparse_pet/`](sparse_pet/) | Training, data loading, attention masking, calibration, evaluation, diagnostics and paired statistics |
| [`tests/`](tests/) | Recorded 56-test regression suite |
| [`outputs/`](outputs/) | Frozen calibration, validation results, diagnostic summaries, split manifest, benchmark and recorded demo outputs |
| [`figures/`](figures/) | Research figures (PNG and PDF) |
| [`docs/`](docs/) | Implementation, scientific analysis and reproducibility instructions |
| [`scripts/`](scripts/) | Official evaluation launcher and research-figure generation |
| [`Group2_FinalProject.pdf.pdf`](Group2_FinalProject.pdf.pdf) | Team report as currently named in the repository |
| [`Presentation/Group2_FinalProject.pptx`](Presentation/Group2_FinalProject.pptx) | Combined team presentation |

Regenerate the validation and diagnostic figures from the saved summaries with `python scripts/make_research_figures.py` (this updates the files in `figures/`). Refer to [block diagnostics](docs/BLOCK_DIAGNOSTICS.md), [paired analysis](docs/PAIRED_ANALYSIS.md), [experimental freeze](docs/EXPERIMENT_FREEZE.md), and [demo runbook](docs/DEMO_RUNBOOK.md) for details. Older kickoff, starter and Colab handoff documents describe earlier stages; use this README and the frozen artifacts for current reproduction rather than their pilot settings.

## 6. Limitations and sources

One dataset, architecture and checkpoint; independently calibrated parameters and unequal realized budgets limit causal comparisons. Block diagnostic observations are correlated. The bootstrap intervals quantify image-level uncertainty conditional on the checkpoint, not training-seed variation. The prototype demonstrates logical sparsity, not practical GPU acceleration.

- [Vision Transformer (ICLR 2021)](https://arxiv.org/abs/2010.11929)
- [DeiT (ICML 2021)](https://proceedings.mlr.press/v139/touvron21a.html)
- [Oxford-IIIT Pet / Cats and Dogs (CVPR 2012)](https://doi.org/10.1109/CVPR.2012.6248092)
- [SpargeAttention (ICML 2025)](https://proceedings.mlr.press/v267/zhang25ch.html)
- [SpargeAttention2 (arXiv v2)](https://arxiv.org/abs/2602.13515v2)
- [FlashAttention (NeurIPS 2022)](https://proceedings.neurips.cc/paper/2022/hash/67d57c32e20fd0a7a302cb81d36e40d5-Abstract.html)
- [Pretrained timm model](https://huggingface.co/timm/deit_tiny_patch16_224.fb_in1k)

Dataset images are not redistributed here. Respect the original dataset and pretrained model licensing terms. Verify permission for redistribution of trained weights before public release.
