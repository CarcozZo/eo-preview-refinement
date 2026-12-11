# Which Earth Observation Scenes Merit a Second Transmission?

Code and complete numerical results for the English course paper by **yuyang cai**. A service has already sent a preview of every scene, and a classifier has assigned provisional labels. This experiment asks which full JPEGs to request when each batch has a hard byte ceiling. It uses real EuroSAT RGB and UC Merced images, separately trained image classifiers, measured encoded lengths and dataset labels.

## Main result

At a 25% allowance for extra fine-file bytes, predicted net gain per byte reaches **75.24%** on the EuroSAT longitude split, versus **74.52%** for predicted preview error per byte. The paired difference is **+0.72 percentage points**, with a 95% conditional batch-bootstrap interval of **[0.41, 1.02]**. On UC Merced the scores are **78.49%** and **77.86%**, a difference of **+0.63 points [−0.71, 1.79]**. Plain preview uncertainty and raw learned gain both reach 79.13% there.

Three seeds share identical held-out batches. The intervals resample complete batches while keeping paired policies and all seeds together. Every realized payload fits the corresponding ceiling. A separate control drops the early-preview service and sends one JPEG per scene under the same total cap. At the 25% ceiling a classifier trained specifically at the common feasible resolution reaches 81.40% on EuroSAT and 85.00% on UC Merced, with fewer transmitted bytes than the two-stage gain-per-byte policy.

[Full numerical record](results/report/paper-numbers.json) · [All EuroSAT cells](results/eurosat/metrics.csv) · [All UC Merced cells](results/ucmerced/metrics.csv) · [Single-stream controls](results/report/uniform-summary.json) · [Dedicated-scale results by seed](results/report/fixed-rows.tex) · [Study design and ARIS review](research/WORKFLOW.md)

## Replay the published decisions on CPU

Python 3.10.19, NumPy 1.26.4 and pandas 2.3.3 were used for the replay. No GPU or original imagery is needed. From the repository root run

```sh
python src/replay.py
python src/assess_control.py
python src/record.py --verify-only
```

The first command independently rebuilds the 6,624 batch/policy/seed/budget decisions from per-scene scores. It checks label transitions, the exact per-batch hindsight upper bound, selected costs, seed-level totals and every class-level primary result. The second verifies the multiscale single-stream scales, caps, predictions and totals. The third reconstructs the six dedicated-scale results from held-out probabilities and checks that they used identical files and bytes to the multiscale system at 25%. The release includes the numerical probabilities used in the manuscript and all data split IDs. The trained weights can be regenerated with the full training script.

## Reproduce from source images

The full run uses Linux, Python 3.10, Bash, curl and a CUDA GPU with bfloat16 support. The original environment used PyTorch 2.12.0.dev20260407+cu128 and cuDNN 9.2. The complete numerical environment is in [the environment record](results/report/environment.json). In a Python environment with a CUDA-enabled PyTorch build and the packages in `requirements.txt`, run

```sh
bash reproduce.sh /path/to/new-run
```

The script downloads and verifies both pinned RGB archives, builds the paired JPEGs, trains the image models from scratch, fits the routers, and regenerates the reports and figures. It writes to the chosen directory. The original experiments ran each dataset on its own RTX 5090. The script also works sequentially on one supported GPU. The released scores give a deterministic replay target across platforms. Retraining can vary with software and numerical kernels.

## Reading the files

| Path | Contents |
| --- | --- |
| `research/PROTOCOL.md` | Main question, splits, budgets, targets, seeds, packing and inference specified before test scoring |
| `research/SINGLE_STREAM.md`, `research/FIXED_SCALE.md` | Timing and rationale of the two additional controls |
| `results/{dataset}/manifest.csv.gz` | Stable image ID, label, split, pixel hash and actual JPEG lengths |
| `results/{dataset}/seed*/` | Calibration and test probabilities, per-image test scores and model-fit histories |
| `results/{dataset}/batches.csv.gz` | Per-batch exact repairs, harms, caps, selections, costs and accuracy counts |
| `results/{dataset}/classes.csv` | Three-seed class-level records for the two prespecified primary rankings |
| `results/{dataset}/single-stream/`, `fixed-scale/` | Further controls, predictions and costs |
| `results/report/` | Machine-readable summaries, paper table bodies and vector figures |
| `research/SHA256SUMS` | Content hashes of the published experiment scripts and synchronized results |

The charged payload comprises complete JPEGs plus one four-byte fine-length field for each image preview. A fine-file allowance of 25% is a fraction of candidate fine JPEG bytes. It is distinct from the fraction of images requested. These are offline scene-recognition and payload measurements. The experiment does not estimate link latency or spacecraft energy.

## Data, related work and workflow

EuroSAT is described by Helber et al. and uses TorchGeo's longitude-based partition. UC Merced is the original Yang and Newsam aerial dataset with a class-stratified, exact-content-deduplicated split. Image files are obtained from their public mirrors during reproduction. [EuroSAT paper](https://doi.org/10.1109/JSTARS.2019.2918242) · [EuroSAT pinned files](https://huggingface.co/datasets/torchgeo/eurosat/tree/68508cef507a0dca26a913adda91d5fc60b28d89) · [UC Merced paper](https://doi.org/10.1145/1869790.1869829) · [UC Merced pinned files](https://huggingface.co/datasets/torchgeo/ucmerced/tree/7c5ef3454d9b1cccfa7ccde0c01fc8f00a45909a)

The matched target comparison draws on classifier cascade deferral. The research workflow used the ARIS planning, evidence-check and writing modules and an independent-context Codex review. [Cascade deferral](https://proceedings.neurips.cc/paper_files/paper/2023/hash/1f09e1ee5035a4c3fe38a5681cae5815-Abstract-Conference.html) · [ARIS, pinned revision](https://github.com/wanshuiyin/Auto-claude-code-research-in-sleep/tree/ae2e4ae49d12ed8cce01f4927c43c7ade97271df)
