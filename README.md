# FISSURE (v0.19.0)

**Zero-tuning, GPU-accelerated hierarchical clustering with calibrated null rejection.**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](pyproject.toml)
[![PyPI](https://img.shields.io/pypi/v/fissure-cluster.svg)](https://pypi.org/project/fissure-cluster/)

FISSURE (`fissure-cluster`) replaces resolution-parameter clustering such as Leiden and Louvain. It returns a single cluster on homogeneous clouds, smooth trajectories, and skewed count nulls, recovers rare populations down to 0.05% of a dataset, and runs natively in C++20/CUDA with zero PyTorch or Numba required.

![FISSURE benchmark overview](docs/fig1_benchmark_overview.png)

*Figure 1: FISSURE v0.19.0 null calibration, rare-cell recovery, hierarchy consistency, and real-atlas accuracy against zero-tuning and swept incumbents. Panel B counts are from v0.16.0, the last release run on that full set.*

## Why FISSURE?

- **Zero tuning knobs:** No resolution parameter, neighborhood size `k`, or cluster count `K` to sweep.
- **Calibrated null rejection:** Returns `K = 1` across isotropic/anisotropic Gaussians, heavy-tailed distributions, smooth trajectories, 1M-cell clouds, 10k-cell Pearson-residual nulls (0/60), CD14 Poisson depth nulls across log1p, scaled, raw, and binary views (0/40), 24 depth-preserving FACS Poisson redraws (0/24), equal-weight multi-column categorical tables (0/24 spot; 0/252 expanded), and sparse k-of-n grids (0/36 spot; 0/138 expanded).
- **Resolution-limit-free & hierarchical:** Separates 0.05%–0.5% rare populations alongside massive clusters without fragmenting giant clouds, while exposing exact multi-scale cuts via `cut(k)`.
- **Native speed & 100M single-L4 scaling:** Runs natively on CPU and NVIDIA GPU, clustering 10M cells in 13.5–15.6 s on an H100 (v0.16.0), 100M × 50 cells in 123.0–261.3 s on one L4 (v0.16.0), and 150M × 50 mapped cells (40 classes, ARI = 1.000) in 711.9 s (6.19 GiB peak host RAM, 11.48 GiB GPU VRAM) inside a strict 8.0 GiB RAM cap on one L4 (v0.19.0).

## How it works

FISSURE builds an adaptive reversible contact graph at local empty-ball scale, proposes candidate groups by spectral sweep, and greedily merges any pair whose diffusion separation fails an analytical likelihood and unimodal-spread test against a localized background.

The full mathematical derivation is in [METHOD.md](METHOD.md).

### What's new in v0.19.0

- **Unified noise-free statistical core (-2,689 net lines; -2,501 net source lines):** Replaces the radial-concentration noise model, global spectral chart, and bypass heuristics with Poisson-certified passage widths, spectrum-free centre priors, self-consistent local walk reach, one-sweep leaking merges using only the exact Poisson crowd bound (retiring the 1.5 exit-resistance slack and four radial-noise/strip constants), and parallel disk-paged recursive settling.
- **Zero false splits across discrete, continuous, and depth-preserving nulls:** Cuts sparse k-of-n false splits from 8/36 to 0/36 (0/138 expanded CPU grid), equal-cardinality multi-column one-hot from 2/24 to 0/24 (0/252 on the 2k-row expanded grid; 1/252 on a 5k-row 4x8 seed also split in v0.18.0; unequal-cardinality products split along the coarser factor, 36/42 in v0.18.0 and 42/42 in v0.19.0 after retiring the 1.5 exit slack), 50D smooth trajectories at 5,000 rows from 2/10 to 0/10 (1,200 rows 0/10, 600 rows 1/10, 300 rows 3/10), CD14 Poisson depth redraws (log1p, scaled, raw, binary) to 0/40, and 24 depth-preserving Poisson redraws across 5 FACS cell types to 0/24.
- **Higher accuracy, faster runtime, and hard-8 GiB scaling:** On the 17-cohort open single-cell suite, mean composite rises from 0.783 to 0.790, mean ARI from 0.757 to 0.766, and mean rare-type F1 across the 5 rare-type datasets (<1% classes) reaches 0.574 (up from 0.427 in v0.16.1; matched Leiden default 0.497 and PhenoGraph 0.464 on those same 5 datasets). On the 9 real atlases below, mean ARI rises from 0.523 to 0.530 (Human lung 0.472 to 0.552, Human heart 0.163 to 0.235 with 99%-subsample median 0.235, Human immune 0.427 to 0.438, exact K=10 on MNIST and Fashion-MNIST), total 17-cohort L4 runtime drops 1.57x (30.6 s to 19.4 s 3-run means; medians 29.8 s to 18.9 s, 1.58x) with lower 3-run mean peak host RSS (665 to 612 MB; medians 652 to 600 MB), 10,000 x 512 2-hot L4 time drops 10.2x (184.1 s to 18.0 s), 40M x 50 disk-mapped rows run in 41.9 s inside a hard 8 GiB memory limit (2.84 GiB host VmHWM, 196 MB GPU VRAM), and 150M x 50 40-class disk-mapped rows (30 GB mmap, exact K=40, ARI=1.000) run in 711.9 s (1.48x faster than v0.18.0's 1,054 s, 6.19 GiB host VmHWM, 11.48 GiB GPU VRAM). Honest tradeoffs: raw FACS-sorted Zheng PBMC/Jurkat cohorts split in 7 of 8 runs (reflecting independently confirmed biological subpopulations such as plasma, cDC1, T, NK, and memory B cells, while true depth-preserving Poisson redraws remain 0/24), 9-atlas mean NMI shifts 0.725 to 0.720 (Paul15 0.510 to 0.427) and mean rare-group F1 shifts 0.558 to 0.546 (Heart rises 0.276 to 0.302, Hydra shifts 0.728 to 0.607), and Drosophila 57k ARI shifts 0.263 to 0.219 alongside higher Drosophila rare-group F1 (0.372 to 0.379) and higher 17-set mean ARI (0.757 to 0.766).

### What's new in v0.18.0

- **Up to 2.4× faster high-dimensional sparse coarsening with 100% bit-exact parity:** Caches subspace projections, pre-lifted contrast bases, per-block projected scatter charts (updated algebraically via the parallel-axis theorem on merge), and packed dense scatter factors across CPU and GPU. Cuts 10,000 × 512 2-hot L4 wall time 2.36× (435.3 → 184.1 s mean across 6 seeds; seed 0: 370.7 → 152.1 s), 3-hot CPU fits from 10.4 to 8.2 s, and 5-hot CPU fits from 40.3 to 31.9 s while preserving bit-identical SHA-256 labels across all 17 open single-cell cohorts and all 9 real atlases below (0 accuracy or null changes).
- **Hard-8 GiB disk-backed streaming up to 150M+ rows on one L4 GPU:** Adds external key-run canonical ordering, bit-packed run indices, separated per-page lookup tables, disk-spilled component membership and label assembly, and cgroup-aware paged-child concurrency bounds. Verified inside a strict 8.0 GiB memory limit on a single L4 GPU for 40M × 50 connected (48.4 s, K = 1, 3.07 GiB peak host RAM) and 150M × 50 40-class grouped (1,054 s, exact K = 40, ARI = 1.000, 6.87 GiB peak host RAM) memory-mapped tables.
- **Exact quantile symmetry and complete open-17 rare-cell receipts:** Evaluates the native normal quantile symmetrically across both tails, refreshes CPU timings and human heart subsample K ranges (42–46) in `benchmarks/final_scorecard.json`, and confirms zero regressions across all 5 null classes and all 5 open-17 rare-cell cohorts (0.2% FACS 0.876, 0.5% FACS 0.965, PBMC 68k 0.414, Drosophila 57k 0.372, Mouse retina 0.236; mean 0.573).

### What's new in v0.17.0

- **Scale-free rare-population discovery (+14.6 pp Open17 rare F1, zero new constants):** Refines coarse pilot blocks via a self-stopping Dirichlet neighbor-copy risk sweep against the exact bivariate Gaussian copula, decouples the nuisance background onto the fixed pilot via an exact rank-2 Woodbury downdate, verifies sub-splits inside their pilot parent first, and weights separate-origin odds by conditional exit-destination probability.
- **Major real single-cell rare-cell wins with zero null regressions:** Across the 17 open single-cell benchmarks, mean rare-group F1 rises from 0.427 to 0.573 (ahead of matched open-suite Leiden default 0.497 and PhenoGraph 0.464): 0.2% spiked blood cells jump from 0.273 to 0.876, mouse retina rises from 0.143 to 0.236 (ARI 0.894 → 0.902), and Drosophila 57k rises from 0.338 to 0.372 (ARI 0.252 → 0.263), lifting overall open-17 composite from 0.773 to 0.783 and macro-F1 from 0.769 to 0.794 with zero per-dataset ARI drops and zero null regressions across all 5 null classes.
- **Real-atlas rare-F1 gains and honest full-sample ARI tradeoff:** Across the 9 atlases below, mean rare-group F1 rises from 0.531 to 0.558 (Hydra rare F1 jumps 0.563 → 0.728, Hydra ARI 0.645 → 0.660) and mean macro-F1 rises from 0.633 to 0.638. Mean full-sample ARI shifts from 0.533 to 0.523, driven by human heart full-sample ARI (0.256 → 0.163; 99%-subsample median is essentially flat at 0.164 → 0.162), human lung (0.484 → 0.472), and MNIST (0.918 → 0.913), while PBMC 3k (0.938), Fashion-MNIST (0.468), and human immune (0.427) hold parity.

### What's new in v0.16.1

- **Exact zero centered moments for singleton blocks:** Enforces algebraically zero centered second and fourth moments for single-observation blocks across CPU, GPU, and pure-Python fallback paths, eliminating floating-point roundoff infinities and warnings on rank-deficient sparse high-dimensional binary tables (curing all 11/11 NaN-triggered splits across 10,000 × 512 sparse binary grids to 0/18 with 0 warnings, and speeding up 10,000 × 512 3-hot CPU fits 2.52× from 32.70 s to 12.98 s).
- **Exact pure-Python fallback reach parity:** Sorts concatenated 1D projections before evaluating the unimodal half-variance cut inside the pure-Python fallback, restoring bit-identical Native GPU, Native CPU, and pure-Python fallback agreement on stretched binary depth nulls with zero changes across all 17 open single-cell benchmarks and all 9 real atlases.

### What's new in v0.16.0

- **3.15× cleaner multi-column discrete nulls (zero new constants):** Symmetric two-sided strip-unit leaving (`min(m_i, m_j) >= 0` using the existing `π²/3` ratio) drops equal-weight multi-column categorical splits from 41 to 13 of 144 (74 → 41 → 13 since v0.14.0), expanded tables 21 → 6/144, and ~4× on fresh grids (36 → 3/108).
- **Zero regressions across every real atlas & null:** Preserves identical accuracy across all 17 single-cell benchmarks (mean ARI 0.7539, NMI 0.7944, macro-F1 0.7694, rare F1 0.4268), all 9 main atlases below (mean ARI 0.5334), C. elegans (0.330 / 0.752 named), cones (764/1,000), rare spikes, and all 87 null checks (1/105 open, 0/60 Pearson, 0/30 CD14 u/s/raw).
- **Up to 2.85× faster on H100 & 2.29× on L4:** Batched GPU k-NN, cover, and diffusion cut H100 10M × 32 from 37.5 to 13.5 s (2.77×) and nested 10M from 44.5 to 15.6 s (2.85×) (median 1.73× across 10 H100 benchmarks, 1.33× across 30 L4 benchmarks).
- **Faster 100M single-L4 streaming:** Single-connected 100M × 50 drops 281.4 → 123.0 s (2.29×; host RAM 24.98 → 7.15 GiB, 3 reps), and 40-class 100M × 50 drops 540.3 → 261.3 s (2.07×, ARI 1.000, 1 run).
- **Exact parity across backends & storage layouts:** Verified bit-identical across 25/25 CPU vs. CUDA fits, 36/36 native vs. Python fallback fits, 1M-row in-core vs. original/sorted/shuffled memory-mapped fits, and 12-seed single-ULP scale shifts (`X * 0.1` vs. `X / 10.0`).

## Installation

```bash
pip install fissure-cluster
```

Native prebuilt wheels ship for Linux x86_64/aarch64 and macOS x86_64/arm64 with only `numpy` and `scipy` required (GPU acceleration loads CUDA dynamically when present; source builds require a C++20 compiler, and `pip install "fissure-cluster[fallback]"` installs the pure-Python Numba reference engine).

## Quick start

```python
import numpy as np
from fissure import Fissure

X = np.random.default_rng(0).standard_normal((5000, 50)).astype(np.float32)
model = Fissure().fit(X)
print(model.n_clusters_)          # 1 on a homogeneous cloud

# Inductive assignment (vote matrix) and out-of-distribution novelty on unseen points
probs, novelty = model.predict_proba(X[:100])
labels = probs.argmax(axis=1)
```

Scanpy / AnnData wrapper:

```python
import fissure.tl as ftl
ftl.fissure(adata, use_rep="X_pca")  # writes adata.obs["fissure"]
```

## Benchmarks (zero tuning, paired L4 GPU and 8-core CPU; H100 for 10M)

Paired timing and RSS rows below run v0.15.0 and v0.16.0 side-by-side in alternating order on identical containers (3 repetitions per row, exact `VmHWM` host memory), except the 20M and grouped 100M rows, which are single paired runs on one L4 GPU.

Same-container paired base timings reflect that container's exact CPU/GPU host and may differ slightly from standalone release-note numbers recorded on earlier hosts.

![FISSURE scaling and stability](docs/fig2_scaling_and_stability.png)

*Figure 2: FISSURE v0.16.0 GPU/CPU runtime and host-RAM scaling up to 100M cells, online inductive transfer, and subsample stability.*

### Native speed and host memory (v0.16.0 vs. v0.15.0, same-container paired)

| Benchmark | 8-core CPU wall (v0.15 → v0.16) | CPU peak RSS | L4 GPU wall (v0.15 → v0.16) | L4 host RSS | H100 GPU wall (v0.15 → v0.16) | H100 host RSS |
|---|---:|---:|---:|---:|---:|---:|
| PBMC 68k (68k × 50) | 2.59 → 2.58 s (1.00×) | 228 → 258 MB | 2.91 → 2.05 s (1.42×) | 412 → 516 MB | 1.76 → 1.26 s (1.40×) | 429 → 527 MB |
| MNIST (70k × 50) | 3.07 → 3.02 s (1.02×) | 239 → 267 MB | 3.21 → 2.27 s (1.41×) | 419 → 551 MB | 1.83 → 1.34 s (1.37×) | 441 → 562 MB |
| C. elegans packer (89k × 50) | 10.66 → 10.32 s (1.03×) | 235 → 271 MB | 9.90 → 5.59 s (1.77×) | 436 → 535 MB | 4.95 → 2.87 s (1.73×) | 438 → 547 MB |
| Human heart (60k × 50) | 3.23 → 3.24 s (1.00×) | 201 → 263 MB | 3.74 → 2.40 s (1.56×) | 387 → 480 MB | 1.87 → 1.38 s (1.36×) | 403 → 492 MB |
| Gaussian 68k × 1,152 | 29.4 → 28.1 s (1.05×) | 965 → 1258 MB | 20.2 → 23.6 s (0.85×) | 965 → 1360 MB | 10.6 → 10.3 s (1.02×) | 965 → 1406 MB |
| Wide 20.8k × 2,000 (rank-def.) | 11.8 → 12.0 s (0.98×) | 545 → 545 MB | — | — | — | — |
| NMF-20 3k × 2,000 (rank 20, f32) | 3.8 → 3.8 s (1.02×) | 308 → 281 MB | — | — | — | — |
| Varied-scale 3k × 2,000 (r50, f32) | 3.5 → 3.7 s (0.93×) | 281 → 283 MB | — | — | — | — |
| Duplicated-gene 8.8k × 2,000 (f32) | 3.6 → 3.3 s (1.08×) | 266 → 272 MB | — | — | — | — |
| Low-rank 8k × 2,000 (rank 50, f64) | 2.8 → 2.9 s (1.00×) | 348 → 353 MB | — | — | — | — |
| Null 1M × 32 | 11.45 → 11.45 s (1.00×) | 435 → 435 MB | 4.84 → 2.88 s (1.68×) | 560 → 599 MB | 2.79 → 1.61 s (1.74×) | 576 → 615 MB |
| Null 1M × 50 | 15.72 → 15.61 s (1.01×) | 641 → 641 MB | 6.04 → 3.57 s (1.69×) | 668 → 707 MB | — | — |
| Atlas 1M × 32 (20 classes) | 22.19 → 21.74 s (1.02×) | 565 → 565 MB | 22.40 → 11.58 s (1.93×) | 650 → 1010 MB | 11.85 → 5.24 s (2.26×) | 665 → 1507 MB |
| Grouped 1M × 50 (20 classes) | — | — | 25.47 → 14.01 s (1.82×) | 839 → 1065 MB | 13.29 → 6.19 s (2.15×) | 840 → 1511 MB |
| Atlas 10M × 32 (20 classes) | — | — | — | — | 37.5 → 13.5 s (2.77×) | 3807 → 3807 MB |
| Nested 10M × 32 (0.005% rare) | — | — | — | — | 44.5 → 15.6 s (2.85×) | 2399 → 3274 MB |
| Atlas 20M × 50 (40 classes, sep=18, mmap, 1 run) | — | — | 119.2 → 53.6 s (2.22×) | 1.80 → 3.47 GiB | — | — |
| Atlas 20M × 50 (40 classes, sep=3.5, mmap, 1 run) | — | — | 160.5 → 119.8 s (1.34×) | 1.84 → 3.50 GiB | — | — |
| Connected 100M × 50 (K=1, mmap, 3 reps) | — | — | 281.4 → 123.0 s (2.29×) | 24.98 → 7.15 GiB (3.50×) | — | — |
| Atlas 100M × 50 (40 classes, mmap, 1 run) | — | — | 540.3 → 261.3 s (2.07×) | 8.54 → 16.38 GiB | — | — |

### Null calibration (ground truth K = 1)

| Dataset | FISSURE v0.16.0 (L4 GPU / 8c CPU) | Leiden (1.0) | Louvain | PhenoGraph | HDBSCAN |
|---|---:|---:|---:|---:|---:|
| Isotropic 50D Gaussian (10k) | **1** (1.17s / 0.26s) | 36 | 33 | 16 | 0 (100% noise) |
| Anisotropic 50D Gaussian (10k) | **1** (0.49s / 0.24s) | 10 | 8 | 9 | 0 (100% noise) |
| Heavy-tailed Student-t₄ 50D (10k) | **1** (0.53s / 0.28s) | 9 | 9 | 7 | 0 (100% noise) |
| 3D Swiss roll (15k) | **1** (0.85s / 0.54s) | 53 | 52 | 37 | 2 (8% noise) |
| Smooth trajectory (10k) | **1** (0.45s / 0.22s) | 10 | 10 | 10 | 3 (97% noise) |
| Curved uniform sheet (10k) | **1** (0.63s / 0.42s) | 12 | 10 | 12 | 4 (97% noise) |
| 1M-cell 32D Gaussian (1M) | **1** (1.61s H100, 0.91 GiB VRAM, 615 MB host) | — | — | — | — |

On broader adversarial null checks, FISSURE v0.16.0 returns 0/60 false splits on 10k-cell analytic Pearson-residual count nulls, 0/30 across unscaled log1p, scaled log1p, and raw-count CD14 Poisson depth nulls (11/30 on binary counts), 0/240 across four other pure FACS cell types, and 0/80 across Zeisel 10× depth ramps.

On published structureless suites, it returns 15/15 heavy-tailed skewed nulls up to 200k rows, 0/60 ring/Cauchy/banana nulls, 2/27 skewed nulls on seeds 0+ and 1/27 on seeds 7700+, 0/24 64–100D skewed nulls, 0/48 line-density nulls, 0/40 small-N nulls, 0/72 single-column one-hot nulls, and 13/144 published equal-weight multi-column categorical nulls.

It also passes 0/15 shuffled PBMC 68k, 7/7 disconnected stacks, and 30/30 trachea ionocyte refits (shuffled Zeisel shows 6/15 false splits; see Known limitations).

### Resolution limit and 3-level hierarchy

| Benchmark | Metric | FISSURE v0.16.0 (L4 GPU / 8c CPU) | Leiden (res=1.0) | Leiden (res=0.2) | Louvain | HDBSCAN |
|---|---|---:|---:|---:|---:|---:|
| rare_extreme_50k (50k giant + five 0.05%–0.2% rare) | K / ARI / rare F1 / giant intact | **K=6, ARI 0.987, rF1 0.982, 100%** (1.16s / 1.74s) | K=11, ARI 0.006, rF1 0.939, 24% | K=6, ARI 0.990, rF1 0.986, 100% | K=13, ARI 0.004 | K=2, ARI -0.001 (71% noise) |
| multiscale_imbalanced_40k (200× imbalance, 3 levels) | Leaf / Mid / Super ARI | **1.000 / 1.000 / 1.000** (K=26, 1.89s / 1.27s) | 1.000 (flat) | 1.000 (flat) | 1.000 (flat) | 1.000 (0% noise) |
| hierarchical_tree_30k (3 → 12 → 60 nested) | Leaf / Mid / Super ARI | **1.000 / 1.000 / 1.000** (K=60, 2.22s / 1.16s) | 1.000 (flat) | 1.000 (flat) | 1.000 (flat) | 1.000 (0% noise) |

### Real high-dimensional and single-cell atlases

Datasets marked † were held out in v0.1.0 (candidates in later releases were evaluated on them before locking); accuracy numbers are read programmatically from [benchmarks/final_scorecard.json](benchmarks/final_scorecard.json).

| Dataset (N, true K) | FISSURE v0.19.0 (L4 GPU) | Leiden (res=1.0) | Leiden sweep (0.2–5.0) ARI | Louvain | PhenoGraph | HDBSCAN |
|---|---:|---:|---:|---:|---:|---:|
| MNIST digits (70,000, 10) | K=10, ARI 0.918, NMI 0.905 (3.68s) | K=13, ARI 0.850, NMI 0.886 (10.97s) | 0.262–0.905 | ARI 0.785 | — | ARI 0.052 (83% noise) |
| Fashion-MNIST (70,000, 10) | K=10, ARI 0.445, NMI 0.659 (6.29s) | K=23, ARI 0.387, NMI 0.604 (10.31s) | 0.142–0.467 | ARI 0.412 | — | ARI 0.026 (35% noise) |
| Human immune (33,506, 16) | K=40, ARI 0.438, NMI 0.697, rF1 0.728 (3.20s) | K=39, ARI 0.282, NMI 0.639 (5.01s) | 0.168–0.386 | ARI 0.298 | ARI 0.318 (18.5s) | ARI 0.269 (36% noise) |
| Human heart (60,668, 66) | K=54, ARI 0.235, NMI 0.600, rF1 0.302 (5.83s) | K=43, ARI 0.081, NMI 0.563 (8.31s) | 0.039–0.252 | ARI 0.082 | — | ARI 0.577 (28% noise) |
| Hydra atlas (22,707, 38) | K=31, ARI 0.657, NMI 0.837, rF1 0.607 (2.47s) | K=37, ARI 0.611, NMI 0.823 (3.01s) | 0.367–0.617 | ARI 0.621 | ARI 0.611 (13.7s) | ARI 0.134 (52% noise) |
| Human pancreas † (16,382, 14) | K=36, ARI 0.416, NMI 0.693, rF1 0.433 (1.95s) | K=31, ARI 0.296, NMI 0.665 (3.17s) | 0.158–0.411 | ARI 0.316 | ARI 0.314 (9.4s) | ARI 0.111 (43% noise) |
| Human lung † (32,472, 17) | K=43, ARI 0.552, NMI 0.743, rF1 0.804 (3.58s) | K=41, ARI 0.427, NMI 0.734 (4.48s) | 0.224–0.484 | ARI 0.416 | ARI 0.387 (18.1s) | ARI 0.214 (40% noise) |
| PBMC 3k † (2,638, 8) | K=8, ARI 0.938, NMI 0.919, rF1 0.929 (0.47s) | K=8, ARI 0.928, NMI 0.901, rF1 0.929 (0.36s) | 0.141–0.928 | ARI 0.914 | ARI 0.937 (3.3s) | ARI 0.000 (100% noise) |
| Paul15 myeloid † (2,730, 19) | K=4, ARI 0.169, NMI 0.427, rF1 0.022 (0.50s) | K=10, ARI 0.365, NMI 0.577 (0.39s) | 0.169–0.365 | ARI 0.335 | ARI 0.340 (4.3s) | ARI 0.238 (24% noise) |

### Megascale (H100 / L4 GPU) and online prediction (L4 GPU, FISSURE v0.16.0)

| Task | Result | Time | Memory |
|---|---|---:|---:|
| 1,000,000 × 32, 20 disconnected classes incl. 0.05% rare | K = 20, ARI 1.000, rare F1 1.000; 3/3 runs bit-identical | 5.24 s | 1.51 GiB VRAM |
| 10,000,000 × 32, 20 disconnected classes incl. 0.05% rare | K = 20, ARI 1.000, rare F1 1.000 | 13.51 s | 2.34 GiB VRAM |
| 10,000,000 × 32, 20 disconnected organs w/ 24 nested subtypes (0.005% rare) | K = 23, macro-F1 0.961, rare F1 0.927 | 15.59 s | 2.27 GiB VRAM |
| 100,000,000 × 50, single-connected cloud (mmap L4, 3 reps) | K = 1 | 123.0 s | 7.15 GiB host, 20.84 GiB VRAM |
| 100,000,000 × 50, 40 classes (mmap L4, 1 run) | K = 40, ARI 1.000 | 261.3 s | 16.38 GiB host, 11.34 GiB VRAM |
| `predict()` on MNIST, 11,211 unseen cells | 93,713 cells/s; test ARI 0.953; OOD AUROC 0.949 | 0.120 s | — |
| `predict()` on Hydra, 4,348 unseen cells | 48,694 cells/s; test ARI 0.578; OOD AUROC 0.964 | 0.089 s | — |

## Known limitations (v0.19.0)

- **Ultra-rare dense-atlas subtypes & closely related OOD pairs:** Real 0.2% blood-cell spikes reach 0.88 rare-group F1 (up from 0.27 in v0.16.1; 0.97 at 0.5%), while densely overlapping multi-lineage atlases (retina 0.23, Drosophila 0.38) still leave rare-subtype headroom; OOD novelty AUROC is 0.964 on Hydra and 0.949 on MNIST, and 0.849 averaged across five closely related blood-subtype pairs.
- **GPU VRAM & host page-cache RSS:** GPU-resident caching speeds up large fits up to 2.85× at higher VRAM (0.58–2.34 GiB at 1M–10M; 11.34 GiB grouped and 20.84 GiB connected at 100M on an L4). On 32 GiB hosts, mapped page-cache RSS rises on grouped 20M/100M (3.47/16.38 GiB) and is reclaimed automatically under tighter RAM limits (verified on 40M × 50 at 2.84 GiB host VmHWM / 196 MB GPU VRAM inside a hard 8 GiB cgroup).
- **Temporary spill on 100M mapped tables:** `CachedRanges` caches up to half of free GPU memory (~11 GiB on an L4); on 100M mapped tables (connected or grouped), overflow pages spill to a temporary file in `TMPDIR` (interleaved grouped tables also stage components), all unlinked on exit.
- **Discrete, binary-count, small-curve & raw FACS cohorts:** In v0.19.0, equal-cardinality multi-column categorical nulls drop to 0/24 (0/252 on the 2k-row expanded grid; 1/252 on a 5k-row 4x8 seed also split in v0.18.0), while unequal-cardinality multi-column one-hot products (e.g., 2x50, 4x40, 4x6, 16x24) split along the coarser factor (36/42 in v0.18.0, 42/42 in v0.19.0 after retiring the 1.5 exit slack). Sparse `k-of-n` drops to 0/36 (0/138 expanded), binary CD14 drops to 0/10 (0/40 across all four views), and 50D smooth trajectories at 5,000 rows drop to 0/10 (1,200 rows 0/10, 600 rows 1/10, 300 rows 3/10). Shuffled Zeisel count-PCA showed 6/15 false splits when last measured in v0.16.0. Raw FACS-sorted Zheng PBMC/Jurkat cohorts split in 7 of 8 runs because they contain independently verified biological subpopulations (plasma, cDC1, T, NK, and memory B cells), whereas depth-preserving Poisson redraws across all five FACS cell types remain 0/24.
- **Equidistant many-group mixtures:** On synthetic high-dimensional simplex mixtures where all K groups are strictly equidistant (K=20/40 in D=80 at 6 SD, or K=20 in D=40 at 5 SD), FISSURE can under-split to K=1 because pairwise contrasts lack a shared low-dimensional cluster geometry relative to isotropic scatter.
- **Real-atlas tradeoffs in v0.19.0:** Full-dataset human heart ARI recovers to 0.235 (K = 54, rare F1 0.302, up from 0.276 in v0.18.0), matching its 99%-subsample median ARI (0.235, K = 52–57, 0 collapses). Across the 9 README atlases, mean ARI rises 0.523 to 0.530 while mean NMI shifts 0.725 to 0.720 (Paul15 0.510 to 0.427) and mean rare-group F1 shifts 0.558 to 0.546 (Hydra 0.728 to 0.607, Lung stays 0.804); on the 17-cohort open suite, Drosophila 57k ARI shifts 0.263 to 0.219 alongside higher Drosophila rare-group F1 (0.372 to 0.379) and higher 17-set mean ARI (0.757 to 0.766).
- **Open sensitive constants (7):** Fresh 0.5×/2× sweeps on v0.19.0 confirm seven sensitive analytical factors (down from nine live in v0.18.0; all four radial-noise/strip cliffs and the 1.5 exit slack are retired): prior `0.25 * rank`, distance `0.25 * rank`, Fisher innovation `0.5`, strip-mass factor `3`, scale affinity `0.5 * rank`, exit-variance factor `2`, and level half-distance `0.25`.

<details>
<summary>Fixed internal constants and modeling choices</summary>

FISSURE exposes zero user-facing clustering hyperparameters, but its analytical score retains fixed internal dimensionless constants documented in [METHOD.md](METHOD.md).

Seven dimensionless factors (`0.25 * rank` prior, `0.25 * rank` distance, `0.5` Fisher innovation, strip-mass `3`, `0.5 * rank` scale affinity, exit-variance `2`, and `0.25` level half-distance) are sensitive under 0.5×/2× sweeps and remain open canonicalization targets.

</details>

## License and citation

Released under the [MIT License](LICENSE). See [CITATION.cff](CITATION.cff) for citation metadata.
