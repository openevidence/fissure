# FISSURE

**Zero-tuning, GPU-accelerated hierarchical clustering with calibrated null rejection.**

[![PyPI](https://img.shields.io/pypi/v/fissure-cluster.svg)](https://pypi.org/project/fissure-cluster/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

FISSURE (`fissure-cluster`) replaces resolution-parameter clustering tools such as Leiden and Louvain. It returns a single cluster when data has no real group structure, finds rare cell types down to 0.05% of a dataset, and runs natively on CPU and NVIDIA GPUs with only `numpy` and `scipy` required.

![FISSURE benchmark overview](docs/fig1_benchmark_overview.png)

*Figure 1: Null calibration, rare-cell recovery, hierarchy recovery, and clustering accuracy across nine real datasets compared with Leiden, Louvain, PhenoGraph, and HDBSCAN. Full release history is in [CHANGELOG.md](CHANGELOG.md).*

## Why use FISSURE

- **No tuning knobs:** You never need to sweep a resolution parameter, a neighborhood size, or a cluster count.
- **Calibrated null rejection:** Homogeneous clouds, smooth trajectories, heavy-tailed noise, and depth-only count tables return one cluster instead of splitting into false groups.
- **Rare groups and hierarchy in one fit:** FISSURE separates rare subpopulations alongside large clusters without breaking up the big group, and `cut(k)` reads out coarser levels from the same hierarchy.
- **Scales to 150M points on one GPU:** Native C++ and CUDA kernels cluster 10M points in 47 seconds and 150M points in under 15 minutes using under 7 GiB of host memory, stream backed raw-count `.h5ad` files out-of-core, and include a pure-Python fallback.
- **Online assignment and novelty detection:** `predict()` and `predict_proba()` map unseen points onto fitted clusters and flag genuinely novel cell types that were not present during fitting.

![FISSURE scaling, memory, and online transfer](docs/fig2_scaling_and_stability.png)

*Figure 2: Runtime and peak host memory up to 150M points on one L4 GPU (left and top right), held-out transfer accuracy on unseen cells (bottom left), and novel-class detection accuracy on held-out cell types (bottom right).*

## Installation

```bash
pip install fissure-cluster
```

Prebuilt native wheels ship for Linux and macOS (x86_64 and arm64) and require only `numpy` and `scipy`. GPU acceleration activates automatically when CUDA is available.

## Quick start

```python
import numpy as np
from fissure import Fissure

X = np.random.default_rng(0).standard_normal((5000, 50)).astype(np.float32)
model = Fissure().fit(X)
print(model.n_clusters_)  # 1 on a homogeneous cloud

# Assign unseen points, score novelty, and save without pickle
probs, novelty = model.predict_proba(X[:100])
labels = probs.argmax(axis=1)
model.save("model.npz")
reloaded = Fissure.load("model.npz")
```

### Scanpy, AnnData, and precomputed graphs

```python
import fissure.tl as ftl

ftl.fissure(adata)                                    # auto-picks X_ventris, X_scVI, or X_pca
ftl.fissure(adata, obsp="connectivities")             # cluster a BBKNN or WNN affinity graph
ftl.fissure(adata, restrict_to=("fissure", ["0"]))    # subcluster one group in place
ftl.cut(adata, n_clusters=8)                          # slice a coarser cut without refitting
ftl.predict(query_adata, adata)                       # assign unseen cells and novelty scores
```

### Panbiota `.pbx` files and CLI

FISSURE reads local Panbiota `.pbx` files, remote HTTP Range URLs, and backed `.h5ad` files directly with zero extra dependencies. When an input has no precomputed embedding and more than fifty features, FISSURE automatically streams normalization, variable-feature selection, and PCA before clustering, and it aligns cross-file `.pbx` queries by gene identifier.

```python
from fissure import Fissure, read_pbx

model = Fissure().fit("sample.pbx")
labels = model.predict("query.pbx")
table = read_pbx("sample.pbx")
```

```bash
fissure atlas.h5ad --threads 16 -o clustered.h5ad
fissure sample.pbx -o labels.tsv
fissure query.pbx --predict-ref sample.pbx -o predictions.tsv
```

## How it works

FISSURE builds an adaptive, reversible contact graph scaled to each point's local neighborhood and proposes candidate groups by spectral sweep. It then greedily merges any pair of groups whose diffusion separation fails an analytical likelihood and unimodal spread check against the surrounding points, repeating a held-out second look when high-dimensional noise obscures low-dimensional structure. The complete mathematical derivation and the nine remaining internal analytical constants are documented in [METHOD.md](METHOD.md).

## Limitations

- **Densely overlapping rare subtypes:** Spiked rare populations down to 0.2% are recovered cleanly, while tightly overlapping rare lineages inside large atlases such as mouse retina and fly brain still have headroom (Figure 1, Panel D).
- **Large memory-mapped tables:** When clustering 100M or more rows on one GPU, temporary spill files are written inside `TMPDIR` and removed on exit.
- **Equidistant high-dimensional mixtures:** Synthetic mixtures where dozens of clusters sit at identical pairwise distances in high dimensions can under-split because pairs lack a shared low-dimensional contrast.
- **Internal analytical constants:** FISSURE exposes zero user-facing clustering parameters, though nine internal dimensionless constants remain in the analytical score and are tracked in [METHOD.md](METHOD.md).

## Reproduce

Run `python3 benchmarks/reproduce.py --quick` for offline null and invariance checks, or `python3 benchmarks/reproduce.py --all --data-dir ./data` for public open benchmarks.

## Citation and license

If you use FISSURE in published work, please cite [CITATION.cff](CITATION.cff):

```bibtex
@software{tarashansky2026fissure,
  author  = {Tarashansky, Alexander and {OpenEvidence}},
  title   = {FISSURE: Zero-tuning, GPU-accelerated hierarchical clustering with calibrated null rejection},
  year    = {2026},
  version = {0.26.0},
  url     = {https://github.com/openevidence/fissure},
  note    = {Corresponding author: OpenEvidence}
}
```

- **Release history:** [CHANGELOG.md](CHANGELOG.md)
- **Mathematical derivation:** [METHOD.md](METHOD.md)
- **License:** [MIT License](LICENSE)
