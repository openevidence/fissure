"""Self-contained public reproduction suite for FISSURE benchmarks and null calibration.

Modes:
  python3 benchmarks/reproduce.py --quick
      Fast (< 60 s), offline, zero-download verification of all 5 null classes,
      geometric invariances (scale, shift, rotation, +200D zero-padding),
      heavy-tailed nulls, rare-group / cone-star recovery, and precomputed graph clustering.

  python3 benchmarks/reproduce.py --all --data-dir ./data
      Downloads official public open datasets (MNIST, Fashion-MNIST via OpenML;
      PBMC 3k and Paul15 via Scanpy if installed; plus any local .h5ad files in --data-dir),
      runs FISSURE alongside installed textbook baselines (Leiden, HDBSCAN, PhenoGraph),
      verifies all 5 null classes, and saves <data-dir>/reproduce_summary.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.neighbors import NearestNeighbors

from fissure import Fissure


def _rss_mib() -> float:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for ln in fh:
                if ln.startswith("VmHWM:"):
                    return round(int(ln.split()[1]) / 1024.0, 2)
    except OSError:
        pass
    return 0.0


def _rare_f1(y_true: np.ndarray, y_pred: np.ndarray, thresh: float = 0.02) -> float | None:
    vals, cnts = np.unique(y_true, return_counts=True)
    rare = vals[cnts < thresh * len(y_true)]
    if not len(rare):
        return None
    scores = []
    for c in rare:
        yt = y_true == c
        best = 0.0
        for p in np.unique(y_pred[yt]):
            yp = y_pred == p
            tp = int(np.sum(yt & yp))
            if tp:
                best = max(best, 2.0 * tp / (int(yt.sum()) + int(yp.sum())))
        scores.append(best)
    return round(float(np.mean(scores)), 4)


def run_null_and_invariance_suite(device: str = "auto", threads: int | None = None) -> dict:
    """Verify all 5 null classes, heavy-tailed nulls, and exact geometric invariances."""
    fit = lambda X: Fissure(device=device, n_threads=threads).fit(np.asarray(X, dtype=np.float32))
    rg = np.random.default_rng(123)
    res: dict = {}

    # Class 1: Depth-preserving Poisson, depth-gradient Poisson, log1p float32, binary 0/1
    c1 = {}
    c1["poisson_homogeneous"] = int(fit(rg.poisson(2.0, (1200, 30))).n_clusters_)
    depth = np.exp(rg.uniform(-1.5, 1.5, (1200, 1)))
    c1["poisson_depth_gradient"] = int(fit(rg.poisson(2.0 * depth, (1200, 30))).n_clusters_)
    C_raw = rg.poisson(2.0, (1200, 30)).astype(np.float32)
    c1["log1p_float32"] = int(fit(np.log1p(C_raw / np.maximum(C_raw.sum(1, keepdims=True), 1.0) * 1e4)).n_clusters_)
    c1["binary_01"] = int(fit(rg.binomial(1, 0.25, (1200, 30))).n_clusters_)
    res["null_class1_depth"] = {"k_by_case": c1, "pass": all(v == 1 for v in c1.values())}

    # Class 2: Row & column shuffle invariance
    Xs = rg.standard_normal((1200, 20)).astype(np.float32)
    k_orig = int(fit(Xs).n_clusters_)
    k_shuf = int(fit(Xs[rg.permutation(1200)][:, rg.permutation(20)]).n_clusters_)
    res["null_class2_shuffle"] = {"k_orig": k_orig, "k_shuf": k_shuf, "pass": k_orig == 1 and k_shuf == 1}

    # Class 3: 5-seed determinism (0 flip share)
    X_det = np.vstack([rg.normal(0.0, 1.0, (300, 16)), rg.normal(6.0, 1.0, (300, 16))]).astype(np.float32)
    shas = [hashlib.sha256(np.asarray(fit(X_det).labels_, np.int32).tobytes()).hexdigest() for _ in range(5)]
    flips = sum(1 for s in shas[1:] if s != shas[0])
    res["null_class3_seed_flips"] = {"runs": 5, "flips": flips, "pass": flips == 0}

    # Class 4: Role-swap N/A for single-table unsupervised fit()
    res["null_class4_role_swap"] = {"status": "not_applicable", "reason": "Unsupervised single-table clustering."}

    # Class 5: Structureless clouds at 3 sizes + heavy-tailed skewed_50d & LogNormal(1.5)
    c5 = {f"gauss_n{n}": int(fit(rg.standard_normal((n, 20))).n_clusters_) for n in (1000, 4000, 12000)}
    c5["skewed_50d_gamma"] = int(fit(np.random.default_rng(700).gamma(0.5, 1.0, (3000, 50))).n_clusters_)
    c5["lognormal_1p5_40k"] = int(fit(np.random.default_rng(2026122971).lognormal(0.0, 1.5, (40000, 50))).n_clusters_)
    res["null_class5_structureless"] = {"k_by_case": c5, "pass": all(v == 1 for v in c5.values())}

    # Exact geometric invariances: scale, shift, orthogonal rotation, +200D zero-padding
    m0 = fit(X_det)
    Q, _ = np.linalg.qr(np.random.default_rng(7).standard_normal((16, 16)))
    inv = {
        "scale_1e4_ari": round(float(adjusted_rand_score(m0.labels_, fit(X_det * 1e4).labels_)), 6),
        "shift_1e5_ari": round(float(adjusted_rand_score(m0.labels_, fit(X_det + 1e5).labels_)), 6),
        "rotation_ari": round(float(adjusted_rand_score(m0.labels_, fit(X_det @ Q.astype(np.float32)).labels_)), 6),
        "pad200d_ari": round(float(adjusted_rand_score(m0.labels_, fit(np.hstack([X_det, np.zeros((len(X_det), 200), np.float32)])).labels_)), 6),
    }
    res["geometric_invariances"] = {"metrics": inv, "pass": all(v == 1.0 for v in inv.values())}
    return res


def run_synthetic_recovery_suite(device: str = "auto", threads: int | None = None) -> dict:
    """Verify rare-group, multi-cluster, cone-star, and precomputed BBKNN graph recovery."""
    fit = lambda X: Fissure(device=device, n_threads=threads).fit(np.asarray(X, dtype=np.float32))
    out: dict = {}

    # 1. Imbalanced rare-group mixture (1 large 5000-pt cloud + 3 rare 50-pt clouds)
    r = np.random.default_rng(11)
    Xs = [r.normal(0.0, 1.0, (5000, 16))]
    ys = [np.zeros(5000, dtype=np.int32)]
    for k in range(1, 4):
        mu = np.zeros(16); mu[k] = 7.0
        Xs.append(mu + r.normal(0.0, 0.7, (50, 16)))
        ys.append(np.full(50, k, dtype=np.int32))
    X_r = np.vstack(Xs).astype(np.float32); y_r = np.concatenate(ys)
    t0 = time.perf_counter(); m_r = fit(X_r); dt_r = time.perf_counter() - t0
    out["rare_groups_1pct"] = {
        "k_true": 4, "k_pred": int(m_r.n_clusters_),
        "ari": round(float(adjusted_rand_score(y_r, m_r.labels_)), 4),
        "rare_f1": _rare_f1(y_r, m_r.labels_),
        "wall_s": round(dt_r, 3),
        "pass": int(m_r.n_clusters_) == 4 and float(adjusted_rand_score(y_r, m_r.labels_)) >= 0.98,
    }

    # 2. Cone-star hub + 12 spokes (tests outward spoke-tail law without collapse)
    r2 = np.random.default_rng(14021)
    parts = [r2.normal(0.0, 1.0, (2000, 16))]; y_cs = [np.zeros(2000, dtype=np.int32)]
    for k in range(1, 13):
        u = np.zeros(16); u[k % 16] = 6.0
        parts.append(u + r2.normal(0.0, 0.7, (250, 16)))
        y_cs.append(np.full(250, k, dtype=np.int32))
    X_cs = np.vstack(parts).astype(np.float32); y_cs = np.concatenate(y_cs)
    t0 = time.perf_counter(); m_cs = fit(X_cs); dt_cs = time.perf_counter() - t0
    out["cone_star_13c"] = {
        "k_true": 13, "k_pred": int(m_cs.n_clusters_),
        "ari": round(float(adjusted_rand_score(y_cs, m_cs.labels_)), 4),
        "wall_s": round(dt_cs, 3),
        "pass": int(m_cs.n_clusters_) >= 10 and float(adjusted_rand_score(y_cs, m_cs.labels_)) >= 0.80,
    }

    # 3. Precomputed cross-batch BBKNN sparse graph (4 types across 2 batches)
    r3 = np.random.default_rng(7)
    Xs_bb, ys_bb, bs_bb = [], [], []
    for b in range(2):
        for k in range(4):
            c = np.zeros(12); c[k] = 7.0
            Xs_bb.append(r3.normal(0.0, 1.0, (100, 12)) + c + b * np.r_[np.zeros(4), np.full(8, 12.0)])
            ys_bb.append(np.full(100, k, dtype=np.int32))
            bs_bb.append(np.full(100, b, dtype=np.int32))
    X_bb = np.vstack(Xs_bb); y_bb = np.concatenate(ys_bb); batch_bb = np.concatenate(bs_bb)
    X_bio = X_bb[:, :4]
    rows, cols = [], []
    for b in range(2):
        idx_b = np.flatnonzero(batch_bb == b)
        nn = NearestNeighbors(n_neighbors=8).fit(X_bio[idx_b])
        _, ix = nn.kneighbors(X_bio)
        for i in range(len(X_bb)):
            for j in idx_b[ix[i]]:
                if j != i:
                    rows.append(i); cols.append(int(j))
    A_bb = sparse.csr_matrix((np.ones(len(rows), dtype=np.float64), (rows, cols)), shape=(len(X_bb), len(X_bb)))
    A_bb = ((A_bb + A_bb.T) * 0.5).tocsr()
    t0 = time.perf_counter(); m_bb = Fissure(device=device, n_threads=threads).fit_graph(A_bb); dt_bb = time.perf_counter() - t0
    out["bbknn_graph_4c"] = {
        "k_true": 4, "k_pred": int(m_bb.n_clusters_),
        "ari": round(float(adjusted_rand_score(y_bb, m_bb.labels_)), 4),
        "wall_s": round(dt_bb, 3),
        "pass": int(m_bb.n_clusters_) == 4 and float(adjusted_rand_score(y_bb, m_bb.labels_)) >= 0.99,
    }
    return out


def _eval_methods(X: np.ndarray, y: np.ndarray, device: str, threads: int | None) -> dict:
    methods: dict = {}
    t0 = time.perf_counter()
    mf = Fissure(device=device, n_threads=threads).fit(X)
    dt = time.perf_counter() - t0
    methods["fissure"] = {
        "k_pred": int(mf.n_clusters_),
        "ari": round(float(adjusted_rand_score(y, mf.labels_)), 4),
        "nmi": round(float(normalized_mutual_info_score(y, mf.labels_)), 4),
        "rare_f1": _rare_f1(y, mf.labels_),
        "wall_s": round(dt, 3),
    }
    # Textbook Scanpy + Leiden baseline (if installed)
    try:
        import anndata as ad
        import scanpy as sc
        t0 = time.perf_counter()
        a = ad.AnnData(X=np.asarray(X, dtype=np.float32))
        a.obsm["X_pca"] = np.asarray(X, dtype=np.float32)
        sc.pp.neighbors(a, use_rep="X_pca")
        sc.tl.leiden(a, resolution=1.0, key_added="leiden")
        dt_l = time.perf_counter() - t0
        lab_l = np.asarray(a.obs["leiden"].astype(str))
        methods["leiden_1.0"] = {
            "k_pred": int(np.unique(lab_l).size),
            "ari": round(float(adjusted_rand_score(y, lab_l)), 4),
            "nmi": round(float(normalized_mutual_info_score(y, lab_l)), 4),
            "rare_f1": _rare_f1(y, lab_l),
            "wall_s": round(dt_l, 3),
        }
    except ImportError:
        methods["leiden_1.0"] = {"skipped": "install optional baseline: pip install scanpy leidenalg"}
    # Textbook HDBSCAN baseline (if installed)
    try:
        import hdbscan
        t0 = time.perf_counter()
        lab_h = hdbscan.HDBSCAN().fit_predict(np.asarray(X, dtype=np.float64))
        dt_h = time.perf_counter() - t0
        methods["hdbscan"] = {
            "k_pred": int(len(set(lab_h) - {-1})),
            "ari": round(float(adjusted_rand_score(y, lab_h)), 4),
            "nmi": round(float(normalized_mutual_info_score(y, lab_h)), 4),
            "rare_f1": _rare_f1(y, lab_h),
            "wall_s": round(dt_h, 3),
        }
    except ImportError:
        methods["hdbscan"] = {"skipped": "install optional baseline: pip install hdbscan"}
    # Textbook PhenoGraph baseline (if installed)
    try:
        import phenograph
        t0 = time.perf_counter()
        lab_p, _, _ = phenograph.cluster(np.asarray(X, dtype=np.float64))
        dt_p = time.perf_counter() - t0
        methods["phenograph"] = {
            "k_pred": int(np.unique(lab_p).size),
            "ari": round(float(adjusted_rand_score(y, lab_p)), 4),
            "nmi": round(float(normalized_mutual_info_score(y, lab_p)), 4),
            "rare_f1": _rare_f1(y, lab_p),
            "wall_s": round(dt_p, 3),
        }
    except ImportError:
        methods["phenograph"] = {"skipped": "install optional baseline: pip install phenograph"}
    return methods


def run_public_open_datasets(data_dir: Path, device: str = "auto", threads: int | None = None) -> dict:
    """Download public open benchmarks into data_dir and compare FISSURE vs installed baselines."""
    from sklearn.datasets import fetch_openml
    from sklearn.decomposition import PCA

    data_dir.mkdir(parents=True, exist_ok=True)
    datasets: dict = {}

    # 1. OpenML MNIST & Fashion-MNIST (standard 50-PC projection)
    for name, openml_id in (("mnist_70k", "mnist_784"), ("fmnist_70k", "Fashion-MNIST")):
        try:
            ds = fetch_openml(openml_id, version=1, as_frame=False, data_home=str(data_dir), parser="auto")
            X_raw = np.asarray(ds.data, dtype=np.float32) / 255.0
            X_pca = PCA(n_components=50, random_state=0).fit_transform(X_raw).astype(np.float32)
            y = np.asarray(ds.target).astype(str)
            datasets[name] = _eval_methods(X_pca, y, device, threads)
        except Exception as exc:
            datasets[name] = {"skipped": f"OpenML download/eval failed: {exc}"}

    # 2. Scanpy public single-cell benchmarks (pbmc3k, paul15) if scanpy is installed
    try:
        import scanpy as sc
        sc.settings.datasetdir = data_dir
        for sc_name, loader, lbl_col in (
            ("pbmc3k", sc.datasets.pbmc3k_processed, "louvain"),
            ("paul15", sc.datasets.paul15, "paul15_clusters"),
        ):
            try:
                ad_ds = loader()
                if "X_pca" not in ad_ds.obsm:
                    sc.pp.pca(ad_ds, n_comps=min(50, ad_ds.n_vars - 1))
                X_sc = np.asarray(ad_ds.obsm["X_pca"], dtype=np.float32)
                y_sc = np.asarray(ad_ds.obs[lbl_col].astype(str))
                datasets[sc_name] = _eval_methods(X_sc, y_sc, device, threads)
            except Exception as exc:
                datasets[sc_name] = {"skipped": f"Scanpy dataset failed: {exc}"}
    except ImportError:
        datasets["scanpy_datasets"] = {"skipped": "install optional datasets: pip install scanpy"}

    # 3. Any user-supplied .h5ad atlases placed in data_dir
    h5_files = sorted(data_dir.glob("*.h5ad"))
    if h5_files:
        try:
            import anndata as ad
            for fp in h5_files:
                a = ad.read_h5ad(fp)
                rep = next((k for k in ("X_ventris", "X_scVI", "X_pca_harmony", "X_pca") if k in a.obsm), None)
                X_h = np.asarray(a.obsm[rep] if rep is not None else (a.X.toarray() if hasattr(a.X, "toarray") else a.X), dtype=np.float32)
                y_col = next((c for c in ("cell_type", "celltype", "label", "labels", "louvain", "leiden") if c in a.obs), None)
                if y_col is not None:
                    datasets[fp.stem] = _eval_methods(X_h, np.asarray(a.obs[y_col].astype(str)), device, threads)
        except ImportError:
            datasets["local_h5ad"] = {"skipped": "install anndata to benchmark local .h5ad files"}
    return datasets


def _print_table(summary: dict) -> None:
    print("\n=== FISSURE Public Reproduction Summary ===")
    print(f"Total wall time: {summary['wall_s']:.2f} s | Peak host RSS: {summary['vmhwm_mib']:.1f} MiB")
    for name, rec in summary["nulls_and_invariances"].items():
        status = "PASS" if rec.get("pass", True) else "FAIL"
        print(f"  [NULL/INV] {name:28s}: {status}")
    for name, rec in summary["synthetic_recovery"].items():
        status = "PASS" if rec["pass"] else "FAIL"
        print(f"  [SYNTH]    {name:28s}: {status} | K={rec['k_pred']}/{rec['k_true']} ARI={rec['ari']:.4f} ({rec['wall_s']:.2f}s)")
    if "public_datasets" in summary:
        for ds_name, mdict in summary["public_datasets"].items():
            if "skipped" in mdict:
                print(f"  [PUBLIC]   {ds_name:28s}: skipped ({mdict['skipped']})")
                continue
            parts = []
            for mname, mrec in mdict.items():
                if "skipped" in mrec:
                    parts.append(f"{mname}=skipped")
                else:
                    parts.append(f"{mname}(K={mrec['k_pred']},ARI={mrec['ari']:.3f},{mrec['wall_s']:.1f}s)")
            print(f"  [PUBLIC]   {ds_name:28s}: " + " | ".join(parts))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Reproduce FISSURE null calibration and public open benchmarks.")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--quick", action="store_true", help="Fast (< 60 s) offline verification of all 5 null classes, invariances, and synthetic recovery.")
    mode.add_argument("--all", action="store_true", help="Run full public open datasets (downloaded into --data-dir) plus all 5 null classes.")
    p.add_argument("--data-dir", type=Path, default=Path("./data"), help="Directory for downloaded public datasets and summary JSON (default: ./data).")
    p.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"), help="Compute device (default: auto).")
    p.add_argument("--threads", type=int, default=None, help="Optional CPU thread count.")
    p.add_argument("--out", type=Path, default=None, help="Optional path to write JSON results.")
    args = p.parse_args(argv)

    run_all = bool(args.all)
    t0 = time.perf_counter()
    nulls = run_null_and_invariance_suite(device=args.device, threads=args.threads)
    synth = run_synthetic_recovery_suite(device=args.device, threads=args.threads)
    summary: dict = {
        "mode": "all" if run_all else "quick",
        "nulls_and_invariances": nulls,
        "synthetic_recovery": synth,
    }
    if run_all:
        summary["public_datasets"] = run_public_open_datasets(args.data_dir, device=args.device, threads=args.threads)
    summary["wall_s"] = round(time.perf_counter() - t0, 2)
    summary["vmhwm_mib"] = _rss_mib()
    _print_table(summary)

    out_path = args.out or ((args.data_dir / "reproduce_summary.json") if run_all else None)
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"Saved reproduction summary to {out_path}")

    ok = all(r.get("pass", True) for r in nulls.values()) and all(r["pass"] for r in synth.values())
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
