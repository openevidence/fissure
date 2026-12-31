"""Offline workflow contract tests for FISSURE graph clustering, CLI export, threading, and serialization."""

from __future__ import annotations

import hashlib
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import fissure as _fissure_pkg
from scipy import sparse
from sklearn.metrics import adjusted_rand_score
from sklearn.neighbors import kneighbors_graph

from fissure import Fissure, fissure, tl
from fissure.__main__ import _write_output, main as cli_main


def _knn_sym(X: np.ndarray, k: int = 15) -> sparse.csr_matrix:
    D = kneighbors_graph(X, n_neighbors=k, mode="distance", include_self=False).tocsr()
    # Standard Scanpy/UMAP fuzzy Gaussian edge weights exp(-(d - d_min) / sigma)
    W = D.copy()
    for i in range(W.shape[0]):
        s, e = W.indptr[i], W.indptr[i + 1]
        if e > s:
            ds = W.data[s:e]
            sig = max(float(np.median(ds)), 1e-12)
            W.data[s:e] = np.exp(-np.maximum(ds - float(ds.min()), 0.0) / sig)
    return ((W + W.T) * 0.5).tocsr()


def test_p0_1_precomputed_graph_bbknn_wnn_and_nulls():
    rg = np.random.default_rng(42)
    # 1. Homogeneous Gaussian k-NN nulls (2D, 10D, 32D) & Swiss-roll k-NN null must return K == 1!
    for d in (2, 10, 32):
        X = rg.normal(0.0, 1.0, (500, d))
        m = Fissure("cpu", n_threads=2).fit_graph(_knn_sym(X, 15))
        assert m.n_clusters_ == 1, f"Gaussian {d}D k-NN null split to K={m.n_clusters_}"
    t = rg.uniform(1.5 * np.pi, 4.5 * np.pi, 500)
    h = rg.uniform(0.0, 10.0, 500)
    X_sr = np.column_stack([t * np.cos(t), h, t * np.sin(t)])
    assert Fissure("cpu", n_threads=2).fit_graph(_knn_sym(X_sr, 15)).n_clusters_ == 1

    # 2. BBKNN 2-batch 4-type graph (huge batch shift in raw X, cross-batch edges in graph)
    Xs, ys, bs = [], [], []
    for b in range(2):
        for k in range(4):
            c = np.zeros(12)
            c[k] = 7.0
            Xs.append(rg.normal(0, 1, (100, 12)) + c + b * np.r_[np.zeros(4), np.full(8, 12.0)])
            ys.append(np.full(100, k, int))
            bs.append(np.full(100, b, int))
    X_raw = np.vstack(Xs)
    y_bio = np.concatenate(ys)
    batch = np.concatenate(bs)
    X_bio = X_raw[:, :4]
    rows, cols = [], []
    for b in range(2):
        idx_b = np.flatnonzero(batch == b)
        D2 = np.sum((X_bio[:, None, :] - X_bio[None, idx_b, :]) ** 2, axis=2)
        nn = np.argpartition(D2, 8, axis=1)[:, :8]
        for i in range(len(X_raw)):
            for j in idx_b[nn[i]]:
                if j != i:
                    rows.append(i)
                    cols.append(int(j))
    A_bb = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(X_raw), len(X_raw)))
    A_bb = ((A_bb + A_bb.T) > 0).astype(np.float64).tocsr()
    m_bb = Fissure("cpu", n_threads=2).fit_graph(A_bb)
    assert m_bb.n_clusters_ == 4
    assert adjusted_rand_score(y_bio, m_bb.labels_) >= 0.98

    # 3. WNN multimodal RNA+ADT 3-type graph
    y_wnn = np.repeat([0, 1, 2], 120)
    X_rna = np.vstack([rg.normal(-6, 1, (120, 8)), rg.normal(+6, 1, (240, 8))])
    X_adt = np.vstack([rg.normal(0, 1, (120, 8)), rg.normal(-6, 1, (120, 8)), rg.normal(+6, 1, (120, 8))])
    A_wnn = (0.5 * _knn_sym(X_rna, 15) + 0.5 * _knn_sym(X_adt, 15)).tocsr()
    m_wnn = Fissure("cpu", n_threads=2).fit_graph(A_wnn)
    assert m_wnn.n_clusters_ == 3
    assert adjusted_rand_score(y_wnn, m_wnn.labels_) >= 0.85

    # 4. Disconnected components + isolated singleton & invalid negative / non-square rejection
    A_disc = sparse.block_diag([_knn_sym(rg.normal(0, 1, (60, 4)), 10), _knn_sym(rg.normal(0, 1, (60, 4)), 10), sparse.csr_matrix((1, 1))], format="csr")
    m_disc = Fissure("cpu", n_threads=2).fit_graph(A_disc)
    assert m_disc.n_clusters_ == 3
    with pytest.raises(ValueError, match="non-negative"):
        Fissure("cpu").fit_graph(sparse.csr_matrix(np.array([[0.0, -1.0], [-1.0, 0.0]])))
    with pytest.raises(ValueError, match="square"):
        Fissure("cpu").fit_graph(np.ones((4, 3)))


def test_p0_1_anndata_obsp_restrict_to_cut_and_dendrogram(tmp_path):
    ad = pytest.importorskip("anndata")
    rg = np.random.default_rng(7)
    # 3 top clusters where cluster 0 has 2 sub-clusters separated along dims 4..7!
    X0a = rg.normal(0, 0.5, (100, 8)) + np.r_[-10, 0, 0, 0, -6, 0, 0, 0]
    X0b = rg.normal(0, 0.5, (100, 8)) + np.r_[-10, 0, 0, 0, +6, 0, 0, 0]
    X1 = rg.normal(0, 0.5, (100, 8)) + np.r_[+10, 0, 0, 0, 0, 0, 0, 0]
    X2 = rg.normal(0, 0.5, (100, 8)) + np.r_[0, +10, 0, 0, 0, 0, 0, 0]
    X = np.vstack([X0a, X0b, X1, X2]).astype(np.float32)
    adata = ad.AnnData(X=X)
    adata.obsm["X_pca"] = X
    adata.obsp["connectivities"] = _knn_sym(X[:, :4], 15)  # 3 coarse components in dims 0..3

    # Fit on precomputed obsp graph!
    tl.fissure(adata, obsp="connectivities", key_added="graph_fissure", n_threads=2)
    assert adata.obs["graph_fissure"].nunique() == 3
    # Save & reload .h5ad, then tl.cut() & tl.dendrogram() without refitting!
    p_h5 = tmp_path / "graph_fit.h5ad"
    adata.write_h5ad(p_h5)
    reloaded = ad.read_h5ad(p_h5)
    tl.cut(reloaded, 2, key="graph_fissure", key_added="graph_k2")
    assert reloaded.obs["graph_k2"].nunique() == 2
    tl.dendrogram(reloaded, key="graph_fissure")
    assert "dendrogram_graph_fissure" in reloaded.uns
    assert len(reloaded.uns["dendrogram_graph_fissure"]["categories_ordered"]) == 3

    # restrict_to subclustering on the 200-cell cluster (separating X0a vs X0b via use_rep='X_pca')!
    big_cat = reloaded.obs["graph_fissure"].value_counts().index[0]
    tl.fissure(reloaded, use_rep="X_pca", restrict_to=("graph_fissure", [big_cat]), key_added="sub_fissure", n_threads=2)
    sub_vals = reloaded.obs["sub_fissure"].astype(str)
    assert sub_vals.nunique() == 4
    assert sum(v.startswith(f"{big_cat},") for v in sub_vals.unique()) == 2
    # Non-restricted cells kept exact parent label!
    mask_big = reloaded.obs["graph_fissure"].astype(str) == str(big_cat)
    assert (sub_vals[~mask_big].to_numpy() == reloaded.obs["graph_fissure"].astype(str)[~mask_big].to_numpy()).all()


def test_p0_2_cli_h5ad_export_and_streaming_tsv(tmp_path):
    ad = pytest.importorskip("anndata")
    rg = np.random.default_rng(11)
    X = np.vstack([rg.normal(-5, 1, (100, 8)), rg.normal(+5, 1, (100, 8))]).astype(np.float32)
    p_in = tmp_path / "in.h5ad"
    p_out = tmp_path / "out.h5ad"
    adata_in = ad.AnnData(X=X)
    adata_in.obsm["X_pca"] = X
    adata_in.write_h5ad(p_in)

    rc_code = cli_main([str(p_in), "-o", str(p_out), "--device", "cpu", "--threads", "2"])
    assert rc_code == 0
    adata_out = ad.read_h5ad(p_out)
    assert "fissure" in adata_out.obs
    assert adata_out.obs["fissure"].nunique() == 2

    # Streaming chunked TSV writer: verify 200k rows stream cleanly with exact header & line count
    p_tsv = tmp_path / "stream.tsv"
    lbl = np.arange(200_000, dtype=np.int32) % 7
    _write_output(str(p_tsv), lbl, None)
    with open(p_tsv, "r", encoding="utf-8") as fh:
        header = fh.readline().strip()
        n_lines = sum(1 for _ in fh)
    assert header == "index\tcluster"
    assert n_lines == 200_000


def test_p0_3_n_threads_validation_and_determinism():
    for bad in (0, -2, True, 1.5, "4"):
        with pytest.raises(ValueError, match="n_threads"):
            Fissure("cpu", n_threads=bad)
    rg = np.random.default_rng(19)
    X = np.vstack([rg.normal(0, 1, (300, 16)), rg.normal(0, 1, (300, 16)) + np.r_[6.0, np.zeros(15)]]).astype(np.float32)
    env_before = os.environ.get("FISSURE_NUM_THREADS")
    shas = []
    for nt in (1, 2, 4):
        lbl = fissure(X, device="cpu", n_threads=nt)
        shas.append(hashlib.sha256(np.asarray(lbl, np.int32).tobytes()).hexdigest())
    assert shas[0] == shas[1] == shas[2]
    assert os.environ.get("FISSURE_NUM_THREADS") == env_before


def test_p1_1_save_load_pickle_free_and_h5ad_float32_bloat(tmp_path):
    ad = pytest.importorskip("anndata")
    rg = np.random.default_rng(23)
    X = np.vstack([rg.normal(-6, 1, (300, 16)), rg.normal(0, 1, (300, 16)), rg.normal(+6, 1, (300, 16))]).astype(np.float32)
    Q = np.vstack([rg.normal(-6, 1, (50, 16)), rg.normal(+6, 1, (50, 16)), rg.normal(25, 1, (20, 16))]).astype(np.float32)
    m = Fissure("cpu", n_threads=2).fit(X)
    p_mod = m.save(tmp_path / "model.npz")
    # Confirm archive loads with allow_pickle=False!
    with np.load(p_mod, allow_pickle=False) as z:
        assert "__meta_json__" in z
    m2 = Fissure.load(p_mod, device="cpu", n_threads=2)
    assert np.array_equal(m.labels_, m2.labels_)
    assert np.array_equal(m.cut(2), m2.cut(2))
    p1, n1 = m.predict_proba(Q)
    p2, n2 = m2.predict_proba(Q)
    assert np.allclose(p1, p2, rtol=1e-12, atol=1e-12) and np.allclose(n1, n2, rtol=1e-12, atol=1e-12)
    assert np.array_equal(m.predict(Q), m2.predict(Q))

    # Float32 AnnData X_ref storage keeps X_ref in float32 (no float64 doubling!)
    X_big = np.vstack([rg.normal(-5, 1, (2000, 50)), rg.normal(+5, 1, (2000, 50))]).astype(np.float32)
    adata = ad.AnnData(X=X_big)
    adata.obsm["X_pca"] = X_big
    p_raw = tmp_path / "raw.h5ad"
    p_fit = tmp_path / "fit.h5ad"
    adata.write_h5ad(p_raw)
    tl.fissure(adata, n_threads=2)
    assert adata.uns["fissure"]["X_ref"].dtype == np.float32
    adata.write_h5ad(p_fit)
    # Reload & verify tl.predict works cleanly from float32 X_ref!
    ref = ad.read_h5ad(p_fit)
    q_ad = ad.AnnData(X=X_big[:100].copy())
    q_ad.obsm["X_pca"] = X_big[:100].copy()
    tl.predict(q_ad, ref, device="cpu")
    assert adjusted_rand_score(ref.obs["fissure"].cat.codes.to_numpy()[:100], q_ad.obs["fissure"].cat.codes.to_numpy()) >= 0.99


def test_p1_2_readonly_numba_cache_fallback(tmp_path):
    pytest.importorskip("numba")
    src_pkg = Path(__file__).resolve().parents[1] / "src" / "fissure"
    ro_root = tmp_path / "ro_site"
    ro_pkg = ro_root / "fissure"
    shutil.copytree(src_pkg, ro_pkg, ignore=shutil.ignore_patterns("*.so", "__pycache__", "*.pyc"))
    # Strip write permissions recursively across the entire copied site-packages directory!
    for p in sorted(ro_root.rglob("*"), reverse=True):
        mode = p.stat().st_mode
        os.chmod(p, mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
    os.chmod(ro_root, ro_root.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
    try:
        env = dict(os.environ)
        env.pop("NUMBA_CACHE_DIR", None)
        env["FISSURE_BACKEND"] = "python"
        env["PYTHONPATH"] = str(ro_root)
        env["CUDA_VISIBLE_DEVICES"] = ""
        p = subprocess.run(
            [sys.executable, "-c", "import numpy as np; from fissure import Fissure; rg=np.random.default_rng(0); X=np.vstack([rg.normal(-6,1,(60,6)),rg.normal(6,1,(60,6))]); m=Fissure('cpu',n_threads=1).fit(X); assert m.n_clusters_==2"],
            env=env, capture_output=True, text=True, check=False,
        )
        assert p.returncode == 0, f"Read-only Numba fallback failed:\nSTDOUT:\n{p.stdout}\nSTDERR:\n{p.stderr}"
    finally:
        for p in sorted([ro_root] + list(ro_root.rglob("*"))):
            os.chmod(p, p.stat().st_mode | stat.S_IWUSR)


def test_p1_3_auto_rep_ventris_scvi_and_raw_highd_autopca():
    ad = pytest.importorskip("anndata")
    rg = np.random.default_rng(31)
    # 1. X_ventris prioritized over raw 2000-gene noise X!
    y = np.repeat([0, 1, 2], 80)
    X_noise = sparse.csr_matrix(rg.poisson(0.5, size=(240, 2000)).astype(np.float32))
    X_emb = np.vstack([rg.normal(-6, 1, (80, 10)), rg.normal(0, 1, (80, 10)), rg.normal(+6, 1, (80, 10))]).astype(np.float32)
    adata = ad.AnnData(X=X_noise)
    adata.obsm["X_ventris"] = X_emb
    tl.fissure(adata, n_threads=2)
    assert adata.uns["fissure"]["params"]["use_rep"] == "X_ventris"
    assert adjusted_rand_score(y, adata.obs["fissure"].cat.codes.to_numpy()) >= 0.98

    # 2. X_scVI prioritized over raw X!
    adata2 = ad.AnnData(X=X_noise.copy())
    adata2.obsm["X_scVI"] = X_emb
    tl.fissure(adata2, n_threads=2)
    assert adata2.uns["fissure"]["params"]["use_rep"] == "X_scVI"
    assert adjusted_rand_score(y, adata2.obs["fissure"].cat.codes.to_numpy()) >= 0.98

    # 3. Raw high-D count AnnData with NO obsm automatically projects via HVG+PCA!
    rates = np.full((240, 2000), 0.2, dtype=np.float64)
    rates[:120, :40] = 8.0
    rates[120:, 40:80] = 8.0
    X_cnt = sparse.csr_matrix(rg.poisson(rates).astype(np.float32))
    adata3 = ad.AnnData(X=X_cnt)
    tl.fissure(adata3, n_threads=2)
    assert "X_pca" in adata3.obsm
    assert adata3.obs["fissure"].nunique() == 2


def test_p2_1_backed_readonly_anndata_guard(tmp_path):
    ad = pytest.importorskip("anndata")
    rg = np.random.default_rng(41)
    X = np.vstack([rg.normal(-5, 1, (80, 8)), rg.normal(+5, 1, (80, 8))]).astype(np.float32)
    p = tmp_path / "backed.h5ad"
    a = ad.AnnData(X=X)
    a.write_h5ad(p)

    backed = ad.read_h5ad(p, backed="r")
    try:
        with pytest.raises(ValueError, match="backed='r'"):
            tl.fissure(backed, n_threads=2)
        out = tl.fissure(backed, copy=True, n_threads=2)
        assert out is not None and out.obs["fissure"].nunique() == 2
    finally:
        backed.file.close()


def test_workflow_h5ad_write_roundtrip_all_tl_verbs(tmp_path):
    """Every tl verb produces strictly HDF5-serializable adata.uns (zero IORegistryError)."""
    ad = pytest.importorskip("anndata")
    rg = np.random.default_rng(105)
    X = np.vstack([
        rg.normal(-8, 0.5, (100, 8)),
        rg.normal(+8, 0.5, (100, 8)),
        rg.normal(0, 0.5, (100, 8)) + np.r_[0, 10, 0, 0, 0, 0, 0, 0],
    ]).astype(np.float32)
    adata = ad.AnnData(X=X)
    adata.obsm["X_pca"] = X
    adata.obsp["connectivities"] = _knn_sym(X, 15)

    # 1. tl.fissure (matrix) -> write_h5ad
    tl.fissure(adata, key_added="f_mat", n_threads=2)
    p1 = tmp_path / "m.h5ad"
    adata.write_h5ad(p1)
    r1 = ad.read_h5ad(p1)
    assert r1.obs["f_mat"].nunique() == 3

    # 2. tl.fissure (obsp) -> tl.cut -> tl.dendrogram -> tl.fissure (restrict_to) -> write_h5ad
    tl.fissure(r1, obsp="connectivities", key_added="f_gr", n_threads=2)
    tl.cut(r1, 2, key="f_gr", key_added="f_gr_k2")
    tl.dendrogram(r1, key="f_gr")
    cat0 = str(r1.obs["f_gr"].cat.categories[0])
    tl.fissure(r1, use_rep="X_pca", restrict_to=("f_gr", [cat0]), key_added="f_sub", n_threads=2)
    p2 = tmp_path / "all_verbs.h5ad"
    r1.write_h5ad(p2)
    r2 = ad.read_h5ad(p2)
    assert "f_gr_k2" in r2.obs and "f_sub" in r2.obs and "dendrogram_f_gr" in r2.uns

    # 3. tl.predict -> write_h5ad
    q = ad.AnnData(X=X[:60].copy())
    q.obsm["X_pca"] = X[:60].copy()
    tl.predict(q, r1, key_ref="f_mat", key_added="f_pred", device="cpu")
    p3 = tmp_path / "pred.h5ad"
    q.write_h5ad(p3)
    r3 = ad.read_h5ad(p3)
    assert "f_pred" in r3.obs and "f_pred_novelty" in r3.obs


def test_workflow_pbx_preserves_doublet_obs_columns(tmp_path):
    """read_pbx() and tl.fissure(pbx_path) preserve cell/is_doublet & cell/doublet_prob non-destructively (0 skips!)."""
    ad = pytest.importorskip("anndata")
    import importlib.util
    _spec = importlib.util.spec_from_file_location('_test_pbx_helper', Path(__file__).with_name('test_pbx.py'))
    _mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    write_synthetic_pbx = _mod.write_synthetic_pbx

    rg = np.random.default_rng(404)
    X = np.vstack([rg.normal(-5, 1, (80, 12)), rg.normal(+5, 1, (80, 12))]).astype(np.float32)
    is_dbl = np.zeros(160, dtype=bool)
    is_dbl[::10] = True
    dbl_prob = np.where(is_dbl, 0.92, 0.04).astype("<f4")
    pbx_path = tmp_path / "with_doublets.pbx"
    write_synthetic_pbx(
        pbx_path,
        sparse.csr_matrix(np.abs(X), dtype=np.float32),
        latent=X,
        extra_cell_columns={
            "is_doublet": ("u8", is_dbl.astype(np.uint8)),
            "doublet_prob": ("f32", dbl_prob),
        },
    )
    out = tl.fissure(str(pbx_path), device="cpu", n_threads=2)
    assert "is_doublet" in out.obs and "doublet_prob" in out.obs
    assert np.array_equal(out.obs["is_doublet"].to_numpy(dtype=bool), is_dbl)
    assert np.allclose(out.obs["doublet_prob"].to_numpy(dtype=np.float32), dbl_prob, atol=1e-6)
    p_out = tmp_path / "pbx_clustered.h5ad"
    out.write_h5ad(p_out)
    reloaded = ad.read_h5ad(p_out)
    assert "fissure" in reloaded.obs and "is_doublet" in reloaded.obs

def test_p0_1_graph_edge_cases_directed_selfloops_small_and_saveload(tmp_path):
    """Verify fit_graph handles asymmetric directed graphs, self-loops, small graphs (n=20..50), and save/load."""
    rg = np.random.default_rng(20260)
    # (a) Asymmetric directed k-NN graph (2 clusters) + (b) weighted self-loops (diag != 0)
    X2 = np.vstack([rg.normal(-6, 1, (100, 6)), rg.normal(+6, 1, (100, 6))])
    A_dir = kneighbors_graph(X2, n_neighbors=12, mode="distance", include_self=False).tocsr()
    A_dir.data = np.exp(-A_dir.data)
    # Add non-zero self-loops & duplicate-like asymmetry
    A_dir = (A_dir + sparse.diags(np.full(200, 5.0))).tocsr()
    m_dir = Fissure("cpu", n_threads=2).fit_graph(A_dir)
    assert m_dir.n_clusters_ == 2
    assert adjusted_rand_score(np.repeat([0, 1], 100), m_dir.labels_) >= 0.99

    # (e) Fissure.save() / Fissure.load() round-trip after fit_graph()
    p_g = m_dir.save(tmp_path / "graph_model.npz")
    m_dir2 = Fissure.load(p_g, device="cpu", n_threads=2)
    assert m_dir2.n_clusters_ == m_dir.n_clusters_
    assert np.array_equal(m_dir.labels_, m_dir2.labels_)
    assert np.array_equal(m_dir.cut(1), m_dir2.cut(1))

    # (c) Small graphs n = 20 and n = 50 (connected homogeneous & 2-cluster)
    for n_sm in (20, 50):
        Xs = rg.normal(0, 1, (n_sm, 4))
        As = _knn_sym(Xs, min(8, n_sm - 1))
        ms = Fissure("cpu", n_threads=2).fit_graph(As)
        assert 1 <= ms.n_clusters_ <= n_sm and len(ms.labels_) == n_sm
        X2s = np.vstack([rg.normal(-8, 0.5, (n_sm // 2, 4)), rg.normal(+8, 0.5, (n_sm // 2, 4))])
        m2s = Fissure("cpu", n_threads=2).fit_graph(_knn_sym(X2s, min(10, n_sm // 2 - 1)))
        assert m2s.n_clusters_ == 2


def test_v0260_backed_h5ad_streaming_hvg_pca_parity(tmp_path):
    """Streaming backed='r' raw-count HVG+PCA matches in-memory on CSR, CSC, dense .h5ad, and CLI -o out.h5ad."""
    ad = pytest.importorskip("anndata")
    from scipy import sparse
    from sklearn.metrics import adjusted_rand_score
    from fissure import tl
    from fissure.__main__ import main as cli_main
    from fissure._pbx import fit_pbx_counts_pca, fit_streamed_counts_pca

    rg = np.random.default_rng(19)
    n_pc, n_genes = 200, 300
    blocks = []
    for k in range(3):
        lam = np.full(n_genes, 0.08, dtype=np.float64)
        lam[k * 40 : (k + 1) * 40] = 2.0
        blocks.append(sparse.csr_matrix(rg.poisson(lam, size=(n_pc, n_genes)).astype(np.float32)))
    X_csr = sparse.vstack(blocks, format="csr")
    X_csc = X_csr.tocsc()
    X_den = X_csr.toarray()

    p_csr = tmp_path / "csr.h5ad"
    p_csc = tmp_path / "csc.h5ad"
    p_den = tmp_path / "den.h5ad"
    a_mem = ad.AnnData(X=X_csr)
    a_mem.obs["true_type"] = np.repeat(["A", "B", "C"], n_pc)
    a_mem.write_h5ad(p_csr)
    ad.AnnData(X=X_csc, obs=a_mem.obs.copy(), var=a_mem.var.copy()).write_h5ad(p_csc)
    ad.AnnData(X=X_den, obs=a_mem.obs.copy(), var=a_mem.var.copy()).write_h5ad(p_den)

    gnames = [str(v) for v in a_mem.var_names]
    Z_mem, r_mem = fit_pbx_counts_pca(X_csr, gnames, gnames)
    res_mem = tl.fissure(a_mem, copy=True, device="cpu", n_threads=2)

    for tag, fp in (("csr", p_csr), ("csc", p_csc), ("den", p_den)):
        abk = ad.read_h5ad(fp, backed="r")
        try:
            Z_bk, r_bk = fit_streamed_counts_pca(abk.X, gnames, gnames, slab_rows=128)
            assert np.array_equal(r_mem["hvg_idx"], r_bk["hvg_idx"]), f"HVG mismatch on {tag}"
            assert float(np.max(np.abs(Z_mem - Z_bk))) < 1e-4, f"PCA diff on {tag}"
            res_bk = tl.fissure(abk, copy=True, device="cpu", n_threads=2)
        finally:
            abk.file.close()
        assert not getattr(res_bk, "isbacked", False)
        assert float(adjusted_rand_score(res_mem.obs["fissure"].astype(int), res_bk.obs["fissure"].astype(int))) == 1.0
        # Verify write_h5ad -> read_h5ad round-trip on streamed output!
        rt = tmp_path / f"rt_{tag}.h5ad"
        res_bk.write_h5ad(rt)
        a_rt = ad.read_h5ad(rt)
        assert list(a_rt.obs["true_type"]) == list(a_mem.obs["true_type"])
        assert int(a_rt.obs["fissure"].nunique()) == int(res_mem.obs["fissure"].nunique())

    # CLI fissure csr.h5ad -o out.h5ad preserves obs/var and matches labels!
    p_cli = tmp_path / "cli_out.h5ad"
    assert cli_main([str(p_csr), "-o", str(p_cli), "--threads", "2", "--device", "cpu"]) == 0
    a_cli = ad.read_h5ad(p_cli)
    assert list(a_cli.obs["true_type"]) == list(a_mem.obs["true_type"])
    assert float(adjusted_rand_score(res_mem.obs["fissure"].astype(int), a_cli.obs["fissure"].astype(int))) == 1.0


@pytest.mark.skipif(
    _fissure_pkg._BACKEND != "native" or not os.path.exists("/proc/self/status"),
    reason="native Linux thread pool test",
)
def test_v0260_r2_pool_nthreads_predict_and_no_spin():
    """R2 regression lock: n_threads=1 stays single-threaded in predict/predict_proba, and n_threads=2 after 16 does not spin."""
    env = dict(os.environ)
    env.pop("FISSURE_NUM_THREADS", None)
    env.pop("OMP_NUM_THREADS", None)
    env["FISSURE_BACKEND"] = "native"
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["OPENBLAS_NUM_THREADS"] = "1"
    code = r"""
import os, time, numpy as np
from fissure import Fissure
def n_threads_proc():
    for ln in open("/proc/self/status"):
        if ln.startswith("Threads:"): return int(ln.split()[1])
    return -1
rg = np.random.default_rng(2026)
X = np.vstack([rg.normal(-5, 1, (400, 12)), rg.normal(+5, 1, (400, 12))]).astype(np.float32)
m = Fissure("cpu", n_threads=1).fit(X)
t_fit = n_threads_proc()
_ = m.predict(X[:50])
t_pred = n_threads_proc()
_ = m.predict_proba(X[:50])
t_prob = n_threads_proc()
assert t_fit == 1 and t_pred == 1 and t_prob == 1, f"Spawned extra threads under n_threads=1: {t_fit}, {t_pred}, {t_prob}"

# Spin check: hire up to min(16, cpu_count) workers, then fit with n_threads=2 and verify cpu_s / wall_s stays bounded!
X2 = np.vstack([rg.normal(-5, 1, (2000, 20)), rg.normal(+5, 1, (2000, 20))]).astype(np.float32)
hi = min(16, max(4, os.cpu_count() or 4))
_ = Fissure("cpu", n_threads=hi).fit(X2[:1000])
t0 = time.perf_counter(); c0 = time.process_time()
_ = Fissure("cpu", n_threads=2).fit(X2)
dw = max(time.perf_counter() - t0, 1e-6); dc = time.process_time() - c0
ratio = dc / dw
assert ratio <= 3.5, f"Pool excess workers spun under n_threads=2 after {hi}: cpu/wall={ratio:.2f} (cpu={dc:.3f}s, wall={dw:.3f}s)"
print(f"OK t=({t_fit},{t_pred},{t_prob}) spin_ratio={ratio:.2f}")
"""
    p = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    assert "OK" in p.stdout


def test_v0260_r2_pbx_stream_fallback_no_recursion(tmp_path):
    """R2 regression lock: fit_pbx_counts_pca on >16M-entry negative/NaN dense, CSR, and backed CSC never recurses."""
    ad = pytest.importorskip("anndata")
    from fissure._pbx import fit_pbx_counts_pca

    # Keep n_cells * n_genes > 16,000,000 via 8,500 x 2,000 with small max_hvgs=32? No, guard checks n_cells * min(max_hvgs, n_genes) > 16M!
    # Use 8,500 x 2,000 sparse (very low nnz -> ~2 MiB RAM, < 0.5 s!) with a single negative / NaN entry!
    rg = np.random.default_rng(77)
    n, g = 8500, 2000
    rows = rg.integers(0, n, size=12000)
    cols = rg.integers(0, g, size=12000)
    vals = rg.integers(1, 8, size=12000).astype(np.float32)
    C_csr = sparse.csr_matrix((vals, (rows, cols)), shape=(n, g), dtype=np.float32)
    C_csr.data[0] = np.nan
    gnames = [f"G{j}" for j in range(g)]
    Z_nan, _ = fit_pbx_counts_pca(C_csr, gnames, gnames, max_hvgs=2000, n_pcs=8)
    assert Z_nan.shape == (n, 8) and np.isfinite(Z_nan).all()

    C_neg = sparse.csc_matrix((vals, (rows, cols)), shape=(n, g), dtype=np.float32)
    C_neg.data[0] = -1.0
    p_csc = tmp_path / "neg_csc.h5ad"
    ad.AnnData(X=C_neg).write_h5ad(p_csc)
    bk = ad.read_h5ad(p_csc, backed="r")
    try:
        Z_csc, _ = fit_pbx_counts_pca(bk.X, gnames, gnames, max_hvgs=2000, n_pcs=8)
    finally:
        bk.file.close()
    assert Z_csc.shape == (n, 8) and np.isfinite(Z_csc).all()


def test_v0260_r2_cli_large_backed_preserves_data_and_reps(tmp_path):
    """R2 regression lock: CLI on >20M-entry .h5ad handles --rep counts, low-D X without obsm, and preserves X/uns/layers in -o out.h5ad."""
    ad = pytest.importorskip("anndata")
    rg = np.random.default_rng(123)
    # 1) 11,000 x 2,000 sparse (>20M) with uns['user_key'] and layers['raw_counts']
    n, g = 11_000, 2000
    # 2 clean block-diagonal sparse populations (runs in <1s even under O1+ASan while >20M entries!)
    r_idx = np.concatenate([rg.integers(0, n // 2, size=20_000), rg.integers(n // 2, n, size=20_000)])
    c_idx = np.concatenate([rg.integers(0, 100, size=20_000), rg.integers(100, 200, size=20_000)])
    v_dat = rg.integers(2, 8, size=40_000).astype(np.float32)
    X_sp = sparse.csr_matrix((v_dat, (r_idx, c_idx)), shape=(n, g), dtype=np.float32)
    src = ad.AnnData(X=X_sp)
    src.uns["user_key"] = "keep_me"
    src.layers["raw_counts"] = X_sp.copy()
    p_in = tmp_path / "big_sparse.h5ad"
    p_out = tmp_path / "big_out.h5ad"
    src.write_h5ad(p_in)

    subprocess.run([sys.executable, "-m", "fissure", str(p_in), "--rep", "counts", "-o", str(p_out), "--device", "cpu", "--threads", "2"], check=True)
    rd = ad.read_h5ad(p_out)
    assert rd.X is not None and rd.X.shape == (n, g)
    assert rd.uns.get("user_key") == "keep_me"
    assert "raw_counts" in rd.layers
    assert "fissure" in rd.obs

    # 2) Low-D backed >20M (500,000 x 42? Too slow -> use 420,000 x 50? Even faster: test _load_cli_input directly on 410,000 x 50 or small threshold check!)
    # Use 410,000 x 50? No, 410k x 50 is 82 MB; let's test _load_cli_input directly on 410,000 x 50 (takes 0.3 s to load, proving X is materialized BEFORE close!).
    from fissure.__main__ import _load_cli_input
    p_tall = tmp_path / "tall50.h5ad"
    ad.AnnData(X=np.zeros((410_000, 50), dtype=np.float32)).write_h5ad(p_tall)
    X_tall, bc_tall, _, sentinel = _load_cli_input(str(p_tall), rep="auto")
    assert isinstance(X_tall, np.ndarray) and X_tall.shape == (410_000, 50)
    assert isinstance(sentinel, tuple) and sentinel[0] == "__backed_h5ad__"


def test_v0260_r2_fit_graph_reset_tl_errors_and_isolated_speed():
    """R2 regression lock: fit_graph resets prior fit() state, raises clear ValueErrors, and handles 250 isolated vertices fast."""
    ad = pytest.importorskip("anndata")
    rg = np.random.default_rng(55)
    X2 = np.vstack([rg.normal(-5, 1, (60, 8)), rg.normal(+5, 1, (60, 8))]).astype(np.float32)
    A = kneighbors_graph(X2, n_neighbors=10, mode="connectivity", include_self=False).tocsr()
    m = Fissure("cpu", n_threads=2).fit(X2)
    m.fit_graph(A)
    with pytest.raises(ValueError, match="fit_graph"):
        m.predict(X2[:5])
    with pytest.raises(ValueError, match="fit_graph"):
        m.predict_proba(X2[:5])

    adata = ad.AnnData(X=X2)
    adata.obsp["connectivities"] = A
    tl.fissure(adata, obsp="connectivities", device="cpu", n_threads=2)
    with pytest.raises(ValueError, match="feature reference coordinates"):
        tl.predict(adata[:5].copy(), adata, device="cpu")

    # tl.cut() / tl.dendrogram() after restrict_to raise clear ValueError instead of pandas code error
    tl.fissure(adata, use_rep="X", key_added="parent", device="cpu", n_threads=2)
    tl.fissure(adata, use_rep="X", restrict_to=("parent", ["0"]), key_added="sub", device="cpu", n_threads=2)
    with pytest.raises(ValueError, match="restrict_to"):
        tl.cut(adata, n_clusters=2, key="sub")
    with pytest.raises(ValueError, match="restrict_to"):
        tl.dendrogram(adata, key="sub")

    # Vectorized linkage on 250 isolated vertices finishes in < 1.0 s!
    import time
    A_iso = sparse.csr_matrix((250, 250), dtype=np.float64)
    t0 = time.perf_counter()
    m_iso = Fissure("cpu", n_threads=2).fit_graph(A_iso)
    assert m_iso.n_clusters_ == 250 and (time.perf_counter() - t0) < 1.0


@pytest.mark.parametrize("stored", ["dense", "sparse"])
def test_raw_counts_named_x_read_alike_in_memory_and_on_disk(tmp_path, stored):
    """``use_rep="X"`` on raw counts clusters their principal components, wherever the counts are."""
    ad = pytest.importorskip("anndata")
    rng = np.random.default_rng(3)
    truth = np.repeat(np.arange(3), 200)
    rate = np.exp(rng.normal(0.0, 1.0, 300) + rng.normal(0.0, 0.7, (3, 300)))[truth]
    depth = rng.lognormal(7.5, 0.8, 600)[:, None]
    counts = rng.poisson(rate / rate.sum(axis=1, keepdims=True) * depth).astype(np.float32)
    table = counts if stored == "dense" else sparse.csr_matrix(counts)
    held = ad.AnnData(X=table.copy())
    path = tmp_path / "counts.h5ad"
    held.write_h5ad(path)
    tl.fissure(held, use_rep="X", device="cpu", n_threads=2)
    disk = tl.fissure(ad.read_h5ad(path, backed="r"), use_rep="X", device="cpu", n_threads=2, copy=True)
    assert np.array_equal(held.obs["fissure"].to_numpy(), disk.obs["fissure"].to_numpy())
    assert adjusted_rand_score(truth, held.obs["fissure"]) > 0.95
    assert (held.X != table).sum() == 0  # the counts themselves stay as they were
    # Other cells are placed among the same components, wherever the reference counts are.
    for reference in (held, disk):
        query = ad.AnnData(X=table[::3].copy(), var=held.var.copy())
        tl.predict(query, reference, device="cpu")
        assert np.mean(query.obs["fissure"].to_numpy() == held.obs["fissure"].to_numpy()[::3]) > 0.98

    # Anything but counts is taken as it is.
    scaled = ad.AnnData(X=np.asarray(counts, dtype=np.float32) * 0.5 + 0.25)
    tl.fissure(scaled, use_rep="X", device="cpu", n_threads=2)
    assert scaled.uns["fissure"]["params"]["use_rep"] == "X" and "X_pca" not in scaled.obsm


@pytest.mark.parametrize("stored", ["csr", "csc", "streamed"])
def test_cells_are_placed_among_components_read_in_slabs(tmp_path, stored):
    """Components found on disk, or on more than 16 million counts in memory, place other cells as those found at once do."""
    ad = pytest.importorskip("anndata")
    n, genes = (8100, 2000) if stored == "streamed" else (600, 300)
    rng = np.random.default_rng(3)
    truth = np.repeat(np.arange(3), n // 3)
    rate = np.exp(rng.normal(0.0, 1.0, genes) + rng.normal(0.0, 0.7, (3, genes)))
    counts = np.vstack([rng.poisson(row / row.sum() * 1500.0, (n // 3, genes)) for row in rate]).astype(np.float32)
    table = sparse.csc_matrix(counts) if stored == "csc" else sparse.csr_matrix(counts)
    held = ad.AnnData(X=table)
    if stored == "streamed":
        reference = held
        tl.fissure(reference, use_rep="X", device="cpu", n_threads=2)
    else:
        held.write_h5ad(tmp_path / "counts.h5ad")
        reference = tl.fissure(ad.read_h5ad(tmp_path / "counts.h5ad", backed="r"), use_rep="X", device="cpu", n_threads=2, copy=True)
    assert np.shape(reference.uns["fissure"]["pbx_ref"]["components"]) == (50, genes)
    query = ad.AnnData(X=sparse.csr_matrix(counts[::7]), var=held.var.copy())
    tl.predict(query, reference, device="cpu")
    assert np.array_equal(query.obs["fissure"].to_numpy(), reference.obs["fissure"].to_numpy()[::7])
    assert adjusted_rand_score(truth[::7], query.obs["fissure"]) > 0.95


def _three_types(seed, n):
    """Raw counts of three types; the seed changes the cells, not the types."""
    ad = pytest.importorskip("anndata")
    rng = np.random.default_rng(seed)
    rate = np.random.default_rng(99).gamma(0.6, 1.0, (3, 300))
    label = np.repeat(np.arange(3), n // 3)
    counts = rng.poisson(rate[label] / rate[label].sum(1, keepdims=True) * 3000 * rng.lognormal(0.0, 0.3, (len(label), 1)))
    return ad.AnnData(X=sparse.csr_matrix(counts.astype(np.float32)), obs={"type": label.astype(str)}, var={"gene": [f"g{j}" for j in range(300)]})


def test_the_command_line_places_cells_among_those_of_the_reference(tmp_path):
    """Two files of raw counts: components of its own would give the query other axes than the reference has."""
    from fissure.__main__ import main

    reference, query = _three_types(0, 360), _three_types(6, 360)[::-1].copy()
    query = query[query.obs["type"] != "0"].copy()
    reference.write_h5ad(tmp_path / "reference.h5ad")
    query.write_h5ad(tmp_path / "query.h5ad")
    main([str(tmp_path / "query.h5ad"), "--predict-ref", str(tmp_path / "reference.h5ad"), "-o", str(tmp_path / "out.npy"), "--device", "cpu"])
    tl.fissure(reference, device="cpu")
    name = dict(zip(reference.obs["type"], reference.obs["fissure"].astype(int)))
    np.testing.assert_array_equal(np.load(tmp_path / "out.npy"), [name[t] for t in query.obs["type"]])


def test_components_that_the_query_made_itself_are_not_mixed_up_with_those_of_the_reference():
    reference, query = _three_types(0, 360), _three_types(6, 360)[::-1].copy()
    query = query[query.obs["type"] != "0"].copy()
    tl.fissure(reference, device="cpu")
    tl.fissure(query, device="cpu")
    own = query.obsm["X_pca"].copy()
    tl.predict(query, reference, device="cpu")
    name = dict(zip(reference.obs["type"], reference.obs["fissure"]))
    assert list(query.obs["fissure"]) == [name[t] for t in query.obs["type"]]
    np.testing.assert_array_equal(query.obsm["X_pca"], own)


@pytest.mark.parametrize("stored", ["csr", "csc", "dense"])
def test_cells_that_stay_on_disk_are_placed_like_those_in_memory(tmp_path, stored):
    ad = pytest.importorskip("anndata")
    reference, query = _three_types(0, 360), _three_types(6, 6000)
    tl.fissure(reference, device="cpu")
    expected = tl.predict(query, reference, device="cpu", copy=True)
    query.X = {"csr": query.X, "csc": query.X.tocsc(), "dense": query.X.toarray()}[stored]
    query.write_h5ad(tmp_path / "query.h5ad")
    for copy in (False, True):
        held = ad.read_h5ad(tmp_path / "query.h5ad", backed="r")
        placed = tl.predict(held, reference, device="cpu", copy=copy)
        got = placed if copy else held
        assert list(got.obs["fissure"]) == list(expected.obs["fissure"])
        np.testing.assert_allclose(got.obsm["X_pca"], expected.obsm["X_pca"], rtol=1e-5, atol=1e-5)


def _few_genes(kind, seed, n):
    """Two groups of cells with few genes: measured values, or raw counts."""
    ad = pytest.importorskip("anndata")
    rng = np.random.default_rng(seed)
    level = np.repeat([0, 1], n)[:, None]
    if kind == "values":
        return ad.AnnData(X=rng.normal(6.0 * level, 1.0, (2 * n, 8)).astype(np.float32))
    rate = np.where(level == np.arange(20)[None, :] % 2, 9.0, 1.0)
    return ad.AnnData(X=rng.poisson(rate).astype(np.float32))


@pytest.mark.parametrize("core", ["native", "python"])
@pytest.mark.parametrize("stored", ["csr", "csc", "dense"])
@pytest.mark.parametrize("kind", ["values", "counts"])
def test_few_genes_on_disk_are_placed_like_those_in_memory(tmp_path, monkeypatch, kind, stored, core):
    """With at most 50 genes the table itself is clustered, and new cells are read from the file a few at a time."""
    ad = pytest.importorskip("anndata")
    if core == "python":
        from fissure._core import Fissure as Python

        monkeypatch.setattr(tl, "Fissure", Python)
    reference, query = _few_genes(kind, 4, 200), _few_genes(kind, 5, 150)
    tl.fissure(reference, use_rep="X" if kind == "values" else None, device="cpu")
    assert reference.obs["fissure"].nunique() == 2
    expected = tl.predict(query, reference, device="cpu", copy=True)
    query.X = {"csr": sparse.csr_matrix, "csc": sparse.csc_matrix, "dense": np.asarray}[stored](query.X)
    query.write_h5ad(tmp_path / "query.h5ad")
    for copy in (False, True):
        held = ad.read_h5ad(tmp_path / "query.h5ad", backed="r")
        placed = tl.predict(held, reference, device="cpu", copy=copy)
        got = placed if copy else held
        assert list(got.obs["fissure"]) == list(expected.obs["fissure"])
        np.testing.assert_allclose(got.obs["fissure_confidence"], expected.obs["fissure_confidence"], rtol=1e-6)


def _stored(query, stored, path):
    """The same cells in a file, open for reading."""
    ad = pytest.importorskip("anndata")
    query = query.copy()
    query.X = {"csr": sparse.csr_matrix, "csc": sparse.csc_matrix, "dense": lambda x: x.toarray() if sparse.issparse(x) else np.asarray(x)}[stored](query.X)
    query.write_h5ad(path)
    return ad.read_h5ad(path, backed="r")


@pytest.mark.parametrize("stored", ["csr", "csc", "dense"])
@pytest.mark.parametrize("genes", ["few", "many"])
def test_a_file_without_cells_gets_no_labels(tmp_path, genes, stored):
    make = (lambda seed: _few_genes("counts", seed, 150)) if genes == "few" else (lambda seed: _three_types(seed, 300))
    reference, query = make(0), make(1)[:0].copy()
    tl.fissure(reference, device="cpu")
    for copy in (False, True):
        held = _stored(query, stored, tmp_path / f"query{copy}.h5ad")
        placed = tl.predict(held, reference, device="cpu", copy=copy)
        assert len((placed if copy else held).obs["fissure"]) == 0


def _swapped(query):
    """The same cells with every two neighbouring genes swapped, which exchanges the two groups for who ignores the names."""
    order = np.arange(query.n_vars)
    order[: len(order) // 2 * 2] = order[: len(order) // 2 * 2].reshape(-1, 2)[:, ::-1].ravel()
    return query[:, order].copy()


def _with_another_gene(query):
    ad = pytest.importorskip("anndata")
    wide = ad.AnnData(X=np.c_[np.full((query.n_obs, 1), 7.0, np.float32), np.asarray(query.X)])
    wide.var_names = ["another", *query.var_names]
    return wide


@pytest.mark.parametrize("stored", ["memory", "csr", "csc", "dense"])
@pytest.mark.parametrize("change", [_swapped, _with_another_gene])
@pytest.mark.parametrize("source", ["pbx", "anndata"])
def test_few_genes_are_matched_by_name(tmp_path, source, change, stored):
    from test_pbx import write_synthetic_pbx

    reference, query = _few_genes("counts", 4, 200), _few_genes("counts", 5, 150)
    names = [f"g{j}" for j in range(20)]
    reference.var_names = query.var_names = names
    if source == "pbx":
        write_synthetic_pbx(tmp_path / "reference.pbx", sparse.csr_matrix(reference.X), gene_names=names, gene_ids=names)
        fitted = tl.fissure(tmp_path / "reference.pbx", device="cpu")
    else:
        fitted = tl.fissure(reference, device="cpu", copy=True)
    group = np.asarray(fitted.obs["fissure"].astype(int))
    assert group[0] != group[-1] and (group[:200] == group[0]).all() and (group[200:] == group[-1]).all()
    truth = np.repeat([group[0], group[-1]], 150)
    changed = change(query)
    held = changed if stored == "memory" else _stored(changed, stored, tmp_path / "query.h5ad")
    tl.predict(held, fitted, device="cpu")
    np.testing.assert_array_equal(held.obs["fissure"].astype(int), truth)
    none = changed[:0].copy()
    none = none if stored == "memory" else _stored(none, stored, tmp_path / "none.h5ad")
    tl.predict(none, fitted, device="cpu")
    assert len(none.obs["fissure"]) == 0


def _with_ids_of_its_own(query):
    """Swapped genes under other ids; the names that the reference knows are in a column."""
    other = _swapped(query)
    other.var["gene_name"] = list(other.var_names)
    other.var_names = [f"id{j}" for j in range(other.n_vars)]
    return other


def _without_the_last_gene(query):
    """The remaining genes, swapped."""
    return _swapped(query[:, :-1])


@pytest.mark.parametrize("stored", ["memory", "csr", "csc", "dense"])
@pytest.mark.parametrize("change", [_with_ids_of_its_own, _without_the_last_gene])
def test_few_genes_of_a_pbx_reference_are_matched_as_between_pbx_files(tmp_path, change, stored):
    from test_pbx import write_synthetic_pbx

    reference, query = _few_genes("counts", 4, 200), _few_genes("counts", 5, 150)
    names = [f"g{j}" for j in range(20)]
    reference.var_names = query.var_names = names
    write_synthetic_pbx(tmp_path / "reference.pbx", sparse.csr_matrix(reference.X), gene_names=names, gene_ids=names)
    fitted = tl.fissure(tmp_path / "reference.pbx", device="cpu")
    group = np.asarray(fitted.obs["fissure"].astype(int))
    changed = change(query)
    held = changed if stored == "memory" else _stored(changed, stored, tmp_path / "query.h5ad")
    tl.predict(held, fitted, device="cpu")
    np.testing.assert_array_equal(held.obs["fissure"].astype(int), np.repeat([group[0], group[-1]], 150))


def _placed_by_the_command_line(folder, reference, query, *more):
    from fissure.__main__ import main

    query.write_h5ad(folder / "query.h5ad")
    if not isinstance(reference, str):
        reference.write_h5ad(folder / "reference.h5ad")
        reference = str(folder / "reference.h5ad")
    assert main([str(folder / "query.h5ad"), "--predict-ref", reference, "-o", str(folder / "out.npy"), "--device", "cpu", *more]) == 0
    return np.load(folder / "out.npy")


@pytest.mark.parametrize("case", ["fitted", "fitted on disk", "some of the fitted cells", "log values since", "other key", "own components before"])
def test_the_command_line_takes_a_reference_that_was_fitted_and_saved(tmp_path, case):
    """Such a file has components of its counts, and what it takes to place other cells among them."""
    reference, query = _three_types(0, 360), _three_types(6, 360)[::-1].copy()
    query = query[query.obs["type"] != "0"].copy()
    more = ()
    if case == "own components before":
        reference.obsm["X_pca"] = np.random.default_rng(0).normal(size=(360, 50)).astype(np.float32)
        tl.fissure(reference, use_rep="X", device="cpu")
        more = ("--rep", "X_counts_pca")
    elif case == "fitted on disk":  # the result holds the components, not the counts
        reference = tl.fissure(_stored(reference, "csr", tmp_path / "counts.h5ad"), device="cpu", copy=True)
        assert reference.X is None
    else:
        tl.fissure(reference, device="cpu", key_added="groups" if case == "other key" else "fissure")
    if case == "some of the fitted cells":
        reference = reference[np.random.default_rng(1).permutation(360)[:300]].copy()
    if case == "log values since":
        reference.X = reference.X.log1p()
    placed = _placed_by_the_command_line(tmp_path, reference, query, *more)
    from fissure import Fissure

    rep = "X_counts_pca" if more else "X_pca"
    name = dict(zip(reference.obs["type"], Fissure("cpu").fit(reference.obsm[rep]).labels_))
    assert len(set(name.values())) == 3
    np.testing.assert_array_equal(placed, [name[t] for t in query.obs["type"]])
    assert len(_placed_by_the_command_line(tmp_path, reference, query[:0].copy(), *more)) == 0


def test_the_command_line_leaves_components_alone_that_replaced_the_fitted_ones(tmp_path):
    """Both files got new components together after the reference was fitted: those are comparable, the old ones are gone."""
    reference, query = _three_types(0, 360), _three_types(6, 360)[::-1].copy()
    tl.fissure(reference, device="cpu")
    centres = np.random.default_rng(2).normal(size=(3, 50)) * 10.0
    for table, seed in ((reference, 3), (query, 4)):
        noise = np.random.default_rng(seed).normal(size=(table.n_obs, 50))
        table.obsm["X_pca"] = (centres[table.obs["type"].astype(int)] + noise).astype(np.float32)
    query.X = query.X[:, ::-1].tocsr()  # placed by its counts, no cell would be right
    placed = _placed_by_the_command_line(tmp_path, reference, query)
    from fissure import Fissure

    name = dict(zip(reference.obs["type"], Fissure("cpu").fit(reference.obsm["X_pca"]).labels_))
    np.testing.assert_array_equal(placed, [name[t] for t in query.obs["type"]])


@pytest.mark.parametrize("change", [_swapped, _with_another_gene])
@pytest.mark.parametrize("source", ["pbx", "counts", "fitted", "values"])
def test_the_command_line_matches_few_genes_by_name(tmp_path, source, change):
    from fissure import Fissure
    from test_pbx import write_synthetic_pbx

    kind = "values" if source == "values" else "counts"
    reference, query = _few_genes(kind, 4, 200), _few_genes(kind, 5, 150)
    names = [f"g{j}" for j in range(reference.n_vars)]
    if kind == "values":  # so that the order of the genes matters
        for table in (reference, query):
            table.X[:, ::2] = table.X[::-1, ::2]
    reference.var_names = query.var_names = names
    group = Fissure("cpu").fit(reference.X).labels_
    if source == "pbx":
        write_synthetic_pbx(tmp_path / "reference.pbx", sparse.csr_matrix(reference.X), gene_names=names, gene_ids=names)
        reference = str(tmp_path / "reference.pbx")
    elif source == "fitted":
        tl.fissure(reference, device="cpu")
    placed = _placed_by_the_command_line(tmp_path, reference, change(query))
    np.testing.assert_array_equal(placed, np.repeat([group[0], group[-1]], 150))


def test_the_command_line_names_missing_genes(tmp_path):
    reference, query = _few_genes("values", 4, 200), _few_genes("values", 5, 150)
    reference.var_names = query.var_names = [f"g{j}" for j in range(8)]
    with pytest.raises(ValueError, match="lacks 1 of the 8 genes"):
        _placed_by_the_command_line(tmp_path, reference, query[:, 1:].copy())
    query.var_names = [str(j) for j in range(8)]  # no names: the order is all there is
    assert len(set(_placed_by_the_command_line(tmp_path, reference, query))) == 2


def test_the_command_line_matches_few_genes_of_a_pbx_query_by_name(tmp_path):
    from fissure import Fissure
    from fissure.__main__ import main
    from test_pbx import write_synthetic_pbx

    reference, query = _few_genes("counts", 4, 200), _few_genes("counts", 5, 150)
    reference.var_names = query.var_names = [f"g{j}" for j in range(20)]
    group = Fissure("cpu").fit(reference.X).labels_
    query, names = _swapped(query), [str(g) for g in _swapped(query).var_names]
    write_synthetic_pbx(tmp_path / "query.pbx", sparse.csr_matrix(query.X), gene_names=names, gene_ids=names)
    reference.write_h5ad(tmp_path / "reference.h5ad")
    main([str(tmp_path / "query.pbx"), "--predict-ref", str(tmp_path / "reference.h5ad"), "-o", str(tmp_path / "out.npy"), "--device", "cpu"])
    np.testing.assert_array_equal(np.load(tmp_path / "out.npy"), np.repeat([group[0], group[-1]], 150))


def test_components_of_new_cells_are_stored_under_their_name(tmp_path):
    """A model that was fitted on a .pbx file with many genes, rather than the AnnData that holds it."""
    from fissure import Fissure
    from test_pbx import write_synthetic_pbx

    reference, query = _three_types(0, 360), _three_types(6, 360)
    names = [f"g{j}" for j in range(300)]
    query.var_names = names
    write_synthetic_pbx(tmp_path / "reference.pbx", reference.X, gene_names=names, gene_ids=names)
    model = Fissure("cpu").fit(tmp_path / "reference.pbx")
    tl.predict(query, model, device="cpu")
    assert "X_pca" in query.obsm and "X" not in query.obsm
    name = dict(zip(reference.obs["type"], model.labels_))
    np.testing.assert_array_equal(query.obs["fissure"].astype(int), [name[t] for t in query.obs["type"]])


def test_a_dense_table_on_disk_is_read_a_few_rows_at_a_time(tmp_path):
    from fissure._pbx import rows_of

    table = _stored(_few_genes("values", 4, 50), "dense", tmp_path / "table.h5ad").X
    assert rows_of(table) is table

    class Old:  # how anndata 0.10 tells the way a sparse table is stored
        shape, dtype = (3, 2), np.dtype(np.float32)

        def __init__(self, stored):
            self.format_str = stored

        def __getitem__(self, rows):
            return sparse.csc_matrix(np.ones((3, 2), np.float32))[rows]

    old = Old("csr")
    assert rows_of(old) is old and sparse.issparse(rows_of(Old("csc")))


def _own_components(table):
    """The table with principal components as scanpy writes them."""
    values = np.log1p(table.X.toarray() / table.X.sum(axis=1) * 1e4)
    values = np.asarray(values - values.mean(axis=0))
    u, s, vt = np.linalg.svd(values, full_matrices=False)
    table.obsm["X_pca"], table.varm["PCs"] = (u * s)[:, :20].astype(np.float32), vt[:20].T
    table.X = table.X * 0.5  # no counts any more
    return table


@pytest.mark.parametrize("interface", ["function", "command line"])
@pytest.mark.parametrize("case", ["own", "own, other gene order", "projected", "projected, old axes left", "part of the reference", "no axes"])
def test_components_of_two_tables_are_not_mixed(tmp_path, interface, case):
    """Two tables that each computed components have the same name for different axes."""
    from fissure.__main__ import main

    reference, query = _own_components(_three_types(0, 360)), _own_components(_three_types(6, 240))
    if case == "own, other gene order":
        query = query[:, ::-1].copy()
    elif case.startswith("projected"):
        counts = _three_types(6, 240).X
        fitted = _three_types(0, 360).X
        centre = np.log1p(fitted.toarray() / fitted.sum(axis=1) * 1e4).mean(axis=0)
        query.obsm["X_pca"] = np.asarray((np.log1p(counts.toarray() / counts.sum(axis=1) * 1e4) - centre) @ reference.varm["PCs"], np.float32)
        if case == "projected":
            query.varm["PCs"] = reference.varm["PCs"].copy()
    elif case == "part of the reference":
        query = reference[::3].copy()
    elif case == "no axes":
        del query.varm["PCs"]
    tl.fissure(reference, device="cpu")

    def place():
        if interface == "function":
            tl.predict(query, reference, device="cpu")
            return query.obs["fissure"].astype(int).to_numpy()
        for name, table in (("reference", reference), ("query", query)):
            table.write_h5ad(tmp_path / f"{name}.h5ad")
        main([str(tmp_path / "query.h5ad"), "--predict-ref", str(tmp_path / "reference.h5ad"), "-o", str(tmp_path / "out.npy"), "--device", "cpu"])
        return np.load(tmp_path / "out.npy")

    if case.startswith("own"):
        with pytest.raises(ValueError, match="components of their own"):
            place()
        return
    found = place()
    if case != "no axes":  # nothing tells there
        name = dict(zip(reference.obs["type"], reference.obs["fissure"].astype(int)))
        np.testing.assert_array_equal(found, [name[t] for t in query.obs["type"]])


def _logged(table, base=None):
    """The table as scanpy's normalize_total and log1p leave it."""
    out = table.copy()
    values = out.X.toarray() / out.X.sum(axis=1) * 5000
    out.X = sparse.csr_matrix((np.log1p(values) / (1.0 if base is None else np.log(base))).astype(np.float32))
    out.uns["log1p"] = {"base": base}
    return out


@pytest.mark.parametrize("stored", ["memory", "csr", "csc", "dense"])
@pytest.mark.parametrize("base", [None, 2])
def test_no_logarithm_is_taken_of_a_logarithm(tmp_path, stored, base):
    """A table that scanpy marks as logged gives the components that its counts give."""
    counts = _three_types(0, 360)
    logged = _logged(counts, base) if stored == "memory" else _stored(_logged(counts, base), stored, tmp_path / "table.h5ad")
    expected = tl.fissure(counts, device="cpu", copy=True)
    found = tl.fissure(logged, device="cpu", copy=True)
    np.testing.assert_allclose(np.abs(found.obsm["X_pca"][:, :2]), np.abs(expected.obsm["X_pca"][:, :2]), atol=1e-3)
    assert list(found.obs["fissure"]) == list(expected.obs["fissure"])


@pytest.mark.parametrize("interface", ["function", "command line"])
@pytest.mark.parametrize("case", ["both", "reference", "query"])
def test_counts_and_their_logarithms_are_placed_among_each_other(tmp_path, interface, case):
    reference, query = _three_types(0, 360), _three_types(6, 360)[::-1].copy()
    truth = query.obs["type"].astype(int).to_numpy()
    if case != "query":
        reference = _logged(reference)
    if case != "reference":
        query = _logged(query)
        query.obsm["X_pca"] = np.random.default_rng(0).normal(size=(query.n_obs, 50)).astype(np.float32)  # axes of its own
    if interface == "function":
        tl.fissure(reference, device="cpu")
        tl.predict(query, reference, device="cpu")
        found = query.obs["fissure"].astype(int).to_numpy()
    else:
        tl.fissure(reference, device="cpu")
        found = _placed_by_the_command_line(tmp_path, reference, query)
    name = {t: np.bincount(reference.obs["fissure"].astype(int)[reference.obs["type"] == str(t)]).argmax() for t in range(3)}
    assert len(set(name.values())) == 3 and [name[t] for t in truth] == found.tolist()


def test_other_values_than_logarithms_stay_as_they_are():
    """The mark outlives what is done to the table next: scaled values, or counts that are put back."""
    counts = _three_types(0, 360)
    back = counts.copy()
    back.uns["log1p"] = {"base": None}
    assert np.array_equal(tl.fissure(back, device="cpu", copy=True).obsm["X_pca"], tl.fissure(counts, device="cpu", copy=True).obsm["X_pca"])
    scaled, bare = _logged(counts), _logged(counts)
    scaled.X = (scaled.X.toarray() - scaled.X.toarray().mean(axis=0)).astype(np.float32)
    bare.X = scaled.X.copy()
    del bare.uns["log1p"]
    assert np.array_equal(tl.fissure(scaled, device="cpu", copy=True).obsm["X_pca"], tl.fissure(bare, device="cpu", copy=True).obsm["X_pca"])


@pytest.mark.parametrize("stored", ["memory", "csr"])
def test_logged_cells_get_the_coordinates_of_their_counts(tmp_path, stored):
    """The right group is not enough: cells that were logged twice can still lie nearest to it."""
    from fissure.__main__ import _fitted_spec, _select_anndata_matrix
    from fissure._pbx import counts_of

    def kept(table, name):
        return table if stored == "memory" else _stored(table, stored, tmp_path / name)

    reference, counts = _three_types(0, 360), _three_types(6, 360)
    logged = _logged(counts)
    of_reference, spec = _select_anndata_matrix(kept(_logged(reference), "reference.h5ad"), "auto")
    np.testing.assert_allclose(of_reference[:, :2], _select_anndata_matrix(reference, "auto")[0][:, :2], atol=1e-3)
    expected = _select_anndata_matrix(counts, "auto", spec)[0]
    np.testing.assert_allclose(_select_anndata_matrix(kept(logged, "query.h5ad"), "auto", spec)[0], expected, atol=1e-3)

    tl.fissure(reference, device="cpu")
    of_counts, of_logs = tl.predict(counts, reference, device="cpu", copy=True), tl.predict(kept(logged, "new.h5ad"), reference, device="cpu", copy=True)
    np.testing.assert_allclose(of_logs.obsm["X_pca"], of_counts.obsm["X_pca"], atol=1e-3)

    fitted = _logged(_three_types(0, 360))
    tl.fissure(fitted, device="cpu")
    assert _fitted_spec(fitted[::3].copy(), "X_pca") is not None  # some of the fitted cells
    assert counts_of(logged, {"mode": "float_impute"}) is logged.X  # a reference of values that are no counts


@pytest.mark.parametrize("interface", ["function", "command line"])
def test_the_cells_of_the_reference_are_no_strangers(tmp_path, interface):
    """Their components have a mean of zero, like those of a table of its own, but the axes are the reference's."""
    reference = _own_components(_three_types(0, 360))
    tl.fissure(reference, device="cpu")
    again = reference.copy()
    del again.uns["fissure"]
    if interface == "function":
        tl.predict(again, reference, device="cpu")
        found = again.obs["fissure"].astype(int).to_numpy()
    else:
        found = _placed_by_the_command_line(tmp_path, reference, again)
    assert np.array_equal(found, reference.obs["fissure"].astype(int))
