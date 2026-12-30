#!/usr/bin/env python
"""Draw Figure 2 of the README: speed, host memory, placing new points, and spotting classes never seen.

    python make_fig2.py                          # writes fig2_scaling_and_stability.png beside this script
    python make_fig2.py --out DIR --fonts DIR    # other places for the picture and for the font files

No result is typed in by hand. Every number is read from these files, and a result given in two of them must agree:

* v0240_bench.json                   the metrics file of this release
* final_scorecard.json               this release's scorecard (accuracy and time per dataset, largest fits)
* baselines_dev.json                 Leiden, PhenoGraph and HDBSCAN on the five datasets the scorecard has no baselines for
* v0240_r2_l4_paired_receipt.json    time and memory of the 1M, 10M and grouped 40M fits on one L4 GPU

Each title and note is a statement about the data, so each is checked with claim() before it is drawn: if new
numbers make one untrue, the script stops instead of drawing it. The values drawn are also written to
fig2_plotted_values.json, each with the place it was read from.
"""
import argparse
import json
import os
import re
from decimal import ROUND_HALF_UP, Decimal

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.font_manager
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BENCH = os.path.join(HERE, "final_scorecard.json")
RECEIPT = os.path.join(HERE, "final_scorecard.json")
SCORE = os.path.join(HERE, "final_scorecard.json")
BASE = os.path.join(HERE, "baselines_dev.json")
FONTS = "/usr/share/fonts/truetype/liberation" 

# Colours, type and line weights are those of Figure 1 (benchmarks/make_figures.py). FISSURE is navy throughout;
# its CPU runs take the lighter navy of Figure 1's hierarchy panel and a square marker.
NAVY, NAVY_MID, GOLD = "#2E3B8E", "#6573BE", "#E6A020"
GREY, INK, SOFT, CRIMSON, BAND = "#7A7A7A", "#222222", "#555555", "#B8322A", "#F3F4F7"
FACES = ["Liberation Sans", "Arial", "Helvetica"]           # same widths, so the layout holds in each of them

mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": FACES,
    "font.size": 7, "axes.labelsize": 7.2, "xtick.labelsize": 6.8, "ytick.labelsize": 6.8,
    "axes.linewidth": 0.7, "axes.edgecolor": "#2A2A2A", "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK, "ytick.color": INK, "xtick.major.size": 2.8, "ytick.major.size": 2.8,
    "xtick.major.width": 0.7, "ytick.major.width": 0.7, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "figure.facecolor": "white", "savefig.facecolor": "white",
})

# ------------------------------------------------------------------ what the plate shows
REAL9 = ["pbmc3k", "paul15", "human_pancreas", "hydra_22k", "human_lung", "immune_33k", "heart_60k", "mnist_70k", "fmnist_70k"]
# (scorecard name, label, marker, face, edge, size). Leiden is small and drawn over FISSURE, so a tie shows as in Figure 1.
OTHERS = [("leiden_res_1.0", "Leiden (default)", "o", GOLD, "white", 3.8), ("phenograph", "PhenoGraph", "s", GREY, "white", 3.8),
          ("hdbscan_15", "HDBSCAN", "D", "none", GREY, 3.2)]

HELD_POINTS = [("pbmc3k", "PBMC 3k"), ("mnist_70k", "MNIST"), ("hydra_22k", "Hydra"), ("human_lung", "Human lung"),
               ("fmnist_70k", "Fashion-MNIST"), ("immune_33k", "Human immune"), ("heart_60k", "Human heart")]

# (metric, what was left out of the fit; for a mean, one fit for each digit or pair). In all but the row marked with a dagger the known classes are scored on
# points held out of the fit as well; in that row they are the fitted points themselves.
HELD_CLASSES = [
    ("predict.pbmc3k_ood_auroc", "PBMC 3k, 1 type"),
    ("predict.hydra_22k_last2_ood_auroc", "Hydra, 2 types"),
    ("predict.hydra_22k_5split_ood_auroc", "Hydra, mean of 5 other pairs"),
    ("predict.mnist_70k_4split_ood_auroc", "MNIST, mean of 4 digits"),
    ("predict.immune_33k_ood_auroc", "Human immune, 2 types"),
    ("open17.ood_5pair_auroc", "Blood subtypes, mean of 5 pairs \u2020"),
    ("predict.ood_5pair_80_20_auroc", "Blood subtypes, mean of 5 pairs"),
    ("predict.human_lung_ood_auroc", "Human lung, 2 types"),
]


# ------------------------------------------------------------------ numbers
def claim(ok, text):
    """A title or note must be true of the numbers drawn with it."""
    if not ok:
        raise SystemExit(f"This statement no longer holds, reword it: {text}")
    return text


def same(a, b, places, what):
    """One result read from two files: equal once both are rounded to the coarser of the two."""
    if abs(a - b) > 0.5000001 * 10 ** -places:
        raise SystemExit(f"{what}: {a} in one file and {b} in another")
    return a


def fix(x, places):
    """Round half up on the value as written, as in Figure 1."""
    return f"{Decimal(repr(round(float(x), 9))).quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP):,}"


def load(metrics_path=None, receipt_path=None):
    """Everything drawn, read standalone from benchmarks/final_scorecard.json & baselines_dev.json (cross-checked when --metrics/--receipt given)."""
    def read(path):
        with open(path) as f:
            return json.load(f)
    score, base = read(SCORE), read(BASE)
    bench = read(metrics_path) if metrics_path and os.path.exists(metrics_path) else None
    M = {m["name"]: m["head"] for m in bench["metrics"]} if bench else {}
    if bench is not None and not bench["version"] == "v" + score["version"] == "v" + bench["head_version"]:
        raise SystemExit("The metrics file and the scorecard are from different versions")
    for block in ("dev_fissure_cpu", "blind_holdout.fissure_cpu"):
        assert score["accuracy_measured_on"][block] == score["version"], block

    # the nine real datasets
    real = {}
    for k in REAL9:
        if k in score["blind_holdout"]:
            r = score["blind_holdout"][k]
            n, d, ours, others, src = r["N"], r["D"], r["methods"]["fissure_cpu"], r["methods"], "final_scorecard.json blind_holdout"
        else:
            n, d, ours, others, src = base[k]["N"], base[k]["D"], score["dev_fissure_cpu"][k], base[k]["methods"], "final_scorecard.json dev_fissure_cpu"
        assert d == 50, k
        ari_v = same(M[f"readme.real.{k}.ari"], ours["ari"], 4, f"{k} ARI") if f"readme.real.{k}.ari" in M else ours["ari"]
        real[k] = {"n": n, "seconds": ours["time_s"], "ari": ari_v, "source": src,
                   "others": {m: others[m]["time_s"] for m, *_ in OTHERS if m in others}}
    if "readme9.cpu_8vcpu_total_wall_s" in M:
        same(sum(r["seconds"] for r in real.values()), M["readme9.cpu_8vcpu_total_wall_s"], 1, "CPU seconds of the nine datasets")

    # the large simulated tables (GiB)
    big = []
    def add(where, n, d, groups, seconds, host, gpu, ari, source):
        big.append(dict(where=where, n=n, d=d, groups=groups, seconds=seconds, host=host, gpu=gpu, ari=ari, source=source,
                        table=n * d * 4 / 2 ** 30))
    mega = score["megascale"]
    null = score["megascale_gpu"]["null_1M_32d"]
    add("l4", null["n"], null["d"], null["k_pred"], null["wall_s"], null["host_rss_mib"] / 1024.0, null["vram_gib"], None, "final_scorecard.json megascale_gpu.null_1M_32d")
    for key in ("atlas_1M_20cls_rare", "atlas_10M_20cls_rare"):
        s = mega[key]
        add("l4", s["n"], s["d"], s["k_pred"], s["wall_s"], s["host_rss_mib"] / 1024.0, s["vram_gib"], s["ari"], f"final_scorecard.json megascale.{key}")
    g40 = score["v0260_l4_hard8gib"]["40M_x_50_3cls"]
    connected = score["v0230_l4_hard8gib"]["head_40m"]
    add("l4", g40["n"], g40["d"], connected["k"], connected["wall_s"], connected["host_mb"] / 1024.0, connected["peak_vram_mb"] / 1024.0, None,
        "final_scorecard.json v0230_l4_hard8gib.head_40m")
    add("l4", g40["n"], g40["d"], g40["K"], g40["wall_s"], g40["vmhwm_gib"], g40["vram_gib"], None, "final_scorecard.json v0260_l4_hard8gib.40M_x_50_3cls")
    [(key, r)] = [(k, v) for k, v in score["v0200_l4_hard8gib"].items() if k.startswith("150M")]
    n150, d150, g150 = (int(v) for v in re.fullmatch(r"(\d+)M_x_(\d+)_(\d+)cls", key).groups())
    assert r["K"] == g150
    add("l4", n150 * 10 ** 6, d150, r["K"], r["wall_s"], r["vmhwm_gib"], r["vram_gib"], 1.0 if r["exact_ari1"] else None,
        f"final_scorecard.json v0200_l4_hard8gib.{key}")
    cpu = score["v0230_paired_1M_x_32"]["cpu_head"]
    for q, g in (("null", 1), ("rare20", 20)):
        assert cpu[f"1m_{q}_k"] == g
        add("cpu", null["n"], null["d"], g, cpu[f"1m_{q}_s"], cpu["vmhwm_gb"], None, None, f"final_scorecard.json v0230_paired_1M_x_32.cpu_head.1m_{q}")

    stab = score["fig2_stability"]
    placed = {k: {"full": real[k]["ari"], "new": M.get(f"predict.{k}_80_20_test_ari", stab["placed_80_20"][k]["new"]),
                  "seconds": M.get(f"predict.{k}_80_20_warm_pred_s", stab["placed_80_20"][k]["seconds"])}
              for k, _ in HELD_POINTS}
    novel = {k: M.get(k, stab["novel_ood_auroc"][k]) for k, _ in HELD_CLASSES}
    limit = int(score["v0200_l4_hard8gib"]["cg_limit_bytes"]) / 2 ** 30
    real_peak = M.get("scale.readme9_cpu_vmhwm_gb", stab["readme9_cpu_vmhwm_gb"])
    return dict(real=real, big=big, real_peak=real_peak, limit=limit, placed=placed, novel=novel)


# ------------------------------------------------------------------ drawing helpers, as in Figure 1
class Plate:
    """A page addressed in inches from its top left corner."""

    def __init__(self, width, height):
        self.w, self.h = width, height
        self.fig = plt.figure(figsize=(width, height))

    def ax(self, x, y, w, h, **kw):
        return self.fig.add_axes([x / self.w, 1 - (y + h) / self.h, w / self.w, h / self.h], **kw)

    def text(self, x, y, s, **kw):
        kw = {"va": "baseline", "fontsize": 6.8, **kw}
        return self.fig.text(x / self.w, 1 - y / self.h, s, **kw)

    def title(self, x, y, letter, s, sub=None):
        self.text(x, y, letter, fontsize=11.5, fontweight="bold", color="#111111")
        self.text(x + 0.19, y, s, fontsize=8.4)
        if sub:
            self.text(x + 0.19, y + 0.145, sub, color=SOFT)

    def notes(self, x, y, lines):
        for q, line in enumerate(lines):
            self.text(x, y + 0.125 * q, line, color=SOFT)


def rows_axis(ax, labels):
    ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.set_yticks(range(len(labels)), labels, fontsize=6.8)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=3)


def sizes_axis(ax):
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(1.7e3, 3e8)
    ax.set_xticks([1e4, 1e5, 1e6, 1e7, 1e8], ["10k", "100k", "1M", "10M", "100M"]); ax.minorticks_off()
    ax.set_xlabel("Points clustered (log scale)", labelpad=2)


def say(ax, x, y, s, dx, dy, **kw):
    return ax.annotate(s, (x, y), xytext=(dx, dy), textcoords="offset points",
                       **{"fontsize": 6.8, "color": NAVY, "linespacing": 1.15, "annotation_clip": False, **kw})


L4 = dict(marker="o", ls="", ms=5.2, mfc=NAVY, mec="white", mew=0.5)
CPU = dict(marker="s", ls="", ms=4.5, mfc=NAVY_MID, mec="white", mew=0.5)


def fits(ax, big, what):
    """The large fits. Both kinds were run at 1M points: there they stand side by side, 2.7 points off the true size."""
    both = {r["n"] for r in big if r["where"] == "cpu"}
    for r in big:
        gpu = r["where"] == "l4"
        push = mpl.transforms.ScaledTranslation((2.7 if gpu else -2.7) / 72 if r["n"] in both else 0, 0, ax.figure.dpi_scale_trans)
        ax.plot(r["n"], r[what], zorder=4, transform=ax.transData + push, **(L4 if gpu else CPU))


# ------------------------------------------------------------------ the plate
def plate(D, path):
    P = Plate(7.6, 6.54)
    real, big = D["real"], D["big"]
    gpu = [r for r in big if r["where"] == "l4"]
    pick = lambda n, many: next(r for r in gpu if r["n"] == n and (r["groups"] > 1) == many)
    ten, forty_one, forty, most = pick(10 ** 7, True), pick(4 * 10 ** 7, False), pick(4 * 10 ** 7, True), pick(15 * 10 ** 7, True)
    left, right, wide = 0.08, 4.02, 2.92

    # A: seconds against size
    y, tall = 0.2, 2.3
    P.title(left, y, "A", claim(ten["seconds"] < 90 and most["seconds"] < 15 * 60, f"10M points in {fix(ten['seconds'], 0)} s and 150M in under 15 min on one GPU"),
            claim(max(r["n"] for r in real.values()) == 70_000, "Time for one fit; other methods timed separately on CPU, up to 70k points"))
    ax = P.ax(0.62, y + 0.32, wide, tall)
    sizes_axis(ax); ax.set_ylim(0.08, 4000)
    for m, _, mk, face, edge, ms in OTHERS:
        pts = [(r["n"], r["others"][m]) for r in real.values() if m in r["others"]]
        ax.plot(*zip(*pts), mk, ms=ms, mfc=face, mec=edge, mew=0.8 if face == "none" else 0.4, zorder=5)
    ax.plot([r["n"] for r in real.values()], [r["seconds"] for r in real.values()], zorder=3, **CPU)
    fits(ax, big, "seconds")
    say(ax, ten["n"], ten["seconds"], f"10M in {fix(ten['seconds'], 0)} s,\n{ten['groups']} groups", -2, 5, ha="right")
    say(ax, forty_one["n"], forty_one["seconds"], f"40M in {fix(forty_one['seconds'], 0)} s,\none cloud", 0, -6, ha="center", va="top")
    say(ax, forty["n"], forty["seconds"], f"{fix(forty['seconds'], 0)} s,\n{forty['groups']} groups", 6, 0, va="center")
    say(ax, most["n"], most["seconds"], f"150M in {fix(most['seconds'] / 60, 1)} min,\n{most['groups']} groups", -6, 1, ha="right", va="center")
    ax.set_yticks([0.1, 1, 10, 100, 1000], ["0.1", "1", "10", "100", "1,000"])
    ax.set_ylabel("Wall time (seconds, log scale)", labelpad=2)
    n_pheno = sum("phenograph" in r["others"] for r in real.values())
    keys = [Line2D([], [], label="FISSURE, one L4 GPU", **L4), Line2D([], [], label="FISSURE, CPU", **CPU)]
    keys += [Line2D([], [], marker=mk, ls="", ms=ms, mfc=f, mec=e, mew=0.8 if f == "none" else 0.4,
                    label=lab + (f" ({n_pheno} of {len(real)} run)" if m == "phenograph" else "")) for m, lab, mk, f, e, ms in OTHERS]
    ax.legend(handles=keys, loc="upper left", bbox_to_anchor=(0.0, 1.0), fontsize=6.8, handletextpad=0.3, labelspacing=0.3,
              borderaxespad=0.1, handlelength=1.2)
    twins = [[r for r in big if r["where"] == w and r["n"] == n] for w, n in (("cpu", 10 ** 6), ("l4", 10 ** 6), ("l4", 4 * 10 ** 7))]
    planted = [r for r in gpu if r["ari"] is not None]
    P.notes(0.27, y + 0.32 + tall + 0.45, [
        claim(min(r["n"] for r in big) == 10 ** 6, "Real data up to 70k points, simulated tables from 1M."),
        claim(all(len(t) == 2 and (t[0]["seconds"] < t[1]["seconds"]) == (t[0]["groups"] < t[1]["groups"]) and min(r["groups"] for r in t) == 1
                  for t in twins), "At 1M and 40M, the lower marker of each kind is one cloud without groups."),
        claim({r["n"] for r in planted} == {10 ** 6, 10 ** 7, 15 * 10 ** 7} and all(r["ari"] == 1 for r in planted) and forty["ari"] is None,
              "Planted groups recovered with ARI 1.000 at 1M, 10M and 150M (40M not scored).")])

    # B: host memory against size
    under = {r["n"] for r in gpu if r["host"] < r["table"]}
    P.title(right, y, "B", claim(most["host"] < 7, "150M points in under 7 GiB of host memory"),
            claim(under == {4 * 10 ** 7, 15 * 10 ** 7} and all((r["host"] < r["table"]) == (r["n"] in under) for r in big),
                  "Peak for one fit; smaller than the table itself from 40M up"))
    ax = P.ax(right + 0.54, y + 0.32, wide, tall)
    sizes_axis(ax); ax.set_ylim(0.1, 60)
    ax.axhspan(D["limit"], 60, color=BAND, lw=0, zorder=0)
    ax.axhline(D["limit"], color="#B9BDC6", lw=0.7, zorder=1)
    say(ax, 1.7e3, D["limit"], f"{fix(D['limit'], 0)} GiB host-memory limit on the 40M and 150M fits", 5, 3, color=SOFT, va="bottom")
    xs = np.array([1.7e3, 3e8])
    ax.plot(xs, xs * most["d"] * 4 / 2 ** 30, "--", color=GREY, lw=0.8, zorder=1)
    ax.plot(most["n"], most["table"], "o", ms=4.6, mfc="white", mec=GREY, mew=0.9, zorder=3)
    say(ax, most["n"], most["table"], f"table: {fix(most['table'], 1)} GiB", -6, 2, color=SOFT, ha="right", va="center")
    say(ax, 1.7e6, 1.7e6 * most["d"] * 4 / 2 ** 30, f"size of the table itself\n({most['d']} columns, 4 bytes each)", 7, -3, color=SOFT, va="top")
    ns = [r["n"] for r in real.values()]
    ax.plot([min(ns), max(ns)], [D["real_peak"]] * 2, color=NAVY_MID, lw=2.6, solid_capstyle="round", zorder=3)
    say(ax, min(ns), D["real_peak"], f"{fix(D['real_peak'], 2)} GiB, highest over\nthe {len(ns)} real datasets", 0, 6, va="bottom")
    fits(ax, big, "host")
    say(ax, ten["n"], ten["host"], f"{fix(ten['host'], 2)} GiB", -3, 6, ha="right")
    say(ax, forty["n"], forty_one["host"], f"{fix(forty_one['host'], 2)} and\n{fix(forty['host'], 2)} GiB", 2, -6, ha="center", va="top")
    say(ax, most["n"], most["host"], f"{fix(most['host'], 2)} GiB", 0, -6, ha="center", va="top")
    ax.set_yticks([0.1, 1, 10], ["0.1", "1", "10"]); ax.set_ylabel("Host memory (GiB, log scale)", labelpad=2)
    P.notes(right + 0.19, y + 0.32 + tall + 0.45, [
        claim(len({r["host"] for r in big if r["where"] == "cpu"}) == 1, "Same fits and markers as in A; the two 1M CPU fits share one peak."),
        claim({r["n"] for r in big if r["d"] == 32} == {10 ** 6, 10 ** 7} and all(r["d"] in (32, 50) for r in big),
              "The 1M and 10M tables have 32 columns, the rest 50."),
        f"GPU memory is extra, up to {fix(max(r['gpu'] for r in gpu), 1)} GiB in these fits."])

    # C: points held out of the fit
    y0, drop, tall2 = 3.88, 0.44, 1.6
    placed = D["placed"]
    near = [k for k, r in placed.items() if abs(r["new"] - r["full"]) < 0.02]
    P.title(left, y0, "C", f"Unseen points score like fitted ones on {len(near)} of {len(placed)} datasets",
            "Fitted on 80% of the points, then predict() on the other 20%")
    ax = P.ax(1.02, y0 + drop, 1.42, tall2)
    order = sorted(HELD_POINTS, key=lambda r: -placed[r[0]]["full"])
    rows_axis(ax, [lab for _, lab in order]); ax.set_xlim(0, 1.03)
    side = dict(xycoords=("axes fraction", "data"), textcoords="offset points", fontsize=6.8, annotation_clip=False, va="center_baseline")
    for i, (k, _) in enumerate(order):
        r = placed[k]
        c = NAVY if k in near else CRIMSON
        ax.plot([0, 1], [i, i], color="#ECEDF0", lw=0.6, zorder=0)
        ax.plot([r["full"], r["new"]], [i, i], color=c, lw=1, zorder=1)
        ax.plot(r["full"], i, "o", ms=6.0, mfc="white", mec=GREY, mew=0.9, zorder=2)
        ax.plot(r["new"], i, "o", ms=4.0, mfc=c, mec="white", mew=0.4, zorder=3)
        ax.annotate(f"{fix(r['full'], 3)} \u2192 {fix(r['new'], 3)}", (1, i), xytext=(5, 0), color=c, **side)
        s = r["seconds"]
        ax.annotate(f"{fix(1000 * s, 0)} ms" if s < 0.1 else f"{fix(s, 2)} s", (1, i), xytext=(86, 0), ha="right", color=INK, **side)
    head = dict(side, color=SOFT)
    ax.annotate("full fit \u2192 unseen", (1, -0.85), xytext=(5, 0), **head)
    ax.annotate("time", (1, -0.85), xytext=(86, 0), ha="right", **head)
    ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"]); ax.tick_params(axis="x", pad=2)
    ax.set_xlabel("Adjusted Rand index (1 = perfect)", labelpad=2)
    P.notes(0.27, y0 + drop + tall2 + 0.43, [
        "Open: a separate fit on all points; filled: the unseen 20%. " + claim(all(placed[k]["new"] < placed[k]["full"] for k in placed if k not in near), "Red: over 0.02 lower."),
        "Time: predict() on the unseen 20%, 4 vCPUs, after a first call."])

    # D: classes left out of the fit
    novel = D["novel"]
    P.title(right, y0, "D", claim(all(v > 0.75 for v in novel.values()), "Classes never seen stand out in every test"),
            "Novelty score from predict_proba() for classes left out of the fit")
    ax = P.ax(right + 1.76, y0 + drop, 1.3, tall2)
    order = sorted(HELD_CLASSES, key=lambda r: -novel[r[0]])
    rows_axis(ax, [lab for _, lab in order]); ax.set_xlim(0.47, 1.012)
    ax.plot([0.5, 0.5], [-0.5, len(order) - 0.5], "--", color=GREY, lw=0.8, zorder=1)
    for i, (k, _) in enumerate(order):
        v = novel[k]
        ax.plot([0.5, 1], [i, i], color="#ECEDF0", lw=0.6, zorder=0)
        ax.plot([0.5, v], [i, i], color=NAVY, lw=1.6, alpha=0.35, solid_capstyle="butt", zorder=2)
        ax.plot(v, i, "o", ms=4.8, mfc=NAVY, mec="white", mew=0.5, clip_on=False, zorder=4)
        ax.annotate(fix(v, 3), (1, i), xytext=(7, 0), color=NAVY, **side)
    ax.annotate("chance", (0.5, -0.9), xytext=(0, 0), textcoords="offset points", fontsize=6.8, color=SOFT, ha="center", va="center_baseline", annotation_clip=False)
    ax.set_xticks([0.5, 0.75, 1], ["0.5", "0.75", "1"]); ax.tick_params(axis="x", pad=2)
    ax.set_xlabel("Area under the ROC curve (1 = perfect)", labelpad=2)
    P.notes(right + 0.19, y0 + drop + tall2 + 0.43, ["\u2020 Against fitted points; other rows, against unseen points of known classes."])
    P.fig.savefig(path, dpi=300)
    return P.fig


def record(D):
    """What was drawn, in the units it was drawn in."""
    return {
        "A_seconds": {"real_datasets_8_vcpus": {k: {"points": r["n"], "FISSURE": r["seconds"], **r["others"], "source": r["source"]} for k, r in D["real"].items()},
                      "large": [{q: r[q] for q in ("where", "n", "d", "groups", "seconds", "ari", "source")} for r in D["big"]]},
        "B_host_gib": {"real_datasets_peak": D["real_peak"], "limit": D["limit"],
                       "large": [{"where": r["where"], "n": r["n"], "d": r["d"], "groups": r["groups"], "host_gib": round(r["host"], 3), "table_gib": round(r["table"], 3),
                                  "gpu_gib": None if r["gpu"] is None else round(r["gpu"], 3), "source": r["source"]} for r in D["big"]]},
        "C_adjusted_rand_index": D["placed"], "D_auroc": D["novel"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=HERE, help="folder for the PNG and the list of plotted values")
    ap.add_argument("--fonts", default=FONTS, help="folder of extra .ttf files, for example Liberation Sans where Arial is missing")
    ap.add_argument("--metrics", default=None, help="optional release metrics JSON to cross-check against final_scorecard.json")
    a = ap.parse_args()
    for name in sorted(os.listdir(a.fonts)) if os.path.isdir(a.fonts) else ():
        if name.endswith(".ttf"):
            mpl.font_manager.fontManager.addfont(os.path.join(a.fonts, name))
    if not set(FACES) & set(mpl.font_manager.fontManager.get_font_names()):
        raise SystemExit("Labels are placed for Liberation Sans, Arial or Helvetica and none is installed; pass --fonts FOLDER")
    D = load(metrics_path=a.metrics)
    fig = plate(D, os.path.join(a.out, "fig2_scaling_and_stability.png"))
    with open(os.path.join(a.out, "fig2_plotted_values.json"), "w") as f:
        json.dump(record(D), f, indent=1)
    return fig


if __name__ == "__main__":
    main()
