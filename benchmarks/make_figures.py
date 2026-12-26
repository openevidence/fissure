#!/usr/bin/env python
"""Draw the two benchmark plates shown in the README.

    python benchmarks/make_figures.py                 # writes docs/fig1_*.png, and docs/fig2_*.png when it is due
    python benchmarks/make_figures.py --sync --release-table PATH      # first refreshes the embedded release table

Nothing is typed in by hand. Numbers come from three places:

* final_scorecard.json   FISSURE results of this release (next to this script). If the metrics file of
                         the release is found (--metrics), a result given in both must be the same.
* baselines_dev.json     Leiden, Louvain, PhenoGraph and HDBSCAN on the same inputs
* the release table      the last release that was timed run by run against the one before it and given
                         the full set of tables without structure. The full table is read when it is
                         found (--release-table); otherwise the part the plates use is taken from
                         RELEASE_TABLE below. If both exist they must agree. The false-split counts of
                         the release before the previous one come from that release's table.

The release table can be older than the scorecard. Plate 1 then labels its panel B with the release that
was counted, and plate 2, which is mostly timings, is left as it was.

Each panel title is a statement about the data, so each is checked with claim() before it is drawn:
if new numbers make a title untrue the script stops instead of drawing it.
"""
import argparse
import json
import os
import pprint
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

# One colour per meaning, distinguishable with colour-vision deficiency and paired with a marker shape.
NAVY, GOLD, GOLD_INK, TEAL, PLUM = "#2E3B8E", "#E6A020", "#8F5A00", "#0F7D72", "#94559F"
GREY, LIGHT, INK, SOFT, CRIMSON, BAND = "#7A7A7A", "#D5D8DE", "#222222", "#555555", "#B8322A", "#F3F4F7"
HARDWARE = {"l4": ("L4 GPU", NAVY, "o"), "h100": ("H100 GPU", TEAL, "D"), "cpu": ("8-core CPU", PLUM, "s")}

FACES = ["Liberation Sans", "Arial", "Helvetica"]           # same widths, so the layout holds in each of them

mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": FACES,
    "font.size": 7, "axes.labelsize": 7.2, "xtick.labelsize": 6.8, "ytick.labelsize": 6.8,
    "axes.linewidth": 0.7, "axes.edgecolor": "#2A2A2A", "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK, "ytick.color": INK, "xtick.major.size": 2.8, "ytick.major.size": 2.8,
    "xtick.major.width": 0.7, "ytick.major.width": 0.7, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "figure.facecolor": "white", "savefig.facecolor": "white",
})

# BEGIN RELEASE TABLE (written by --sync)
RELEASE_TABLE = {'version': '0.16.0',
 'previous': '0.15.0',
 'before': '0.14.0',
 'wall_s': {'atlas_1M_32': {'cpu': [[21.0525, 22.5183, 22.9955], [21.8044, 21.7177, 21.7052]],
                            'l4': [[22.2376, 22.5993, 22.36], [11.5866, 11.545, 11.6145]],
                            'h100': [[11.5831, 11.8991, 12.0696], [5.2804, 5.26, 5.166]]},
            'davie_57k': {'cpu': [[8.9063, 9.0977, 9.2447], [8.9043, 9.1288, 9.15]]},
            'denoised_dup_gene_8776x2000_f32': {'cpu': [[3.3478, 3.6204, 3.8752], [3.247, 3.3053, 3.475]]},
            'fmnist_70k': {'cpu': [[2.3721, 2.3135, 2.2983], [3.0669, 2.9814, 2.9259]],
                           'l4': [[3.6063, 3.4238, 3.5538], [3.6307, 3.6199, 3.7566]]},
            'gauss_1M_32': {'cpu': [[11.5463, 11.3405, 11.4765], [11.4624, 11.6139, 11.2693]],
                            'l4': [[4.8158, 4.9261, 4.7827], [2.7591, 2.9221, 2.9443]],
                            'h100': [[2.4521, 3.1654, 2.764], [1.5784, 1.6725, 1.5661]]},
            'gauss_1M_50': {'cpu': [[16.5283, 15.1987, 15.4403], [15.5866, 15.6799, 15.5688]],
                            'l4': [[5.9915, 6.1088, 6.0332], [3.5678, 3.7018, 3.4506]]},
            'gauss_200k_50': {'cpu': [[6.1549, 6.0332, 5.9398], [5.655, 5.8289, 5.257]],
                              'l4': [[4.4979, 4.6269, 4.7537], [3.0888, 2.9403, 2.9017]]},
            'gauss_68k_1152': {'cpu': [[28.6727, 29.7078, 29.7166], [28.5004, 28.1867, 27.5474]],
                               'l4': [[19.8733, 20.4002, 20.2162], [23.2447, 23.6513, 23.9213]],
                               'h100': [[10.7034, 10.4553, 10.5591], [10.3749, 10.4005, 10.2549]]},
            'heart_60k': {'cpu': [[3.2541, 3.3103, 3.1139], [3.215, 3.2759, 3.2192]],
                          'h100': [[1.8461, 1.8758, 1.8797], [1.3589, 1.366, 1.4045]],
                          'l4': [[3.7753, 3.7159, 3.7306], [2.4135, 2.4034, 2.3703]]},
            'hydra_22k': {'cpu': [[0.9694, 0.9466, 0.9544], [0.9641, 0.9755, 0.9473]],
                          'l4': [[1.9002, 1.8821, 1.8207], [1.4018, 1.3645, 1.3855]]},
            'immune_33k': {'cpu': [[1.3066, 1.2569, 1.3209], [1.2643, 1.2987, 1.3386]],
                           'l4': [[2.0466, 2.0134, 1.9876], [1.6961, 1.6921, 1.6944]]},
            'lowrank_8000x2000_r50_f64': {'cpu': [[2.8509, 2.7502, 2.9299], [2.8206, 2.7786, 2.9626]]},
            'mnist_70k': {'cpu': [[3.1014, 3.0969, 3.0144], [2.9455, 3.0666, 3.0475]],
                          'l4': [[3.3129, 3.1969, 3.1062], [2.2834, 2.3055, 2.2331]],
                          'h100': [[1.9213, 1.7789, 1.8021], [1.4193, 1.2994, 1.3122]]},
            'nmf20_3005x2000_f32': {'cpu': [[3.9895, 3.7774, 3.7302], [3.8932, 3.7696, 3.595]]},
            'packer_89k': {'cpu': [[10.931, 10.3435, 10.7], [10.5207, 10.3975, 10.0314]],
                           'l4': [[10.0209, 9.8781, 9.8002], [5.6604, 5.5888, 5.5349]],
                           'h100': [[4.9328, 4.9691, 4.9559], [2.8635, 2.8685, 2.8739]]},
            'pbmc68k_50': {'cpu': [[2.5815, 2.5662, 2.6192], [2.5934, 2.5273, 2.6321]],
                           'l4': [[2.9077, 2.9692, 2.8563], [1.9813, 2.0548, 2.1194]],
                           'h100': [[1.754, 1.7604, 1.767], [1.2826, 1.2614, 1.2241]]},
            'varied_scale_3000x2000_r50_f32': {'cpu': [[3.3021, 3.4566, 3.6483], [3.2943, 4.4002, 3.4935]]},
            'wide_20k_2000_554const_11dep': {'cpu': [[12.1071, 11.3549, 11.8905], [12.2063, 11.6313, 12.1149]]},
            'gastrulation_full': {'cpu': [[6.9171, 6.9474, 7.3762], [8.1849, 7.7651, 8.2745]]},
            'hierarchical_tree_30k': {'cpu': [[1.2815, 1.2923, 1.2119], [1.157, 1.1541, 1.1711]],
                                      'l4': [[2.2625, 2.2943, 2.2637], [2.1682, 2.23, 2.2505]]},
            'multiscale_imbalanced_40k': {'cpu': [[1.4067, 1.3508, 1.2597], [1.3289, 1.2756, 1.1994]],
                                          'l4': [[1.8573, 1.9069, 1.8996], [1.8847, 1.9016, 1.8855]]},
            'null_smooth_traj_10k': {'cpu': [[0.218, 0.2228, 0.222], [0.222, 0.2175, 0.2262]],
                                     'l4': [[0.4711, 0.4698, 0.463], [0.4389, 0.4668, 0.4321]]},
            'zeisel': {'cpu': [[0.1323, 0.1388, 0.141], [0.1459, 0.1438, 0.1408]]},
            'grouped_1M_50': {'l4': [[25.6161, 25.0714, 25.7199], [13.9084, 14.1151, 14.014]],
                              'h100': [[12.9011, 12.987, 13.983], [6.0761, 6.422, 6.0674]]},
            'atlas_10M_32': {'h100': [[37.8791, 37.2642, 37.3069], [14.6409, 12.9765, 12.9196]]},
            'nested_10M': {'h100': [[43.8689, 45.1476, 44.4239], [17.4566, 14.8144, 14.5034]]},
            'null_iso_gauss_10k': {'l4': [[1.124, 0.586, 0.5793], [2.4757, 0.5285, 0.5012]],
                                   'cpu': [[0.2728, 0.2944, 0.2942], [0.2535, 0.2578, 0.2729]]},
            'null_aniso_gauss_10k': {'l4': [[0.545, 0.5535, 0.5653], [0.5015, 0.4779, 0.4864]],
                                     'cpu': [[0.2571, 0.245, 0.2474], [0.2434, 0.2402, 0.2442]]},
            'null_student_t_10k': {'l4': [[0.5694, 0.5473, 0.5574], [0.5766, 0.5017, 0.5098]],
                                   'cpu': [[0.2921, 0.3018, 0.2754], [0.292, 0.2811, 0.2734]]},
            'null_swiss_roll_3d_15k': {'l4': [[1.0416, 1.0248, 1.0258], [0.8369, 0.8147, 0.9]],
                                       'cpu': [[0.5425, 0.6119, 0.643], [0.4863, 0.5535, 0.5904]]},
            'null_uniform_sheet_10k': {'l4': [[0.7914, 0.7703, 0.7795], [0.6298, 0.6408, 0.6254]],
                                       'cpu': [[0.4426, 0.4139, 0.4219], [0.4474, 0.4225, 0.4015]]},
            'rare_extreme_50k': {'l4': [[1.5549, 1.5819, 1.5542], [1.1484, 1.1874, 1.1312]],
                                 'cpu': [[1.8986, 1.7971, 1.834], [1.6947, 1.7685, 1.7452]]},
            'human_pancreas': {'l4': [[0.8536, 0.8654, 0.879], [0.7752, 0.7869, 0.7987]],
                               'cpu': [[0.4581, 0.463, 0.4578], [0.4489, 0.482, 0.455]]},
            'human_lung': {'l4': [[2.485, 2.3506, 2.3851], [1.823, 1.8344, 1.7872]],
                           'cpu': [[1.2148, 1.2815, 1.2345], [1.2024, 1.2567, 1.2299]]},
            'pbmc3k': {'l4': [[0.2568, 0.2625, 0.2717], [0.2776, 0.2668, 0.2807]],
                       'cpu': [[0.0809, 0.0839, 0.0806], [0.0814, 0.093, 0.0832]]},
            'paul15': {'l4': [[0.2942, 0.2697, 0.2695], [0.294, 0.2772, 0.2879]],
                       'cpu': [[0.1138, 0.0981, 0.1016], [0.1031, 0.101, 0.1051]]},
            'atlas_100M_50': {'l4': [[540.288], [261.321]]},
            'connected_100M_50': {'l4': [[280.964, 268.133, 295.143], [119.549, 120.971, 128.421]]},
            'atlas_20M_50_far': {'l4': [[119.203], [53.632]]},
            'atlas_20M_50_near': {'l4': [[160.488], [119.84]]}},
 'peak_mib': {'atlas_1M_32': {'cpu': [564.9233, 565.13], 'l4': [649.8433, 1010.1933], 'h100': [665.3067, 1507.2467]},
              'davie_57k': {'cpu': [192.21, 242.41]},
              'denoised_dup_gene_8776x2000_f32': {'cpu': [265.75, 271.6567]},
              'fmnist_70k': {'cpu': [241.91, 270.5033], 'l4': [425.8267, 563.6933]},
              'gauss_1M_32': {'cpu': [435.1967, 435.4233], 'l4': [559.9667, 599.42], 'h100': [575.89, 615.4267]},
              'gauss_1M_50': {'cpu': [641.1833, 641.3667], 'l4': [667.5433, 706.9867]},
              'gauss_200k_50': {'cpu': [251.8133, 270.17], 'l4': [437.2833, 514.2033]},
              'gauss_68k_1152': {'cpu': [965.4933, 1258.1267],
                                 'l4': [965.3333, 1360.4467],
                                 'h100': [965.3933, 1405.99]},
              'heart_60k': {'cpu': [201.4733, 262.9567], 'h100': [403.1633, 491.6667]},
              'hydra_22k': {'cpu': [118.9967, 137.8133]},
              'immune_33k': {'cpu': [145.66, 172.8067], 'l4': [333.12, 373.57]},
              'lowrank_8000x2000_r50_f64': {'cpu': [347.6033, 352.6367]},
              'mnist_70k': {'cpu': [239.0567, 266.5933], 'l4': [418.94, 550.69], 'h100': [440.9133, 562.12]},
              'nmf20_3005x2000_f32': {'cpu': [307.96, 280.8]},
              'packer_89k': {'cpu': [235.4167, 270.9867], 'l4': [435.6033, 535.19], 'h100': [437.8133, 547.2633]},
              'pbmc68k_50': {'cpu': [228.17, 258.3733], 'l4': [411.6033, 516.31], 'h100': [429.3433, 527.0733]},
              'varied_scale_3000x2000_r50_f32': {'cpu': [281.4, 282.75]},
              'wide_20k_2000_554const_11dep': {'cpu': [545.0633, 545.2867]},
              'gastrulation_full': {'cpu': [214.6833, 258.6867]},
              'hierarchical_tree_30k': {'cpu': [103.6367, 130.2233], 'l4': [290.2833, 325.7]},
              'multiscale_imbalanced_40k': {'cpu': [126.17, 164.04], 'l4': [301.2133, 361.56]},
              'null_smooth_traj_10k': {'cpu': [89.28, 95.54], 'l4': [278.27, 289.8867]},
              'zeisel': {'cpu': [75.1967, 77.2167]},
              'grouped_1M_50': {'l4': [839.4033, 1064.83], 'h100': [839.5, 1511.2467]},
              'atlas_10M_32': {'h100': [3807.3333, 3807.3467]},
              'nested_10M': {'h100': [2399.4167, 3273.9867]},
              'atlas_100M_50': {'l4': [8745.57, 16774.18]},
              'connected_100M_50': {'l4': [25580.97, 7317.0967]},
              'atlas_20M_50_far': {'l4': [1846.43, 3552.31]},
              'atlas_20M_50_near': {'l4': [1886.48, 3583.23]}},
 'gpu_gib': {'atlas_100M_50': {'l4': [2.2314, 11.3447]}, 'connected_100M_50': {'l4': [0.3408, 20.835]}},
 'single': {'null.depth.pure_cd14_mono_30_log1p_u_fp': [1.0, 0.0, 0.0],
            'null.depth.pure_cd14_mono_30_log1p_s_fp': [0.0, 0.0, 0.0],
            'null.depth.pure_cd14_mono_30_raw_pca50_fp': [12.0, 0.0, 0.0],
            'null.depth.pure_cd14_mono_30_binary_pca50_fp': [29.0, 11.0, 11.0],
            'null.depth.other_4_pure_facs_240_fp': [0.0, 0.0, 0.0],
            'null.depth.pearson_10k_60_fp': [0.0, 0.0, 0.0],
            'null.structureless.discrete_multi_onehot_144_fp': [74.0, 41.0, 13.0],
            'null.structureless.discrete_multi_onehot_expanded_144_fp': [39.0, 21.0, 6.0],
            'null.structureless.discrete_onehot_expanded_72_fp': [0.0, 0.0, 0.0],
            'null.structureless.discrete_kofn_full_432_fp': [35.0, 5.0, 5.0],
            'null.structureless.shuf_pbmc68k_5k_fp': [0.0, 0.0, 0.0],
            'null.structureless.shuf_pbmc68k_10k_fp': [0.0, 0.0, 0.0],
            'null.structureless.shuf_pbmc68k_35k_fp': [0.0, 0.0, 0.0],
            'null.structureless.shuf_zeisel_5k_fp': [0.0, 0.0, 0.0],
            'null.structureless.shuf_zeisel_10k_fp': [None, 1.0, 1.0],
            'null.structureless.shuf_zeisel_35k_fp': [5.0, 5.0, 5.0],
            'expanded.unseen_oof_27_fp': [3.0, 2.0, 2.0],
            'zheng_facs_rare_0p5pct.rare_f1': [None, 0.9652, 0.9652],
            'zheng_facs_rare_0p2pct.rare_f1': [None, 0.273, 0.273],
            'ood_5pair_auroc': [None, 0.785, 0.785],
            'packed_predict.mix_500k_20k.ood_auroc': [None, 0.965, 0.965]}}
# END RELEASE TABLE


# ------------------------------------------------------------------ what the plates show
METHODS = [("FISSURE", None), ("Leiden\n(default)", "leiden_res_1.0"), ("Leiden\n(res. 0.2)", "leiden_res_0.2"),
           ("Louvain", "louvain"), ("Pheno-\nGraph", "phenograph"), ("HDBSCAN", "hdbscan_15")]
RESOLUTIONS = ["0.2", "0.5", "1.0", "2.0", "5.0"]

STRUCTURELESS = [("null_iso_gauss_10k", "Round Gaussian"), ("null_aniso_gauss_10k", "Stretched Gaussian"),
                 ("null_student_t_10k", "Heavy-tailed cloud"), ("null_swiss_roll_3d_15k", "Swiss roll"),
                 ("null_smooth_traj_10k", "Smooth trajectory"), ("null_uniform_sheet_10k", "Curved sheet"),
                 ("null_1M_32d", "Gaussian, 1M points")]

# (row label, runs, metric names). Where one name covers a whole row the number of runs is part of it, so a wrong
# count fails to look up. The shuffled tables have five runs at each of three sizes.
SHUFFLED = tuple("null.structureless.shuf_%s_" + size + "_fp" for size in ("5k", "10k", "35k"))
FALSE_SPLITS = [
    ("Cell counts that differ only in depth", None, ()),
    ("Monocytes, log counts", 30, ("null.depth.pure_cd14_mono_{n}_log1p_u_fp",)),
    ("Monocytes, log counts, scaled", 30, ("null.depth.pure_cd14_mono_{n}_log1p_s_fp",)),
    ("Monocytes, raw counts", 30, ("null.depth.pure_cd14_mono_{n}_raw_pca50_fp",)),
    ("Monocytes, on/off counts", 30, ("null.depth.pure_cd14_mono_{n}_binary_pca50_fp",)),
    ("Four other blood cell types", 240, ("null.depth.other_4_pure_facs_{n}_fp",)),
    ("Pearson residuals, 10k cells", 60, ("null.depth.pearson_10k_{n}_fp",)),
    ("Random tables of 0s and 1s", None, ()),
    ("Several categorical columns", 144, ("null.structureless.discrete_multi_onehot_{n}_fp",)),
    ("Several columns, second set", 144, ("null.structureless.discrete_multi_onehot_expanded_{n}_fp",)),
    ("One categorical column", 72, ("null.structureless.discrete_onehot_expanded_{n}_fp",)),
    ("Fixed number of 1s per row", 432, ("null.structureless.discrete_kofn_full_{n}_fp",)),
    ("Real counts, each gene shuffled", None, ()),
    ("Blood cells", 15, tuple(m % "pbmc68k" for m in SHUFFLED)),
    ("Mouse cortex", 15, tuple(m % "zeisel" for m in SHUFFLED)),
    ("Skewed clouds, 70k\u2013400k points", None, ()),
    ("Nine skewed shapes", 27, ("expanded.unseen_oof_{n}_fp",)),
]

LABELLED = [("mnist_70k", "Handwritten digits", False), ("fmnist_70k", "Clothing images", False),
            ("heart_60k", "Human heart", False), ("immune_33k", "Human immune", False), ("hydra_22k", "Hydra", False),
            ("human_lung", "Human lung", True), ("human_pancreas", "Human pancreas", True),
            ("paul15", "Blood progenitors", True), ("pbmc3k", "Blood cells", True)]

TIMED = [
    ("Simulated, read from disk", [
        ("connected_100M_50", "One cloud, 100M \u00d7 50"), ("atlas_100M_50", "40 groups, 100M \u00d7 50"),
        ("atlas_20M_50_far", "40 groups far apart, 20M \u00d7 50"), ("atlas_20M_50_near", "40 groups nearby, 20M \u00d7 50")]),
    ("Simulated, 200k to 10M points", [
        ("nested_10M", "24 nested groups, 10M \u00d7 32"), ("atlas_10M_32", "20 groups, 10M \u00d7 32"),
        ("atlas_1M_32", "20 groups, 1M \u00d7 32"), ("grouped_1M_50", "20 groups, 1M \u00d7 50"),
        ("gauss_1M_32", "Gaussian, 1M \u00d7 32"), ("gauss_1M_50", "Gaussian, 1M \u00d7 50"),
        ("gauss_200k_50", "Gaussian, 200k \u00d7 50")]),
    ("Real data", [
        ("mnist_70k", "Handwritten digits"), ("fmnist_70k", "Clothing images"), ("heart_60k", "Human heart"),
        ("immune_33k", "Human immune"), ("hydra_22k", "Hydra"), ("human_lung", "Human lung"),
        ("human_pancreas", "Human pancreas"), ("paul15", "Blood progenitors"), ("pbmc3k", "Blood cells"),
        ("pbmc68k_50", "Blood cells, 68k"), ("packer_89k", "Worm embryo, 89k"), ("davie_57k", "Fly brain, 57k"),
        ("gastrulation_full", "Mouse gastrulation"), ("zeisel", "Mouse cortex")]),
    ("Simulated, 10k to 50k points", [
        ("null_iso_gauss_10k", "Round Gaussian"), ("null_aniso_gauss_10k", "Stretched Gaussian"),
        ("null_student_t_10k", "Heavy-tailed cloud"), ("null_swiss_roll_3d_15k", "Swiss roll"),
        ("null_smooth_traj_10k", "Smooth trajectory"), ("null_uniform_sheet_10k", "Curved sheet"),
        ("rare_extreme_50k", "Five rare groups"), ("multiscale_imbalanced_40k", "Three levels, unequal"),
        ("hierarchical_tree_30k", "Three levels, nested")]),
    ("Wide tables, over 1,000 columns", [
        ("gauss_68k_1152", "Gaussian, 68k \u00d7 1,152"), ("wide_20k_2000_554const_11dep", "Rank-deficient, 20k \u00d7 2,000"),
        ("denoised_dup_gene_8776x2000_f32", "Repeated genes, 8.8k \u00d7 2,000"),
        ("lowrank_8000x2000_r50_f64", "Rank 50, 8k \u00d7 2,000"), ("nmf20_3005x2000_f32", "Rank 20, 3k \u00d7 2,000"),
        ("varied_scale_3000x2000_r50_f32", "Rank 50, 3k \u00d7 2,000")]),
]
# The same input under a second name in the release table.
ALIASES = {"null_1M_32": "gauss_1M_32", "null_1M_32d": "gauss_1M_32", "smooth_traj": "null_smooth_traj_10k",
           "hier_30k": "hierarchical_tree_30k", "multiscale_40k": "multiscale_imbalanced_40k",
           "atlas_1M_20cls_rare": "atlas_1M_32", "atlas_10M_20cls_rare": "atlas_10M_32", "nested_10M_24cls": "nested_10M"}
# Tables of 20M and 100M points, read from a file on disk by one L4 GPU.
MAPPED = {"megascale.connected_100M_50_mmap": "connected_100M_50", "readme.atlas_100M_50_l4_stream": "atlas_100M_50",
          "megascale.atlas_20M_50_mmap_sep18": "atlas_20M_50_far", "megascale.atlas_20M_50_mmap_sep3p5": "atlas_20M_50_near"}
HUNDRED = [("connected_100M_50", "connected_100M_50_l4_3rep", "One connected\ncloud"),
           ("atlas_100M_50", "atlas_100M_50_l4_grouped40", "40 separate\ngroups")]      # table name, scorecard name, label

SPIKED = [("zheng_facs_rare_0p5pct", "Blood cells spiked at 0.5%"), ("zheng_facs_rare_0p2pct", "Blood cells spiked at 0.2%")]
DENSE = [("zheng2017_pbmc68k", "blood"), ("davie2018_drosophila_57k", "fly brain"), ("macosko2015_retina", "mouse retina")]
COUNTS = [m.format(n=n) for _, n, ms in FALSE_SPLITS for m in ms]
SINGLE = COUNTS + [k + ".rare_f1" for k, _ in SPIKED] + ["ood_5pair_auroc", "packed_predict.mix_500k_20k.ood_auroc"]


# ------------------------------------------------------------------ numbers
def claim(ok, text):
    """A title must be true of the numbers drawn under it."""
    if not ok:
        raise SystemExit(f"This statement no longer holds, reword it: {text}")
    return text


def summarise(table, earlier=None):
    """The part of the release table the plates use.

    wall_s: seconds of every run, previous release then this one. peak_mib: mean peak host memory, previous then this one.
    gpu_gib: peak GPU memory of the largest fits (recorded as MiB / 1024). single: the release before the previous one
    (None unless its own table was given and ran the same inputs), the previous one, this one.
    """
    out = {"version": table["head_version"], "previous": table["base_version"], "before": None,
           "wall_s": {}, "peak_mib": {}, "gpu_gib": {}, "single": {}}
    hw = {"cpu8c": "cpu", "l4_gpu": "l4", "h100_gpu": "h100"}
    for m in table["metrics"]:
        a = re.fullmatch(r"native\.paired\.(\w+?)\.(\w+)\.(wall_s|vmhwm_mb)", m["name"])
        b = re.fullmatch(r"readme\.(?:real|null|res|hier)\.(\w+)\.(gpu|cpu)_wall_s", m["name"])
        c = re.fullmatch(r"(\w+\.\w+)\.(?:l4_)?(wall_s|vmhwm_mb|vram_gb)", m["name"])
        if a and not a[2].endswith("_predict"):
            key, where, what = ALIASES.get(a[2], a[2]), hw[a[1]], a[3]
        elif b:
            key, what = ALIASES.get(b[1], b[1]), "wall_s"
            where = "cpu" if b[2] == "cpu" else "h100" if b[1] == "null_1M_32d" else "l4"
        elif c and c[1] in MAPPED:
            key, where, what = MAPPED[c[1]], "l4", c[2]
        else:
            continue
        if what == "wall_s":
            row = [[round(v, 4) for v in m.get(side + "_runs", [m[side]])] for side in ("base", "head")]
        else:
            row = [round(m["base"], 4), round(m["head"], 4)]
        name = {"wall_s": "wall_s", "vmhwm_mb": "peak_mib", "vram_gb": "gpu_gib"}[what]
        assert out[name].setdefault(key, {}).setdefault(where, row) == row, f"{key}: two different values on {where}"

    def one(metrics, key):
        hit = [m for m in metrics if m["name"] == key or m["name"].endswith("." + key)]
        assert len(hit) == 1, f"{key}: {len(hit)} matches in the release table"
        return hit[0]
    for key in SINGLE:
        m, first = one(table["metrics"], key), None
        if earlier and key in COUNTS:
            old = one(earlier["metrics"], key)
            if old["head"] == m["base"]:                # the release in both tables scores the same: same inputs
                first = old["base"]
        out["single"][key] = [first] + [round(m[side], 4) for side in ("base", "head")]
    if earlier:
        assert earlier["head_version"] == table["base_version"]
        out["before"] = earlier["base_version"]
    return json.loads(json.dumps(out))


def open_suite(score):
    """This release on the 17 open single-cell sets, kept in the scorecard under a key that names the release.

    Its rare_5sets are the five of them that have cell types under 1% of the cells.
    """
    return score["open17_v" + score["version"].replace(".", "")]


def agree(score, base, table):
    """Stop if a result is given in both files and differs."""
    value, mine = {m["name"]: m["head"] for m in table["metrics"]}, {}
    if "v" + score["version"] not in (table.get("tag"), table.get("version")):
        raise SystemExit("The metrics file and final_scorecard.json are from different versions")
    rare = open_suite(score)["rare_5sets"]
    mine.update({f"open17.{k}.rare_f1": v for k, v in rare.items()})
    mine["open17.mean_rare_f1"] = float(np.mean(list(rare.values())))
    for q in ("ari", "nmi", "rare_f1"):
        got = [results(score, base, key)[1]["fissure_gpu"].get(q) for key, _, _ in LABELLED]
        mine[f"readme9.mean_{q}"] = float(np.mean([v for v in got if v is not None]))
    for key, _, _ in LABELLED:
        r = results(score, base, key)[1]["fissure_gpu"]
        mine.update({f"readme.real.{key}.{q}": r[q] for q in ("ari", "nmi", "rare_f1") if q in r})
    for key, _ in STRUCTURELESS:
        mine[f"readme.null.{key}.k"] = structureless(score, key)
    mine["scale.null_1m_x_32_K"] = structureless(score, "null_1M_32d")
    mine["scale.atlas_1m_20cls_rare_ari"] = score["megascale"]["atlas_1M_20cls_rare"]["ari"]
    mine["readme.res.rare_extreme_50k.rare_f1"] = score["dev_fissure_gpu"]["rare_extreme_50k"]["rare_f1"]
    for key, r in score["hierarchy_consistency"].items():
        mine.update({f"readme.hier.{key}.{lv}_ari": r[lv + "_ari"] for lv in ("super", "mid", "leaf")})
    for key, r in score["online_predict_and_ood"].items():
        mine.update({f"readme.online.{key}.{q}": r[q] for q in ("train_ari", "test_ari", "ood_auroc")})
    mine.update({f"stability.99pct_10x.{key}.med_ari": r["median_ari"] for key, r in score["subsample_stability_99pct"].items()})
    mine.update({f"external.trachea.{q}": score["external_validation"]["trachea_gse103354"][q]
                 for q in ("tuft_f1", "neuroendocrine_f1", "ionocyte_f1")})
    for key in ("atlas_1M_20cls_rare", "atlas_10M_20cls_rare"):
        mine[f"readme.{key}.rare_f1"] = score["megascale"][key]["rare_f1"]
    wrong = [f"{k}: {v} and {value[k]}" for k, v in mine.items() if k in value and abs(v - value[k]) > 5e-5]
    for key, name, _ in HUNDRED:
        r, long = score["megascale"][name], next(k for k, v in MAPPED.items() if v == key)
        for q, at, unit in (("wall_s", ("wall_s", "l4_wall_s"), 1), ("host_rss_gib", ("vmhwm_mb", "l4_vmhwm_mb"), 1024),
                            ("vram_gib", ("l4_vram_gb",), 1)):
            for v in (value[f"{long}.{p}"] / unit for p in at if f"{long}.{p}" in value and q in r):
                if abs(v - r[q]) > (0.06 if q == "wall_s" else 0.006):
                    wrong.append(f"{name} {q}: {r[q]} and {v}")
    if wrong:
        raise SystemExit("final_scorecard.json and the metrics file disagree: " + "; ".join(wrong))


def load(path_arg, sync, metrics_arg=None):
    def read(name):
        with open(os.path.join(HERE, name)) as f:
            return json.load(f)
    score, base = read("final_scorecard.json"), read("baselines_dev.json")
    places = [os.path.dirname(path_arg)] if path_arg else [HERE, os.path.join(HERE, "..", "..")]

    def find(version):
        paths = [os.path.join(p, "v" + version.replace(".", "") + "_bench.json") for p in places]
        return next((p for p in paths if os.path.exists(p)), None)
    path = metrics_arg or find(score["version"])
    if path:
        with open(path) as f:
            agree(score, base, json.load(f))
    path = path_arg or find(RELEASE_TABLE["version"])
    table = RELEASE_TABLE
    if path:
        with open(path) as f:
            full = json.load(f)
        before, earlier = find(full["base_version"]), None
        if before:
            with open(before) as f:
                earlier = json.load(f)
        table = summarise(full, earlier)
        if not before and table["version"] == RELEASE_TABLE.get("version"):      # keep the counts already in this script
            table["before"] = RELEASE_TABLE["before"]
            for key in COUNTS:
                table["single"][key][0] = RELEASE_TABLE["single"][key][0]
        if table != RELEASE_TABLE:
            if not sync:
                raise SystemExit("RELEASE_TABLE in this script is out of date; run again with --sync")
            text = open(__file__, encoding="utf-8").read()
            block = "RELEASE_TABLE = " + pprint.pformat(table, width=118, compact=True, sort_dicts=False)
            start, end = "# BEGIN RELEASE TABLE (written by --sync)\n", "\n# END RELEASE TABLE"
            i, j = text.index(start) + len(start), text.index(end)
            with open(__file__, "w", encoding="utf-8") as f:
                f.write(text[:i] + block + text[j:])
    return score, base, table


def results(score, base, key):
    """(number of points, {method: result}) for one input, FISSURE under 'fissure_gpu' and 'fissure_cpu'."""
    if key in score["blind_holdout"]:
        return score["blind_holdout"][key]["N"], score["blind_holdout"][key]["methods"]
    m = dict(base[key]["methods"])
    m["fissure_gpu"], m["fissure_cpu"] = score["dev_fissure_gpu"][key], score["dev_fissure_cpu"][key]
    return base[key]["N"], m


def structureless(score, key):
    """Clusters FISSURE reports on one input without structure."""
    return score["megascale_gpu"][key]["k"] if key == "null_1M_32d" else score["dev_fissure_gpu"][key]["k_pred"]


def fix(x, places):
    """Round half up on the value as written, so 0.4265 reads 0.427 here as in the README."""
    return f"{Decimal(repr(round(float(x), 9))).quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP):,}"


def short(n):
    """2,638 -> 2.6k, 70,000 -> 70k, 10,000,000 -> 10M"""
    return f"{n / 1e6:.0f}M" if n >= 1e6 else f"{n / 1e3:.0f}k" if n >= 9950 else f"{n / 1e3:.1f}k"


# ------------------------------------------------------------------ drawing helpers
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

    def save(self, path):
        self.fig.savefig(path, dpi=300)
        plt.close(self.fig)


def bare(ax):
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)


def rows_axis(ax, n, labels, size=6.8):
    ax.set_ylim(n - 0.5, -0.5)
    ax.set_yticks(range(n), labels, fontsize=size)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=3)


def wilson(k, n, z=1.959964):
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, mid - half), min(1.0, mid + half)


# ------------------------------------------------------------------ plate 1
def plate1(S, B, T, path):
    P = Plate(7.6, 9.14)
    versions = [T["before"], T["previous"], T["version"]]

    # A: structureless inputs
    P.title(0.08, 0.2, "A", claim(all(
        structureless(S, k) == 1 for k, _ in STRUCTURELESS),
        "One cluster where there is no structure"), "Number of clusters reported; the right answer is 1")
    nr, nc = len(STRUCTURELESS), len(METHODS)
    ax = P.ax(1.17, 0.72, 2.6, 2.15)
    bare(ax); ax.set_xlim(0, nc); ax.set_ylim(nr, 0)
    ax.set_yticks(np.arange(nr) + 0.5, [r[1] for r in STRUCTURELESS])
    ax.set_xticks(np.arange(nc) + 0.5, [m[0] for m in METHODS], linespacing=1.15, fontsize=6.5)
    ax.xaxis.tick_top(); ax.tick_params(axis="x", pad=2)
    ax.get_xticklabels()[0].set(color=NAVY, fontweight="bold")
    for i, (key, _) in enumerate(STRUCTURELESS):
        for j, (_, m) in enumerate(METHODS):
            r = {"k_pred": structureless(S, key)} if m is None else B.get(key, {}).get("methods", {}).get(m)
            if r is None:
                face, txt, ink = "#FAFAFA", "\u2013", SOFT
            elif r.get("noise_frac", 0) >= 0.5:
                face, txt, ink = "#E3E5E9", f"{100 * r['noise_frac']:.0f}%", "#444444"
            elif r["k_pred"] == 1:
                face, txt, ink = NAVY, "1", "white"
            else:
                t = min(1.0, np.log10(r["k_pred"]) / np.log10(60))
                face = tuple(np.array([1.0, 0.95, 0.86]) * (1 - t) + np.array([0.90, 0.63, 0.13]) * t)
                txt, ink = str(r["k_pred"]), "#3A2500"
            ax.add_patch(Rectangle((j + 0.03, i + 0.05), 0.94, 0.90, fc=face, ec="none"))
            ax.text(j + 0.5, i + 0.52, txt, ha="center", va="center", fontsize=6.8 if "%" in txt else 7.4, color=ink)
    P.text(1.17, 3.02, "Navy: correct.  Grey %: points left unassigned.  \u2013: not run", color=SOFT)

    # B: false splits in the last three releases that were run on the full set
    def total(names, v):
        found = [T["single"][name][v] for name in names]
        return None if None in found else sum(found)
    vals = [(lab, n, [total([m.format(n=n) for m in ms], v) for v in range(3)] if n else None) for lab, n, ms in FALSE_SPLITS]
    first = next(v for lab, _, v in vals if lab == "Several categorical columns")
    P.title(4.02, 0.2, "B", claim(first[1] >= 3 * first[2] and all(v[2] <= v[1] for _, _, v in vals if v),
                                  f"v{T['version'][:-2]} cut false splits on categorical tables threefold"),
            "Runs that split data with nothing to find (lower is better)")
    bx, bw = 5.48, 0.8
    ax = P.ax(bx, 0.72, bw, 2.15)
    ax.set_xlim(-5, 105); ax.set_ylim(len(vals) - 0.4, -0.6)
    ax.spines["left"].set_visible(False); ax.set_yticks([])
    looks = [dict(ms=3.0, mfc="#B9BDC6", mec="#B9BDC6"), dict(ms=4.6, mfc="white", mec=GREY, mew=0.9), dict(ms=4.8, mfc=NAVY, mec="white", mew=0.5)]
    inks = ["#6B6F78", SOFT, NAVY]
    at = [13, 35, 57, 78]                                  # columns of numbers, in points right of the axis
    side = dict(xycoords=("axes fraction", "data"), textcoords="offset points", fontsize=6.8, annotation_clip=False)
    for c, (x, look) in enumerate(zip(at, looks)):
        ax.annotate("v" + versions[c][:-2] if versions[c] else "", (1, -1.55), xytext=(x, 0), ha="center", va="center_baseline",
                    color=inks[c], fontweight="bold" if c == 2 else "normal", **side)
        P.fig.add_artist(Line2D([(bx + bw + x / 72) / P.w], [1 - 0.475 / P.h], marker="o", ls="", **look))
    ax.annotate("runs", (1, -1.55), xytext=(at[3], 0), ha="center", va="center_baseline", color=SOFT, **side)
    for i, (lab, n, v) in enumerate(vals):
        if n is None:
            ax.annotate(lab, (0, i), xytext=(-101, 0), fontweight="bold", va="center_baseline", color="#444444", **side)
            continue
        ax.annotate(lab, (0, i), xytext=(-4, 0), ha="right", va="center_baseline", **side)
        lo, hi = (100 * x for x in wilson(v[2], n))
        ax.plot([0, 100], [i, i], color="#ECEDF0", lw=0.6, zorder=0)
        ax.plot([lo, hi], [i, i], color=NAVY, lw=2.6, alpha=0.28, solid_capstyle="butt", zorder=1)
        shown = [100 * x / n for x in v if x is not None]
        ax.plot([min(shown), max(shown)], [i, i], color=GREY, lw=0.8, zorder=2)
        for c, look in enumerate(looks):
            if v[c] is not None and (c == 2 or v[c] != v[2]):
                ax.plot(100 * v[c] / n, i, "o", zorder=3 + c, clip_on=False, **look)
            ax.annotate("\u2013" if v[c] is None else f"{v[c]:.0f}", (1, i), xytext=(at[c], 0), ha="center", va="center_baseline",
                        color=inks[c], fontweight="bold" if c == 2 else "normal", **side)
        ax.annotate(f"{n}", (1, i), xytext=(at[3], 0), ha="center", va="center_baseline", color=SOFT, **side)
    ax.set_xticks([0, 50, 100], ["0", "50", "100%"]); ax.tick_params(axis="x", pad=2)
    ax.set_xlabel("False splits (% of runs)", labelpad=2)
    P.text(4.08, 3.29, f"Pale bar: 95% interval for v{T['version']}.  \u2013: not run on these inputs", color=SOFT)
    if T["version"] != S["version"]:
        P.text(4.08, 3.415, f"Full set last run on v{T['version']}; all other panels show v{S['version']}", color=SOFT)

    # C: one big population beside five rare ones
    key = "rare_extreme_50k"
    n, R = results(S, B, key)
    F = R["fissure_gpu"]
    y0 = 3.68
    P.title(0.08, y0, "C", claim(F["giant_dom"] > 0.999 and F["rare_f1"] > 0.95 and R["leiden_res_1.0"]["giant_dom_frac"] < 0.5,
                                 "Rare groups found, big one intact"), f"{n:,} points: one big group, five of 0.05\u20130.2%")
    ax = P.ax(0.55, y0 + 0.3, 1.82, 1.6)
    path_ = [R[f"leiden_res_{r}"] for r in RESOLUTIONS]
    ax.plot([100 * r["giant_dom_frac"] for r in path_], [r["rare_f1"] for r in path_], "-", color=GOLD, lw=1.2, zorder=2)
    for r, res in zip(path_, RESOLUTIONS):
        x, y = 100 * r["giant_dom_frac"], r["rare_f1"]
        ax.plot(x, y, "o", ms=4.6, mfc=GOLD, mec="white", mew=0.5, zorder=6, clip_on=False)   # above FISSURE, so a tie shows
        ax.annotate(res.replace(".0", ""), (x, y), xytext=(0, -12 if res == "0.2" else -10), textcoords="offset points",
                    fontsize=6.8, color=GOLD_INK, ha="center")
    for m, mk, lab, off in (("louvain", "o", "Louvain", (-1, 6, "center")), ("hdbscan_15", "D", "HDBSCAN", (0, 7, "center"))):
        x, y = 100 * R[m]["giant_dom_frac"], R[m]["rare_f1"]
        ax.plot(x, y, mk, ms=4.2, mfc="white" if mk == "D" else GREY, mec=GREY, mew=0.9, zorder=3)
        ax.annotate(lab, (x, y), xytext=off[:2], textcoords="offset points", fontsize=6.8, color=SOFT, ha=off[2])
    ax.plot(100 * F["giant_dom"], F["rare_f1"], "o", ms=9.5, mfc=NAVY, mec="white", mew=0.7, zorder=5, clip_on=False)
    ax.annotate("FISSURE", (100 * F["giant_dom"], F["rare_f1"]), xytext=(5, 8), textcoords="offset points", fontsize=7.2, color=NAVY,
                fontweight="bold", ha="right", annotation_clip=False)
    ax.text(30, 0.66, "Leiden, by resolution", fontsize=6.8, color=GOLD_INK)
    ax.set_xlim(-3, 104); ax.set_ylim(0, 1.09)
    ax.set_xticks([0, 50, 100], ["0", "50", "100%"]); ax.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
    ax.set_xlabel("Big group kept in one cluster"); ax.set_ylabel("Rare-group F1 (1 = perfect)", labelpad=2)

    # D: rare groups in simulated and real data
    X, M, rare = S["external_validation"]["trachea_gse103354"], S["megascale"], open_suite(S)["rare_5sets"]
    rows = [("Simulated", None),
            ("0.05% of 1M points", M["atlas_1M_20cls_rare"]["rare_f1"]),
            ("0.05% of 10M points", M["atlas_10M_20cls_rare"]["rare_f1"]),
            ("Five groups in panel C", F["rare_f1"]),
            ("Real cells", None),
            *((lab, rare[k]) for k, lab in SPIKED),
            ("Airway tuft cells", X["tuft_f1"]), ("Airway neuroendocrine", X["neuroendocrine_f1"]),
            ("Airway ionocytes", X["ionocyte_f1"])]
    was = {lab: T["single"][k + ".rare_f1"][2] for k, lab in SPIKED} if T["version"] != S["version"] else {}
    was = {lab: v for lab, v in was.items() if fix(v, 2) != fix(dict(rows)[lab], 2)}       # only where it moved
    f1 = [v for _, v in rows if v is not None]
    P.title(2.72, y0, "D", claim(all((v > 0.75) != (v < 0.5) for v in f1),
                                 f"Rare groups recovered in {sum(v > 0.75 for v in f1)} of {len(f1)} tests"),
            "Recovered: F1 score above 0.75" + (f".  Open circle: v{T['version'][:-2]}" if was else ""))
    ax = P.ax(4.06, y0 + 0.3, 0.86, 1.36)
    rows_axis(ax, len(rows), [r[0] if r[1] is not None else "" for r in rows])
    for i, (lab, v) in enumerate(rows):
        if v is None:
            ax.annotate(lab, (0, i), xycoords=("axes fraction", "data"), xytext=(-86, -1), textcoords="offset points",
                        fontsize=6.8, fontweight="bold", va="center", color="#444444", annotation_clip=False)
            continue
        c = CRIMSON if v < 0.5 else NAVY
        ax.plot([0, v], [i, i], color=c, lw=1.6, alpha=0.35, solid_capstyle="butt")
        if lab in was:
            ax.plot(was[lab], i, "o", ms=4.6, mfc="white", mec=GREY, mew=0.9, zorder=3)
        ax.plot(v, i, "o", ms=4.8, mfc=c, mec="white", mew=0.5, clip_on=False, zorder=4)
        ax.annotate(fix(v, 2), (1, i), xycoords=("axes fraction", "data"), xytext=(6, 0), textcoords="offset points",
                    fontsize=6.8, va="center_baseline", color=c, annotation_clip=False)
    ax.set_xlim(0, 1.03); ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"]); ax.set_xlabel("F1 score (1 = perfect)", labelpad=2)
    P.text(2.866, y0 + 2.1, claim(all(rare[k] < 0.5 for k, _ in DENSE), "Rare types inside dense atlases stay hard:"), color=SOFT)
    P.text(2.866, y0 + 2.225, ", ".join(f"{lab} {fix(rare[k], 2)}" for k, lab in DENSE), color=SOFT)

    # E: three nested levels from one fit
    H = S["hierarchy_consistency"]
    sets = [("hierarchical_tree_30k", "Nested tree"), ("multiscale_imbalanced_40k", "Unequal group sizes")]
    levels = [("super", "Coarse", "#2E3B8E"), ("mid", "Middle", "#6573BE"), ("leaf", "Fine", "#A3ADDC")]
    P.title(5.34, y0, "E", claim(all(H[k][lv + "_ari"] == 1.0 for k, _ in sets for lv, _, _ in levels),
                                 "One fit, three exact levels"), "Each block is one group recovered")
    ax = P.ax(5.84, y0 + 0.3, 1.12, 1.33)
    bare(ax); ax.set_xticks([]); ax.set_xlim(0, 1); ax.set_ylim(8.05, -0.6)
    ticks, names, y = [], [], 0
    for k, lab in sets:
        ax.annotate(f"{lab}, {short(B[k]['N'])} points", (0, y), xytext=(-31, 0), textcoords="offset points", fontsize=6.8,
                    fontweight="bold", color="#444444", va="center", annotation_clip=False)
        for lv, nm, col in levels:
            y += 1
            g = H[k][lv + "_K"]
            gap = 0.0045
            for q in range(g):
                ax.add_patch(Rectangle((q / g + gap / 2, y - 0.36), 1 / g - gap, 0.72, fc=col, ec="none"))
            ticks.append(y); names.append(nm)
            ax.annotate(f"{g} groups", (1, y), xytext=(4, 0), textcoords="offset points", fontsize=6.8, va="center_baseline", color=NAVY,
                        annotation_clip=False)
        y += 1.25
    ax.set_yticks(ticks, names)
    flat = [B[k]["methods"][m]["ari"] for k, _ in sets for m in ("leiden_res_1.0", "louvain", "phenograph", "hdbscan_15")]
    note = claim(all(v == 1.0 for v in flat), "Adjusted Rand index is 1.000 at every level.\n"
                 "Other methods also match the fine level,\nbut return only one level per run.")
    for q, line in enumerate(note.split("\n")):
        P.text(5.42, y0 + 1.84 + 0.125 * q, line, color=SOFT)

    # F: nine labelled datasets
    y1 = 6.12
    data = [results(S, B, k) for k, _, _ in LABELLED]
    wins = sum(m["fissure_gpu"]["ari"] > m["leiden_res_1.0"]["ari"] for _, m in data)
    P.title(0.08, y1, "F", f"Clustering accuracy beats default Leiden on {wins} of {len(data)} labelled datasets")
    nrow = len(LABELLED) + 1
    blind = [i for i, r in enumerate(LABELLED) if r[2]]
    UP = 0.28                                         # FISSURE above the row's centre, other methods below it
    marks = {"louvain": ("o", GREY, 3.6), "phenograph": ("s", GREY, 3.4), "hdbscan_15": ("D", "white", 3.4)}
    for c, (met, lab) in enumerate((("ari", "Adjusted Rand index\n(clustering accuracy, 1 = perfect)"),
                                    ("nmi", "Normalized mutual information\n(shared with the labels, 1 = perfect)"),
                                    ("rare_f1", "F1 score of rare types\n(under 1% of cells, 1 = perfect)"))):
        ax = P.ax(1.47 + c * 2.03, y1 + 0.13, 1.88, 2.06)
        ax.axhspan(blind[0] - 0.5, blind[-1] + 0.45, color=BAND, lw=0, zorder=0)
        for i, (_, m) in enumerate(data):
            if met not in m["fissure_gpu"]:
                ax.text(0.5, i, "no rare classes", fontsize=6.8, color=SOFT, ha="center", va="center")
                continue
            sweep = [m[f"leiden_res_{r}"][met] for r in RESOLUTIONS]
            ax.plot([min(sweep), max(sweep)], [i] * 2, color=GOLD, lw=3, alpha=0.32, solid_capstyle="round", zorder=1)
            for name, (mk, face, ms) in marks.items():
                if name in m:
                    ax.plot(m[name][met], i + UP, mk, ms=ms, mfc=face, mec=GREY, mew=0.8, zorder=2, clip_on=False)
            ax.plot(m["leiden_res_1.0"][met], i, "o", ms=4.8, mfc=GOLD, mec="white", mew=0.5, zorder=3)
            ax.plot(m["fissure_gpu"][met], i - UP, "o", ms=5.6, mfc=NAVY, mec="white", mew=0.6, zorder=4)
        have = [m for _, m in data if met in m["fissure_gpu"]]
        i = nrow - 1
        ax.axhline(i - 0.55, color="#2A2A2A", lw=0.6)
        means = {name: np.mean([m[name][met] for m in have]) for name in ("fissure_gpu", "leiden_res_1.0", "louvain", "hdbscan_15")}
        for name in ("louvain", "hdbscan_15"):
            mk, face, ms = marks[name]
            ax.plot(means[name], i + UP, mk, ms=ms, mfc=face, mec=GREY, mew=0.8, zorder=2)
        ax.plot(means["leiden_res_1.0"], i, "o", ms=4.8, mfc=GOLD, mec="white", mew=0.5, zorder=3)
        ax.plot(means["fissure_gpu"], i - UP, "o", ms=5.6, mfc=NAVY, mec="white", mew=0.6, zorder=4)
        ax.annotate(fix(means["fissure_gpu"], 3), (means["fissure_gpu"], i - UP), xytext=(5, 0), textcoords="offset points",
                    fontsize=6.8, color=NAVY, fontweight="bold", va="center_baseline")
        ax.annotate(fix(means["leiden_res_1.0"], 3), (means["leiden_res_1.0"], i), xytext=(-5, -1), textcoords="offset points",
                    fontsize=6.8, color=GOLD_INK, va="center_baseline", ha="right")
        names = [f"{r[1]}, {short(d[0])}" for r, d in zip(LABELLED, data)] + ["Mean"]
        rows_axis(ax, nrow, names if c == 0 else [""] * nrow)
        if c == 0:
            ax.get_yticklabels()[-1].set_fontweight("bold")
        ax.set_xlim(-0.03, 1.03); ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"]); ax.set_xlabel(lab, labelpad=2, linespacing=1.2)
        claim(means["fissure_gpu"] > means["leiden_res_1.0"], f"{met}: the FISSURE mean label sits right of the Leiden one")
    noise = sorted(m["hdbscan_15"]["noise_frac"] for _, m in data)
    P.fig.legend(handles=[
        Line2D([], [], marker="o", ls="", ms=6, mfc=NAVY, mec="white", label=f"FISSURE v{S['version'][:-2]} (no settings)"),
        Line2D([], [], marker="o", ls="", ms=5, mfc=GOLD, mec="white", label="Leiden, default resolution 1"),
        Line2D([], [], color=GOLD, lw=3, alpha=0.32, label="Leiden, resolution 0.2 to 5"),
        Line2D([], [], marker="o", ls="", ms=3.6, mfc=GREY, mec=GREY, label="Louvain"),
        Line2D([], [], marker="s", ls="", ms=3.4, mfc=GREY, mec=GREY, label="PhenoGraph (6 of 9 run)"),
        Line2D([], [], marker="D", ls="", ms=3.4, mfc="white", mec=GREY, mew=0.8,
               label=f"HDBSCAN ({100 * noise[0]:.0f}\u2013{100 * noise[-1]:.0f}% of points unassigned)"),
        Rectangle((0, 0), 1, 1, fc="#E6E8ED", ec="none", label="held out in v0.1.0")],
        loc="lower left", bbox_to_anchor=(0.03, 0.004), ncol=4, fontsize=6.8, handletextpad=0.5, columnspacing=1.6,
        labelspacing=0.45, handlelength=1.5, borderaxespad=0)
    claim(sum("phenograph" in m for _, m in data) == 6, "PhenoGraph was run on 6 of the 9 datasets")
    P.save(path)
    return P.fig


# ------------------------------------------------------------------ plate 2
def plate2(S, B, T, path):
    P = Plate(7.6, 9.84)
    old, new = "v" + T["previous"], "v" + T["version"]
    PEAK, ONE = T["peak_mib"], T["single"]
    W = {k: {h: (np.mean(a), np.mean(b)) for h, (a, b) in r.items()} for k, r in T["wall_s"].items()}

    # A: every paired timing
    listed = [k for _, g in TIMED for k, _ in g]
    claim(sorted(listed) == sorted(W), "panel A shows every input that was timed in both releases")
    gain = {(k, h): a / b for k, r in W.items() for h, (a, b) in r.items()}
    top = max(gain, key=gain.get)
    P.title(0.08, 0.2, "A", claim(top[1] != "cpu", f"GPU fits run up to {fix(gain[top], 2)}\u00d7 as fast as {old}"),
            "Ratio of mean times, 3 alternating pairs of runs; line: their range")
    slots = []
    for head, group in TIMED:
        slots.append((head, None))
        slots += [(lab, k) for k, lab in sorted(group, key=lambda g: (list(W[g[0]]) == ["cpu"], -max(
            v for (k, h), v in gain.items() if k == g[0] and (h != "cpu" or list(W[k]) == ["cpu"]))))]
    sized = {k: short(results(S, B, k)[0]) for k, _, _ in LABELLED}
    ax = P.ax(1.7, 0.72, 1.36, 5.86)
    lim = (0.42, 3.4)
    ax.set_xscale("log"); ax.set_xlim(*lim); ax.set_ylim(len(slots) + 0.9, -0.6)
    ax.axvline(1, color="#2A2A2A", lw=0.7, zorder=1)
    side = dict(xycoords=("axes fraction", "data"), textcoords="offset points", fontsize=6.8, annotation_clip=False)
    at = {"h100": 15, "l4": 40, "cpu": 65}                 # columns of numbers, in points right of the axis
    for i, (lab, k) in enumerate(slots):
        if k is None:
            ax.annotate(lab, (0, i), xytext=(-114, 0), fontweight="bold", va="center_baseline", color="#444444", **side)
            continue
        ax.annotate(lab + (f", {sized[k]}" if k in sized else ""), (0, i), xytext=(-5, 0), ha="right", va="center_baseline", **side)
        ax.plot(lim, [i, i], color="#ECEDF0", lw=0.6, zorder=0)
        for h, dy in (("h100", -0.24), ("l4", 0.0), ("cpu", 0.24)):
            if h in W[k]:
                _, col, mk = HARDWARE[h]
                pairs = [a / b for a, b in zip(*T["wall_s"][k][h])]
                single = len(pairs) == 1
                ax.plot([min(pairs), max(pairs)], [i + dy] * 2, color=col, lw=0.9, alpha=0.55, zorder=2)
                ax.plot(gain[k, h], i + dy, mk, ms={"o": 4.4, "D": 3.3, "s": 3.4}[mk], mfc="white" if single else col,
                        mec=col if single else "white", mew=0.9 if single else 0.4, zorder=3)
                slow = gain[k, h] < 0.9
                ax.annotate(fix(gain[k, h], 2) + "\u00d7", (1, i), xytext=(at[h], 0), ha="center", va="center_baseline",
                            color=CRIMSON if slow else col, fontweight="bold" if slow or gain[k, h] >= 2 else "normal", **side)
    last = len(slots) + 0.3
    for h, (nm, col, mk) in HARDWARE.items():
        x = 3.06 + at[h] / 72
        P.text(x, 0.6, nm.replace(" ", "\n"), color=col, ha="center", va="center", linespacing=1.1)
        P.fig.add_artist(Line2D([x / P.w], [1 - 0.44 / P.h], marker=mk, ls="", ms={"o": 4.6, "D": 3.6, "s": 3.8}[mk], mfc=col, mec="white", mew=0.4))
        mid = np.median([v for (_, q), v in gain.items() if q == h])
        ax.plot(mid, last, mk, ms={"o": 5.0, "D": 3.9, "s": 4.0}[mk], mfc=col, mec="white", mew=0.4, zorder=3)
        ax.annotate(fix(mid, 2) + "\u00d7", (1, last), xytext=(at[h], 0), ha="center", va="center_baseline", color=col, fontweight="bold", **side)
    ax.annotate("Median", (0, last), xytext=(-5, 0), ha="right", va="center_baseline", fontweight="bold", color="#444444", **side)
    P.fig.add_artist(Line2D([0.12 / P.w, 4.14 / P.w], [1 - (0.72 + 5.86 * (last - 0.1) / (len(slots) + 1.5)) / P.h] * 2, color="#2A2A2A", lw=0.5))
    ax.spines["left"].set_visible(False); ax.set_yticks([])
    ax.xaxis.set_major_locator(mpl.ticker.FixedLocator([0.5, 1, 2, 3])); ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax.set_xticklabels(["0.5\u00d7", "1\u00d7", "2\u00d7", "3\u00d7"])
    ax.set_xlabel(f"Speedup vs {old}\n(log scale, higher is faster)", linespacing=1.2)
    for x, s, ha in ((0.95, "slower", "right"), (1.05, "faster", "left")):
        ax.annotate(s, (x, 1), xycoords=("data", "axes fraction"), xytext=(0, 1), textcoords="offset points", fontsize=6.8, color=SOFT,
                    ha=ha, va="bottom", annotation_clip=False)
    odd = T["wall_s"]["null_iso_gauss_10k"]["l4"][1]
    slow = sorted(v for v in gain.values() if v < 0.9)
    P.text(0.12, 7.19, f"Open marker: one pair of runs.  Red: more than 10% slower ({len(slow)} of {len(gain)}).", color=SOFT)
    P.text(0.12, 7.32, claim(odd[0] > 4 * max(odd[1:]) and gain["null_iso_gauss_10k", "l4"] == slow[0],
                             f"Round Gaussian on L4: first run {fix(odd[0], 1)} s, the other two {fix(max(odd[1:]), 1)} s."), color=SOFT)

    # shared by B and C
    size = {k: results(S, B, k)[0] for k, _, _ in LABELLED}
    G = S["megascale"]
    big = {"gauss_1M_32": S["megascale_gpu"]["null_1M_32d"]["n"], "gauss_1M_50": S["megascale_gpu"]["null_1M_32d"]["n"],
           "atlas_1M_32": G["atlas_1M_20cls_rare"]["n"], "grouped_1M_50": G["atlas_1M_20cls_rare"]["n"],
           "atlas_10M_32": G["atlas_10M_20cls_rare"]["n"], "nested_10M": G["nested_10M_24cls"]["n"],
           "atlas_20M_50_far": 20_000_000, "atlas_20M_50_near": 20_000_000, **{k: G[s]["n"] for k, s, _ in HUNDRED}}
    x0, w = 4.72, 2.76
    rows = G[HUNDRED[0][1]]["n"]
    per_row = G[HUNDRED[0][1]]["d"] * 4 / 2 ** 30         # GiB for one row of 4-byte numbers

    def sizes_axis(ax):
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(1.7e3, 3e8)
        ax.set_xticks([1e4, 1e5, 1e6, 1e7, 1e8], ["10k", "100k", "1M", "10M", "100M"]); ax.minorticks_off()

    def fissure(ax, value):
        for h, (_, col, mk) in HARDWARE.items():
            for k, n in {**size, **big}.items():
                v = value(k, h)
                if v is not None:
                    bump = 0.8 if n >= 1e7 else 0
                    ax.plot(n, v, mk, ms={"o": 4.4, "D": 3.4, "s": 3.6}[mk] + bump, mfc=col, mec="white", mew=0.4, zorder=4)

    # B: seconds against size
    ten = sorted(W[k]["h100"][1] for k, n in big.items() if n == 10_000_000)
    wall = [W[k]["l4"][1] for k, _, _ in HUNDRED]
    P.title(4.22, 0.2, "B", claim(ten[-1] < 16 and max(wall) < 270, "10M points in under 16 s, 100M in under 4.5 min"),
            "Mean time per fit; other methods timed separately, on CPU")
    ax = P.ax(x0, 0.5, w, 2.3)
    sizes_axis(ax); ax.set_ylim(0.05, 3000)
    for m, mk, face, edge, ms in (("hdbscan_15", "D", "white", GREY, 3.2), ("phenograph", "s", LIGHT, GREY, 3.4), ("leiden_res_1.0", "o", GOLD, "white", 4.4)):
        pts = sorted((n, results(S, B, k)[1][m]["time_s"]) for k, n in size.items() if m in results(S, B, k)[1])
        ax.plot(*zip(*pts), mk, ms=ms, mfc=face, mec=edge, mew=0.8 if face != GOLD else 0.4, zorder=2)
    fissure(ax, lambda k, h: W[k][h][1] if h in W.get(k, {}) else None)
    ax.annotate(" and ".join(fix(v, 1) for v in ten) + " s\non one H100", (10_000_000, ten[0]), xytext=(0, -6), textcoords="offset points",
                fontsize=6.8, color=TEAL, ha="center", va="top", linespacing=1.15)
    ax.annotate(f"{fix(wall[1], 0)} s, 40 groups", (rows, wall[1]), xytext=(7, 6), textcoords="offset points", fontsize=6.8, color=NAVY,
                ha="right", va="bottom", annotation_clip=False)
    ax.annotate(f"{fix(wall[0], 0)} s,\none cloud", (rows, wall[0]), xytext=(0, -6), textcoords="offset points", fontsize=6.8, color=NAVY,
                ha="center", va="top", linespacing=1.15)
    ax.set_yticks([0.1, 1, 10, 100, 1000], ["0.1", "1", "10", "100", "1,000"])
    ax.set_ylabel("Wall time (seconds, log scale)", labelpad=2)
    ax.set_xlabel("Points clustered (log scale)", labelpad=2)
    keys = [Line2D([], [], marker=mk, ls="", ms=ms, mfc=f, mec=e, mew=0.6, label=lab) for mk, ms, f, e, lab in (
        ("o", 4.4, NAVY, "white", "FISSURE, L4 GPU"), ("D", 3.4, TEAL, "white", "FISSURE, H100 GPU"), ("s", 3.6, PLUM, "white", "FISSURE, 8-core CPU"),
        ("o", 4.4, GOLD, "white", "Leiden (default)"), ("s", 3.4, LIGHT, GREY, "PhenoGraph"), ("D", 3.2, "white", GREY, "HDBSCAN"))]
    ax.legend(handles=keys, loc="upper left", bbox_to_anchor=(0.0, 1.0), fontsize=6.8, handletextpad=0.3, labelspacing=0.28,
              borderaxespad=0.1, handlelength=1.2)

    # C: host memory against size, then what the two largest fits cost
    y = 3.52
    gib = [PEAK[k]["l4"][1] / 1024 for k, _, _ in HUNDRED]
    P.title(4.22, y, "C", claim(max(gib) < rows * per_row and [round(v) for v in gib] == [7, 16],
                                "100M points in 7 to 16 GiB of host memory"),
            f"Peak memory per fit; the 100M \u00d7 50 table is {fix(rows * per_row, 1)} GiB")
    ax = P.ax(x0, y + 0.3, w, 1.72)
    sizes_axis(ax); ax.set_ylim(0.05, 60)
    xs = np.array([1.7e3, 3e8])
    ax.plot(xs, xs * per_row, "--", color=GREY, lw=0.8, zorder=1)
    ax.annotate(f"size of the table itself\n({G[HUNDRED[0][1]]['d']} columns, 4 bytes each)", (9e5, 9e5 * per_row), xytext=(7, -4), textcoords="offset points",
                fontsize=6.8, color=SOFT, va="top", linespacing=1.15)
    fissure(ax, lambda k, h: PEAK[k][h][1] / 1024 if h in PEAK.get(k, {}) else None)
    ax.annotate(f"{fix(gib[0], 2)} GiB,\none cloud", (rows, gib[0]), xytext=(0, -6), textcoords="offset points", fontsize=6.8, color=NAVY,
                ha="center", va="top", linespacing=1.15)
    ax.annotate(f"{fix(gib[1], 2)} GiB, 40 groups", (rows, gib[1]), xytext=(-6, 9), textcoords="offset points", fontsize=6.8, color=NAVY,
                ha="right", va="center")
    ax.set_yticks([0.1, 1, 10], ["0.1", "1", "10"]); ax.set_ylabel("Host memory (GiB, log scale)", labelpad=2)
    ax.set_xlabel("Points clustered (log scale)", labelpad=2)

    y += 2.62
    P.text(4.41, y + 0.06, "100M \u00d7 50 on one L4,", fontweight="bold", color="#444444")
    P.text(4.41, y + 0.18, f"{old} \u2192 {new}", fontweight="bold", color="#444444")
    for (k, s, lab), x in zip(HUNDRED, (6.2, 7.06)):
        P.text(x, y + 0.12, lab, ha="center", va="center", linespacing=1.15, fontweight="bold", color="#444444")
    P.fig.add_artist(Line2D([4.41 / P.w, 7.5 / P.w], [1 - (y + 0.27) / P.h] * 2, color="#2A2A2A", lw=0.6))
    for i, (lab, f) in enumerate((("Wall time (seconds)", lambda k: (*W[k]["l4"], 0)),
                                  ("Host memory (GiB)", lambda k: (*(v / 1024 for v in PEAK[k]["l4"]), 2)),
                                  ("GPU memory (GiB)", lambda k: (*T["gpu_gib"][k]["l4"], 2)))):
        yy = y + 0.42 + 0.145 * i
        P.text(4.41, yy, lab)
        for (k, _, _), x in zip(HUNDRED, (6.2, 7.06)):
            a, b, places = f(k)
            P.text(x, yy, f"{fix(a, places)} \u2192 {fix(b, places)}", ha="center", color=NAVY if b < a else CRIMSON)
    P.text(4.41, y + 0.42 + 0.145 * 3 + 0.03, "Red: higher than before.  40 groups: one run per version.", color=SOFT)

    # D: assigning new points
    y0 = 7.68
    O = S["online_predict_and_ood"]
    names = {"mnist_70k": "Digits", "hydra_22k": "Hydra cells"}
    P.title(0.08, y0, "D", claim(all(v["test_ari"] >= v["train_ari"] - 0.01 for v in O.values()),
                                 "New points are placed about as well as fitted ones"))
    first, second = "Clustering accuracy (adjusted Rand index)", "Spotting classes never seen (area under ROC curve)"
    rows = [(first, None, None)]
    rows += [(names[k], O[k]["train_ari"], O[k]["test_ari"]) for k in names]
    rows += [(second, None, None)]
    rows += sorted([(names[k], None, O[k]["ood_auroc"]) for k in names]
                   + [("Simulated, 500k points", None, ONE["packed_predict.mix_500k_20k.ood_auroc"][2]),
                      ("Blood subtypes, 5 pairs", None, ONE["ood_5pair_auroc"][2])], key=lambda r: -r[2])
    ax = P.ax(1.5, y0 + 0.12, 1.6, 1.32)
    rows_axis(ax, len(rows), [r[0] if r[2] is not None else "" for r in rows])
    ax.set_xlim(0, 1.03)
    for i, (lab, a, b) in enumerate(rows):
        if b is None:
            ax.annotate(lab, (0, i), xycoords=("axes fraction", "data"), xytext=(-89, -1), textcoords="offset points", fontsize=6.8,
                        fontweight="bold", va="center", color="#444444", annotation_clip=False)
            continue
        ax.plot([0, 1], [i, i], color="#ECEDF0", lw=0.6, zorder=0)
        if a is not None:
            ax.plot(a, i, "o", ms=5.4, mfc="white", mec=GREY, mew=0.9, zorder=2)
        ax.plot(b, i, "o", ms=4.8, mfc=NAVY, mec="white", mew=0.5, zorder=3)
        ax.annotate(f"{fix(a, 3)} \u2192 {fix(b, 3)}" if a is not None else fix(b, 3), (1, i), xycoords=("axes fraction", "data"), xytext=(5, 0),
                    textcoords="offset points", fontsize=6.8, va="center_baseline", color=NAVY, annotation_clip=False)
    k = [r[0] for r in rows].index(second)
    ax.plot([0.5, 0.5], [k + 0.5, len(rows) - 0.5], "--", color=GREY, lw=0.8, zorder=1)
    ax.annotate("chance", (0.5, len(rows) - 1), xytext=(-3, 0), textcoords="offset points", fontsize=6.8, color=SOFT, va="center", ha="right")
    ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"]); ax.tick_params(axis="x", pad=2)
    ax.set_xlabel("Score (1 = perfect)", labelpad=2)
    speed = sorted(v["cells_per_s"] for v in O.values())
    P.text(0.27, y0 + 1.92, "Open: points used in the fit; filled: new points,", color=SOFT)
    P.text(0.27, y0 + 2.045, f"placed at {speed[0] / 1e3:.0f}k to {speed[1] / 1e3:.0f}k per second", color=SOFT)

    # E: leaving out 1% of the points
    Q = S["subsample_stability_99pct"]
    full = {k: results(S, B, k)[1]["fissure_gpu"]["ari"] for k, _, _ in LABELLED}
    claim(sorted(Q) == sorted(full), "panel E shows every labelled dataset")
    order = sorted(full, key=lambda k: -full[k])
    calm = [k for k in order if abs(Q[k]["median_ari"] - full[k]) < 0.01]
    P.title(4.22, y0, "E", f"Dropping 1% of points: {len(calm)} of {len(order)} scores within 0.01")
    ax = P.ax(5.22, y0 + 0.12, 1.4, 1.32)
    label = {k: lab for k, lab, _ in LABELLED}
    rows_axis(ax, len(order), [label[k] for k in order])
    ax.set_xlim(0, 1.03)
    for i, k in enumerate(order):
        a, b = full[k], Q[k]["median_ari"]
        col = NAVY if k in calm else CRIMSON
        ax.plot([0, 1], [i, i], color="#ECEDF0", lw=0.6, zorder=0)
        ax.plot([a, b], [i, i], color=col, lw=1, zorder=1)
        ax.plot(a, i, "o", ms=5.6, mfc="white", mec=GREY, mew=0.9, zorder=2)
        ax.plot(b, i, "o", ms=3.7, mfc=col, mec="white", mew=0.4, zorder=3)
        ax.annotate(f"{fix(a, 3)} \u2192 {fix(b, 3)}", (1, i), xycoords=("axes fraction", "data"), xytext=(5, 0), textcoords="offset points",
                    fontsize=6.8, va="center_baseline", color=col, annotation_clip=False)
    ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"]); ax.tick_params(axis="x", pad=2)
    ax.set_xlabel("Adjusted Rand index (clustering accuracy)", labelpad=2)
    P.text(4.41, y0 + 1.92, "Open: all points; filled: median of ten 99% subsamples.", color=SOFT)
    P.text(4.41, y0 + 2.045, "Red: moved by more than 0.01", color=SOFT)
    P.save(path)
    return P.fig


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=os.path.join(HERE, "..", "docs"), help="where the two PNG files go")
    ap.add_argument("--release-table", default=None, help="full release table (JSON); default: look beside this repository "
                                                          "for the one embedded here")
    ap.add_argument("--metrics", default=None, help="metrics of this release (JSON), checked against final_scorecard.json; "
                                                    "default: look beside this repository")
    ap.add_argument("--sync", action="store_true", help="rewrite RELEASE_TABLE in this script from the full table")
    ap.add_argument("--fonts", help="folder of extra .ttf files, for example Liberation Sans where Arial is missing")
    a = ap.parse_args()
    for name in sorted(os.listdir(a.fonts)) if a.fonts else ():
        if name.endswith(".ttf"):
            mpl.font_manager.fontManager.addfont(os.path.join(a.fonts, name))
    if not set(FACES) & set(mpl.font_manager.fontManager.get_font_names()):
        raise SystemExit("Labels are placed for Liberation Sans, Arial or Helvetica and none is installed; pass --fonts FOLDER")
    data = load(a.release_table, a.sync, a.metrics)
    os.makedirs(a.out, exist_ok=True)
    plates = [plate1(*data, os.path.join(a.out, "fig1_benchmark_overview.png"))]
    if data[2]["version"] == data[0]["version"]:
        plates.append(plate2(*data, os.path.join(a.out, "fig2_scaling_and_stability.png")))
    else:
        print(f"Plate 2 left as it was: v{data[0]['version']} has no release table of its own (latest: v{data[2]['version']})")
    return plates


if __name__ == "__main__":
    main()
