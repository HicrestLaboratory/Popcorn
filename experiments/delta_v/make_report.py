"""Builds the delta-V report (index.html + figures) from the saved results.

Usage: python make_report.py [results_dir] [out_dir] [stacked_results_dir]
Inputs (written by run_all.sh): results_dir/bench_*.json, stacked_*.json, run_all.log;
(written by run_stacked.sh): stacked_results_dir/stacked_bench_*.json, run_stacked.log
Defaults: $SCRATCH/popcorn-bench/deltav/final, results_dir/report, $SCRATCH/popcorn-bench/deltav/stacked_final"""
import glob
import json
import os
import re
import subprocess
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.environ["SCRATCH"], "popcorn-bench/deltav/final")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(RES, "report")
SRES = sys.argv[3] if len(sys.argv) > 3 else os.path.join(os.environ["SCRATCH"], "popcorn-bench/deltav/stacked_final")
os.makedirs(OUT, exist_ok=True)

NAMES = {"acoustic": "acoustic", "synth:100000:64:50": "synthetic", "mnist": "MNIST", "cifar10": "CIFAR-10"}
ORDER = ["acoustic", "synth:100000:64:50", "mnist", "cifar10"]
ALGS = [("popcorn", "Popcorn", "lightskyblue"), ("flash", "PopcornX", "lightgreen")]

runs = [json.load(open(f)) for f in glob.glob(os.path.join(RES, "bench_*.json"))]
runs.sort(key=lambda r: (ORDER.index(r["data"]), r["k"]))


def case(r, sep=", "):
    return f"{NAMES[r['data']]}{sep}k={r['k']}"


def it_ms(r, m):
    return 1e3 * np.array(r["methods"][m]["iter_seconds"])


def t_end(r, alg):
    """Iterations to count: up to and including the first iteration in which no point moved"""
    moved = np.array(r["methods"][alg + "_delta"]["iter_moved"])
    zero = np.flatnonzero(moved == 0)
    return int(zero[0]) + 1 if len(zero) else r["iters"]


def total(r, m, n_it):
    return float(it_ms(r, m)[:n_it].sum())


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), dpi=140)
    plt.close(fig)


# ---------------- figures ----------------
fig, ax = plt.subplots()
for r in runs:
    e = r["methods"]["popcorn_delta"]
    frac = np.array(e["iter_moved"], dtype=float) / r["n"]
    frac[frac == 0] = np.nan
    ax.semilogy(np.arange(1, len(frac) + 1), frac, label=case(r))
ax.set_xlabel("iteration")
ax.set_ylabel("fraction of the points that changed cluster")
ax.set_title("Points that change cluster per iteration")
ax.legend(fontsize=8)
save(fig, "fig_moved.png")


def trace_figure(r, name):
    fig, ax = plt.subplots()
    x = np.arange(1, r["iters"] + 1)
    ax.semilogy(x, it_ms(r, "popcorn"), color="tab:blue", label="Popcorn")
    ax.semilogy(x, it_ms(r, "popcorn_delta"), color="tab:blue", linestyle="--", label="Popcorn, delta V")
    ax.semilogy(x, it_ms(r, "flash"), color="tab:green", label="PopcornX")
    ax.semilogy(x, it_ms(r, "flash_delta"), color="tab:green", linestyle="--", label="PopcornX, delta V")
    ax.set_xlabel("iteration")
    ax.set_ylabel("time of the iteration (ms)")
    ax.set_title(f"Time per iteration, {case(r)}, n = {r['n']}, d = {r['d']}")
    ax.legend()
    save(fig, name)


by = {(r["data"], r["k"]): r for r in runs}
trace_cases = [c for c in [("mnist", 100), ("acoustic", 100)] if c in by]
for i, c in enumerate(trace_cases):
    trace_figure(by[c], f"fig_trace{i + 1}.png")


def totals_figure(n_it_of, title, name):
    fig, ax = plt.subplots()
    x = np.arange(len(runs))
    w = 0.2
    series = [("popcorn", "Popcorn", "lightskyblue", None), ("popcorn_delta", "Popcorn, delta V", "lightskyblue", "//"),
              ("flash", "PopcornX", "lightgreen", None), ("flash_delta", "PopcornX, delta V", "lightgreen", "//")]
    for i, (m, lab, col, hatch) in enumerate(series):
        vals = [total(r, m, n_it_of(r, m.split("_")[0])) for r in runs]
        ax.bar(x + (i - 1.5) * w, vals, w, label=lab, color=col, edgecolor="black", linewidth=0.8, hatch=hatch)
    for j, r in enumerate(runs):
        for a, (alg, _, _) in enumerate(ALGS):
            n_it = n_it_of(r, alg)
            b, dl = total(r, alg, n_it), total(r, alg + "_delta", n_it)
            ax.text(x[j] + (2 * a - 1) * w, max(b, dl) * 1.08, f"{b / dl:.1f}x", ha="center", va="bottom", fontsize=7)
    ax.set_yscale("log")
    ax.set_ylim(top=ax.get_ylim()[1] * 2)
    ax.set_xticks(x)
    ax.set_xticklabels([case(r, "\n") for r in runs], fontsize=8)
    ax.set_ylabel("time of the iterations (ms)")
    ax.set_title(title)
    ax.legend(fontsize=8, ncol=2, loc="upper left")
    save(fig, name)


totals_figure(lambda r, alg: min(20, t_end(r, alg)), "Clustering Time (20 iterations)", "fig_total20.png")
totals_figure(lambda r, alg: t_end(r, alg), "Clustering Time (to the fixed point, at most 100 iterations)",
              "fig_total_end.png")

fig, ax = plt.subplots()
for alg, lab, col in ALGS:
    xs, ys = [], []
    for r in runs:
        e = r["methods"][alg + "_delta"]
        base, dl = it_ms(r, alg), it_ms(r, alg + "_delta")
        for t in range(1, t_end(r, alg)):
            if e["iter_delta"][t] and e["iter_moved"][t - 1] > 0:
                xs.append(e["iter_moved"][t - 1] / r["n"])
                ys.append(dl[t] / base[t])
    ax.loglog(xs, ys, "o", markersize=3, color="tab:blue" if alg == "popcorn" else "tab:green", label=lab)
xx = np.logspace(-5, np.log10(0.5), 50)
ax.loglog(xx, 2 * xx, color="tab:blue", linewidth=0.8, label="model 2m/n")
ax.loglog(xx, 4 * xx, color="tab:green", linewidth=0.8, label="model 4m/n")
ax.axhline(1.0, color="gray", linewidth=0.6)
ax.set_xlabel("fraction m/n of the points that moved")
ax.set_ylabel("time of a delta iteration / time of a full iteration")
ax.set_title("Cost of a delta iteration, all cases")
ax.legend()
save(fig, "fig_model.png")


# ---------------- tables ----------------
def table(head, rows, caption, number):
    h = "".join(f"<th>{c}</th>" for c in head)
    body = "\n".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in rows)
    return (f'<p class="caption"><b>Table {number}.</b> {caption}</p>\n'
            f'<div class="tw"><table><tr>{h}</tr>\n{body}</table></div>')


setup_rows = [[NAMES[d], by[(d, k)]["n"], by[(d, k)]["d"], f"{4 * by[(d, k)]['n'] ** 2 / 2 ** 30:.1f}"]
              for d in ORDER for k in [100] if (d, k) in by]

tot_rows, speed = [], {"popcorn": {}, "flash": {}}
for r in runs:
    for alg, lab, _ in ALGS:
        te = t_end(r, alg)
        row = [case(r), lab, te if te < r["iters"] else f"&gt; {r['iters']}"]
        for n_it in [10, 20, 50, te]:
            n_eff = min(n_it, te)
            b, dl = total(r, alg, n_eff), total(r, alg + "_delta", n_eff)
            row += [f"{b:.1f}", f"{dl:.1f}", f"{b / dl:.1f}x"]
            speed[alg].setdefault(n_it if n_it != te else "end", []).append(b / dl)
        tot_rows.append(row)

def init_ms(r, alg):
    """Init is the same code for all variants of a method: the smallest of the three medians"""
    return 1e3 * min(r["methods"][m]["init_seconds"] for m in [alg, alg + "_delta", alg + "_full"])


e2e_rows, e2e = [], {"popcorn": [], "flash": [], "ratio": []}
for r in runs:
    row = [case(r)]
    vals = {}
    for alg, lab, _ in ALGS:
        te = t_end(r, alg)
        for m in [alg, alg + "_delta"]:
            vals[m] = init_ms(r, alg) + total(r, m, te)
        e2e[alg].append(vals[alg] / vals[alg + "_delta"])
    e2e["ratio"].append(vals["popcorn_delta"] / vals["flash_delta"])
    row += [f"{init_ms(r, 'popcorn'):.0f}", f"{init_ms(r, 'flash'):.0f}"]
    row += [f"{vals[m]:.0f}" for m in ["popcorn", "popcorn_delta", "flash", "flash_delta"]]
    row += [f"{vals['popcorn'] / vals['popcorn_delta']:.1f}x", f"{vals['flash'] / vals['flash_delta']:.1f}x",
            f"{vals['popcorn_delta'] / vals['flash_delta']:.2f}"]
    e2e_rows.append(row)

iter_rows = []
for r in runs:
    e = r["methods"]
    pb, fb = np.median(it_ms(r, "popcorn")), np.median(it_ms(r, "flash"))
    row = [case(r), f"{pb:.2f}", f"{fb:.2f}", f"{pb / fb:.2f}"]
    for alg in ["popcorn", "flash"]:
        te = t_end(r, alg)
        dl = it_ms(r, alg + "_delta")
        mv = np.array(e[alg + "_delta"]["iter_moved"]) / r["n"]
        for t in [4, 19]:
            row.append(f"{dl[t]:.2f} ({100 * mv[t - 1]:.2f}%)" if t < te else "-")
        row.append(f"{dl[te - 1]:.2f}")
    iter_rows.append(row)

ctl_rows = []
for r in runs:
    row = [case(r)]
    for alg in ["popcorn", "flash"]:
        b, f = np.median(it_ms(r, alg)[1:]), np.median(it_ms(r, alg + "_full")[1:])
        row += [f"{b:.2f}", f"{f:.2f}", f"{100 * (f - b) / b:+.1f}%"]
    ctl_rows.append(row)

obj_rows, max_rel = [], 0.0
for r in runs:
    e = r["methods"]
    ref = e["popcorn"]["objective64"]
    row = [case(r), f"{ref:.6e}"]
    for m in ["popcorn_full", "popcorn_delta", "flash", "flash_full", "flash_delta"]:
        rel = (e[m]["objective64"] - ref) / ref
        max_rel = max(max_rel, abs(rel))
        row.append(f"{rel:+.1e}")
    for m in ["popcorn_delta", "flash_delta"]:
        row.append(f"{(e[m]['refresh10_objective64'] - ref) / ref:+.1e}")
    obj_rows.append(row)

lab_rows = []
for r in runs:
    e = r["methods"]
    lab_rows.append([case(r), e["popcorn_full"]["labels_differ_from_base"], e["popcorn_delta"]["labels_differ_from_base"],
                     e["flash_full"]["labels_differ_from_base"], e["flash_delta"]["labels_differ_from_base"]])

drift_rows, max_drift = [], 0.0
for r in runs:
    row = [case(r)]
    for alg in ["popcorn", "flash"]:
        e = r["methods"][alg + "_delta"]
        rel = e["delta_error"] / e["delta_scale"]
        max_drift = max(max_drift, rel)
        row += [int(np.sum(e["iter_delta"])), f"{e['delta_error']:.1e}", f"{e['delta_scale']:.1e}", f"{rel:.1e}"]
    drift_rows.append(row)

# float64 reference check and stacked counts
log = open(os.path.join(RES, "run_all.log"), errors="replace").read()
ref_rows = []
for block in re.finditer(r"^(\w+) n=(\d+) d=\d+ k=(\d+) iters=(\d+); float64 moved.*\n((?:  .*\n)+)", log, re.M):
    for line in block.group(5).splitlines():
        m = re.match(r"\s+(\S+)\s+objective (\S+)(?:\s+labels differ from float64: (\d+))?", line)
        if m and m.group(1) != "float64":
            ref_rows.append([f"{NAMES[block.group(1)]}, first {block.group(2)} points, k={block.group(3)}, "
                             f"{block.group(4)} iterations", m.group(1), m.group(2), m.group(3)])

stacked = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(RES, "stacked_*.json")))]
st_rows, bl_rows = [], []
for s in stacked:
    n, sr = s["n"], s["s"]
    sum_m, union = np.array(s["sum_m"], dtype=float), np.array(s["union"], dtype=float)
    for t in [1, 4, 9, 19, 49, 99]:
        if t < s["iters"] and sum_m[t - 1] > 0:
            st_rows.append([f"{NAMES[s['data']]}, k={s['k']}", t + 1, f"{2 * sum_m[t - 1] / (sr * n):.4f}",
                            f"{union[t - 1] / n:.4f}", f"{sum_m[t - 1] / union[t - 1]:.2f}",
                            f"{4 * union[t - 1] / n:.3f}"])
    mv, bf = np.array(s["run0_moved"], dtype=float), np.array(s["run0_block_fraction"])
    for t in [1, 4, 9, 19, 49, 99]:
        if t < s["iters"] and mv[t - 1] > 0:
            bl_rows.append([f"{NAMES[s['data']]}, k={s['k']}", t + 1, f"{mv[t - 1] / n:.4f}", f"{bf[t - 1]:.3f}",
                            f"{1 - (1 - bf[t - 1]) ** 2:.3f}", f"{min(4 * mv[t - 1] / n, 9.99):.3f}"])


# ---------------- stacked runs with delta V ----------------
sruns = [json.load(open(f)) for f in glob.glob(os.path.join(SRES, "stacked_bench_*.json"))]
sruns.sort(key=lambda r: (ORDER.index(r["data"]), r["k"]))
KINDS = ["stacked", "stacked_delta", "separate", "separate_delta"]


def s_end(r, alg):
    """Up to and including the first iteration in which no pair moved in the stacked delta run (the
    update of the next iteration is then empty)"""
    e = r["methods"][alg + "_stacked_delta"]
    moved = np.array(e["iter_moved"])
    zero = np.flatnonzero((moved[1:] == 0) & (np.array(e["iter_delta"][1:]) == 1))
    return int(zero[0]) + 1 if len(zero) else r["iters"]


def s_total(r, m, n_it):
    return float(1e3 * np.sum(r["methods"][m]["iter_seconds"][:n_it]))


st_time_rows, st_sp = [], {"popcorn": {"d20": [], "dend": [], "s20": [], "send": []},
                           "flash": {"d20": [], "dend": [], "s20": [], "send": []}}
for r in sruns:
    for alg, lab, _ in ALGS:
        te = s_end(r, alg)
        row = [case(r), lab, te if te < r["iters"] else f"&gt; {r['iters']}",
               int(np.sum(r["methods"][alg + "_stacked_delta"]["iter_delta"]))]
        for key, n_it in [("20", min(20, te)), ("end", te)]:
            v = {kd: s_total(r, f"{alg}_{kd}", n_it) for kd in KINDS}
            row += [f"{v[kd]:.0f}" for kd in KINDS]
            row += [f"{v['stacked'] / v['stacked_delta']:.1f}x", f"{v['separate_delta'] / v['stacked_delta']:.2f}x"]
            st_sp[alg]["d" + key].append(v["stacked"] / v["stacked_delta"])
            st_sp[alg]["s" + key].append(v["separate_delta"] / v["stacked_delta"])
        st_time_rows.append(row)

st_obj_rows, st_max_rel = [], 0.0
for r in sruns:
    for alg, lab, _ in ALGS:
        ref = np.array(r["methods"][alg + "_stacked"]["objective64"])
        row = [case(r), lab, f"{ref.min():.6e}"]
        for kd in KINDS[1:]:
            o = np.array(r["methods"][f"{alg}_{kd}"]["objective64"])
            rel = (o - ref) / ref
            st_max_rel = max(st_max_rel, float(np.abs(rel).max()))
            row += [f"{(o.min() - ref.min()) / ref.min():+.1e}", f"{np.abs(rel).max():.1e}"]
        st_obj_rows.append(row)

slog_path = os.path.join(SRES, "run_stacked.log")
slog = open(slog_path, errors="replace").read() if os.path.exists(slog_path) else ""
st_ref_rows = []
for block in re.finditer(r"^(\w+) n=(\d+) d=\d+ k=(\d+) s=(\d+) iters=(\d+)\n  float64 objectives.*\n((?:  .*\n)+)", slog, re.M):
    for line in block.group(6).splitlines():
        m = re.match(r"\s+(\S+)\s+labels differ from float64: (\[[^\]]*\])", line)
        if m:
            st_ref_rows.append([f"{NAMES[block.group(1)]}, first {block.group(2)} points, k={block.group(3)}, "
                                f"{block.group(4)} runs, {block.group(5)} iterations", m.group(1), m.group(2)])

strace = {(r["data"], r["k"]): r for r in sruns}.get(("mnist", 100), sruns[0] if sruns else None)
if strace is not None:
    for alg, lab, _ in ALGS:
        fig, ax = plt.subplots()
        x = np.arange(1, strace["iters"] + 1)
        for kd, name, style in [("stacked", "stacked", "-"), ("stacked_delta", "stacked, delta V", "--"),
                                ("separate", "separate runs", ":"), ("separate_delta", "separate runs, delta V", "-.")]:
            ax.semilogy(x, 1e3 * np.array(strace["methods"][f"{alg}_{kd}"]["iter_seconds"]), linestyle=style, label=name)
        ax.set_xlabel("iteration")
        ax.set_ylabel("time of the iteration, all runs (ms)")
        ax.set_title(f"{lab}, {strace['s']} runs, {case(strace)}")
        ax.legend()
        save(fig, f"fig_stacked_{alg}.png")

if sruns:
    fig, ax = plt.subplots()
    labels, groups = [], []
    for r in sruns:
        for alg, lab, col in ALGS:
            n_it = min(20, s_end(r, alg))
            labels.append(f"{NAMES[r['data']]}\nk={r['k']}\n{lab}")
            groups.append(([s_total(r, f"{alg}_{kd}", n_it) for kd in KINDS], col))
    x = np.arange(len(groups))
    w = 0.2
    for i, (kd, hatch) in enumerate(zip(KINDS, [None, "//", "..", "xx"])):
        ax.bar(x + (i - 1.5) * w, [g[0][i] for g in groups], w, color=[g[1] for g in groups], edgecolor="black",
               linewidth=0.8, hatch=hatch)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor="white", edgecolor="black", hatch=h, label=l) for h, l in
                       [(None, "stacked"), ("//", "stacked, delta V"), ("..", "separate"), ("xx", "separate, delta V")]],
              fontsize=8, ncol=2)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=6)
    ax.set_ylabel("time of the iterations, all runs (ms)")
    ax.set_title("Clustering Time (20 iterations), 10 runs")
    save(fig, "fig_stacked_total20.png")


def srng(alg, key, digits=1):
    v = st_sp[alg][key]
    return f"{min(v):.{digits}f}x to {max(v):.{digits}f}x" if v else "-"


def srng0(alg):
    """Stacked against separate without delta V, to the end"""
    v = [s_total(r, alg + "_separate", s_end(r, alg)) / s_total(r, alg + "_stacked", s_end(r, alg)) for r in sruns]
    return f"{min(v):.2f}x to {max(v):.2f}x" if v else "-"


def rng(alg, key):
    v = speed[alg][key]
    return f"{min(v):.1f}x to {max(v):.1f}x"


try:
    head = subprocess.run(["git", "-C", HERE, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    branch = subprocess.run(["git", "-C", HERE, "rev-parse", "--abbrev-ref", "HEAD"], capture_output=True, text=True).stdout.strip()
except Exception:
    head, branch = "?", "?"

T = {}
T[1] = table(["Data", "n", "d", "stored K (GiB)"], setup_rows,
             "Datasets. The points are z-score normalized. The kernel is gaussian with $\\gamma = 1/d$. "
             "Each dataset runs with k = 10 and k = 100.", 1)
T[2] = table(["Case", "Method", "fixed point at iteration"] +
             [x for n_it in ["10 it.", "20 it.", "50 it.", "to the fixed point"] for x in
              [f"full, {n_it} (ms)", f"delta V, {n_it} (ms)", "speedup"]], tot_rows,
             "Time of the iterations (sum of the per-iteration medians, init not included). "
             "If the run reaches its fixed point (no point moves) before the given iteration count, the sum stops there, "
             "for the two methods. \"&gt; 100\": no fixed point in 100 iterations; the last column group then has all 100 iterations.", 2)
T[3] = table(["Case", "Popcorn init (ms)", "PopcornX init (ms)", "Popcorn (ms)", "Popcorn, delta V (ms)", "PopcornX (ms)",
              "PopcornX, delta V (ms)", "Popcorn speedup", "PopcornX speedup", "Popcorn delta V / PopcornX delta V"], e2e_rows,
             "Init plus the iterations to the fixed point (or 100 iterations). Init is the same code for the variants of a method; "
             "the table uses the smallest of the three per-variant medians (unchanged, delta V, control) for all of them. "
             "For Popcorn, init has the kernel matrix computation.", 3)
T[4] = table(["Case", "Popcorn full (ms)", "PopcornX full (ms)", "Popcorn / PopcornX",
              "Popcorn delta V, it. 5 (ms)", "it. 20", "last it.", "PopcornX delta V, it. 5 (ms)", "it. 20", "last it."], iter_rows,
             "Time of one iteration. Full: median over the 100 iterations of the unchanged code. Delta V: iterations 5 and 20 "
             "(in parentheses: fraction of the points that moved before the iteration) and the last counted iteration "
             "(the fixed point, or iteration 100).", 4)
T[5] = table(["Case", "Popcorn (ms)", "Popcorn, new code, full (ms)", "difference", "PopcornX (ms)",
              "PopcornX, new code, full (ms)", "difference"], ctl_rows,
             "Control: the new code path with a full product in every iteration (threshold 0) against the unchanged code. "
             "Median time per iteration, iterations 2 to 100.", 5)
T[6] = table(["Case", "Popcorn objective", "Popcorn, new code, full", "Popcorn, delta V", "PopcornX", "PopcornX, new code, full",
              "PopcornX, delta V", "Popcorn, delta V, refresh 10", "PopcornX, delta V, refresh 10"], obj_rows,
             "Kernel k-means objective of the labels after 100 iterations, computed in float64 on the CPU. "
             "Columns 3 to 9: relative difference to the Popcorn objective (negative: lower objective).", 6)
T[7] = table(["Case", "Popcorn, new code, full", "Popcorn, delta V", "PopcornX, new code, full", "PopcornX, delta V"], lab_rows,
             "Number of points whose label after 100 iterations differs from the unchanged code of the same method.", 7)
T[8] = table(["Case", "Popcorn: delta updates", "max |F - F<sub>full</sub>|", "max |F<sub>full</sub>|", "relative",
              "PopcornX: delta updates", "max |F - F<sub>full</sub>|", "max |F<sub>full</sub>|", "relative"], drift_rows,
             "Error of the updated sums F after 100 iterations with no refresh (the number of delta updates is in the table; "
             "the other iterations are full products): "
             "F against a full product for the same labels. Popcorn stores $-2K$, so its F is twice as large.", 8)
T[9] = table(["Subset", "Method", "float64 objective of the labels", "labels that differ from the float64 run"], ref_rows,
             "Check against an exact float64 NumPy kernel k-means from the same start.", 9)
T[10] = table(["Case", "iteration", "stacked delta V nonzeros / stacked V nonzeros", "union of moved points / n",
               "sum of moved points / union", "PopcornX: shared delta pass / shared full pass (model)"], st_rows,
              "Stacked runs, counts only (s = 10 single runs from 10 starts). Iteration: the iteration whose product would "
              "use the update. Column 3: $2\\sum_r m_r / (s n)$. Column 6: $4|U|/n$.", 10)
T[12] = table(["Case", "Method", "all runs at a fixed point at iteration", "delta updates",
               "20 it.: stacked (ms)", "stacked, delta V", "separate", "separate, delta V", "delta V speedup (stacked)",
               "stacked delta V against separate delta V",
               "to the end: stacked (ms)", "stacked, delta V", "separate", "separate, delta V", "delta V speedup (stacked)",
               "stacked delta V against separate delta V"], st_time_rows,
              "Stacked runs, s = 10: time of the iterations for all runs (sum of the per-iteration medians, init not "
              "included). Separate: 10 single fits, times added. To the end: to the first iteration with no moved pair in "
              "any run, or 100 iterations.", 12)
T[13] = table(["Case", "Method", "stacked: best objective", "stacked, delta V: best", "max over runs",
               "separate: best", "max over runs", "separate, delta V: best", "max over runs"], st_obj_rows,
              "Float64 objectives of the 10 runs after 100 iterations, relative to the stacked runs without delta V of "
              "the same method. Best: relative difference of the lowest objective of the 10 runs. Max over runs: largest "
              "absolute relative difference of one run (same start).", 13)
T[14] = table(["Subset", "Method", "labels that differ from the float64 run, per run"], st_ref_rows,
              "Stacked runs against an exact float64 NumPy kernel k-means from the same starts (after renumbering of "
              "the clusters). delta_thr0: the delta code path with full products.", 14)
T[11] = table(["Case", "iteration", "moved / n", "column blocks with a moved point",
               "tiles needed with the symmetric kernel", "compacted form: tiles / full tiles (4m/n)"], bl_rows,
              "Block skipping without compaction (run 0 of the stacked check). Points sorted by cluster, blocks of 128 points.", 11)

fig_traces = ""
for i, c in enumerate(trace_cases):
    r = by[c]
    fig_traces += (f'<figure><img src="fig_trace{i + 1}.png" alt="Line plot of the time per iteration of the four methods">'
                   f"<figcaption><b>Figure {i + 2}.</b> Time of each iteration, {case(r)} (n = {r['n']}, d = {r['d']}). "
                   "Median of 3 repetitions. Solid: unchanged code. Dashed: delta V.</figcaption></figure>\n")
nf = 2 + len(trace_cases)
fig_stacked = ""
if sruns:
    fig_stacked = (f'<figure><img src="fig_stacked_total20.png" alt="Grouped bar chart of the time of 20 iterations of 10 runs">'
                   f"<figcaption><b>Figure {nf + 3}.</b> Time of the first 20 iterations of 10 runs, init not included. "
                   "Blue: Popcorn. Green: PopcornX.</figcaption></figure>\n"
                   f'<figure><img src="fig_stacked_popcorn.png" alt="Line plot of the time per iteration, Popcorn, 10 runs">'
                   f"<figcaption><b>Figure {nf + 4}.</b> Popcorn, time of each iteration for all 10 runs, {case(strace)}.</figcaption></figure>\n"
                   f'<figure><img src="fig_stacked_flash.png" alt="Line plot of the time per iteration, PopcornX, 10 runs">'
                   f"<figcaption><b>Figure {nf + 5}.</b> PopcornX, time of each iteration for all 10 runs, {case(strace)}.</figcaption></figure>\n")

first_frac = [r["methods"]["popcorn_delta"]["iter_moved"][0] / r["n"] for r in runs]
n_extra_full = sum(1 for r in runs if int(np.sum(r["methods"]["flash_delta"]["iter_delta"])) < r["iters"] - 1)
pop_ctl = [abs(float(row[3].rstrip("%"))) for row in ctl_rows]
fl_ctl = [abs(float(row[6].rstrip("%"))) for row in ctl_rows]
n_cases = len(runs)
n_fixed = sum(1 for r in runs if t_end(r, "popcorn") < r["iters"])

html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Delta-V kernel k-means</title>
<meta name="claude:search" content="Technical note on delta-V updates for kernel k-means on GPUs: the sums K Z^T are updated with only the points that changed cluster, for a stored kernel matrix (SpMM) and for a matrix-free tile method. It has timing tables, matplotlib figures, accuracy checks against float64, limitations, and reproduction commands. Plain working-note layout with numbered sections.">
<style>
:root {{ --bg: #ffffff; --fg: #111111; --rule: #888888; --link: #1a0dab; --muted: #444444;
  --serif: "Times New Roman", Times, "Liberation Serif", serif; --mono: "Courier New", Courier, monospace; }}
@media (prefers-color-scheme: dark) {{ :root:not([data-theme="light"]) {{ --bg: #16171a; --fg: #e6e6e6;
  --rule: #777777; --link: #8ab4f8; --muted: #bbbbbb; color-scheme: dark; }} }}
:root[data-theme="dark"] {{ --bg: #16171a; --fg: #e6e6e6; --rule: #777777; --link: #8ab4f8; --muted: #bbbbbb;
  color-scheme: dark; }}
body {{ background: var(--bg); color: var(--fg); font-family: var(--serif); font-size: 17px; line-height: 1.45;
  margin: 0; padding-inline: 16px; padding-block: 24px; }}
main {{ max-width: 46em; margin: 0 auto; }}
h1 {{ font-size: 1.6em; text-align: center; font-weight: normal; margin-bottom: 0.3em; text-wrap: balance; }}
.byline {{ text-align: center; color: var(--muted); margin-top: 0; }}
h2 {{ font-size: 1.25em; font-weight: bold; margin-top: 1.8em; }}
h3 {{ font-size: 1.05em; font-weight: bold; margin-top: 1.3em; }}
.abstract {{ margin: 1.5em 2em; }}
.abstract p:first-child::before {{ content: "Abstract. "; font-weight: bold; }}
a {{ color: var(--link); }}
code, pre {{ font-family: var(--mono); font-size: 0.9em; }}
pre {{ overflow-x: auto; border-left: 1px solid var(--rule); padding-left: 0.8em; }}
.tw {{ overflow-x: auto; margin: 0.4em 0 1.2em 0; }}
table {{ border-collapse: collapse; font-size: 0.82em; font-variant-numeric: tabular-nums; margin: 0 auto; }}
th, td {{ border: 1px solid var(--rule); padding: 0.2em 0.5em; text-align: right; }}
th {{ font-weight: normal; text-align: center; }}
td:first-child, td:nth-child(2) {{ text-align: left; }}
figure {{ margin: 1.5em 0; text-align: center; }}
figure img {{ max-width: 100%; width: 36em; height: auto; background: #ffffff; }}
figcaption {{ font-size: 0.92em; text-align: left; margin: 0.5em 1em; }}
.caption {{ font-size: 0.92em; margin: 1.2em 1em 0.3em 1em; }}
ol.refs li {{ margin-bottom: 0.4em; }}
mjx-container {{ overflow-x: auto; overflow-y: hidden; max-width: 100%; }}
</style>
<script>window.MathJax = {{ tex: {{ inlineMath: [["$", "$"], ["\\\\(", "\\\\)"]] }}, svg: {{ fontCache: "global" }} }};</script>
<script src="https://cdnjs.cloudflare.com/ajax/libs/mathjax/3.2.2/es5/tex-svg.js" async></script>
</head>
<body>
<main>
<h1>Delta-V Updates for Kernel k-Means in Popcorn and PopcornX</h1>
<p class="byline">2026-12-22 &middot; branch <code>{branch}</code>, HEAD <code>{head}</code> plus uncommitted changes</p>

<div class="abstract">
<p>In a kernel k-means iteration the product $K V^T$ of the kernel matrix and the cluster indicator is the main cost.
When few points change cluster, the difference of two subsequent indicators has few nonzeros. This note evaluates an
update of the unnormalized sums $F = K Z^T$ with this difference, for Popcorn (stored $K$, SpMM) and for PopcornX
(FlashKKM; $K$ recomputed in tiles). On {n_cases} cases (n = 50,000 to 100,000, k = 10 and 100, one A100) the iterations to
the fixed point, or 100 iterations, are {rng("popcorn", "end")} faster for Popcorn and {rng("flash", "end")} faster for
PopcornX; for the first 20 iterations the speedups are {rng("popcorn", 20)} and {rng("flash", 20)}. The gain depends on the
number of iterations, because the first iterations move many points. With init (for Popcorn the kernel matrix) the
speedups to the fixed point are {min(e2e["popcorn"]):.1f}x to {max(e2e["popcorn"]):.1f}x and {min(e2e["flash"]):.1f}x to
{max(e2e["flash"]):.1f}x, and PopcornX with delta V is {min(e2e["ratio"]):.1f}x to {max(e2e["ratio"]):.1f}x faster than
Popcorn with delta V. The final objectives agree to a relative difference of
{max_rel:.0e} or less, which is also the spread between the unchanged methods. The relative error of the updated
sums after 100 iterations is at most {max_drift:.0e}. The update is also implemented for stacked runs (10 runs that share
one $K$): it makes them {srng("popcorn", "dend")} (Popcorn) and {srng("flash", "dend")} (PopcornX) faster. With delta V on, the stacked runs have {srng("popcorn", "send", 2)} (Popcorn) and {srng("flash", "send", 2)}
(PopcornX) the speed of 10 separate delta-V runs, so stacking adds less than it does without delta V.</p>
</div>

<h2>1. Problem</h2>
<p>Kernel k-means with $n$ points and $k$ clusters assigns point $i$ to $\\arg\\min_c D(i,c)$ with
$D(i,c) = -2 E(i,c) + \\tilde c_c$, $E = K V^T$, and $\\tilde c_c = \\frac{{1}}{{|c|}} \\sum_{{i \\in c}} E(i,c)$.
$V$ is the $k \\times n$ indicator with $V(c,i) = 1/|c|$ if point $i$ is in cluster $c$. Popcorn [1] stores $K$
and computes $E$ with one sparse-dense product (cuSPARSE SpMM, $n$ nonzeros in $V$, $n^2$ multiply-adds, $4n^2$ bytes of
$K$ read). PopcornX (FlashKKM) does not store $K$: it computes $K$ in $128 \\times 128$ tiles from the points with
tensor-core GEMMs and multiplies each tile with $V$ at once, in every iteration.</p>
<p>The question: if the indicators of two subsequent iterations are similar, can the product use only their difference,
and how much time does that save in the two methods? A second question is whether the same update works with stacked
runs (several runs that share one $K$); Section 6 has the implementation and the results.</p>

<h2>2. Method</h2>
<h3>2.1 Unnormalized sums</h3>
<p>The values $1/|c|$ of $V$ change for all points of a cluster when one point enters or leaves it. Thus the difference of
two indicators $V$ is not sparse. The update uses the 0/1 indicator $Z$ and keeps $F = K Z^T$ ($n \\times k$). Then
$E(i,c) = F(i,c)/|c|$ and $\\tilde c_c = \\frac{{1}}{{|c|^2}} \\sum_{{i \\in c}} F(i,c)$, both computed from $F$ in $O(nk)$.
If $m$ points changed cluster, $\\Delta Z = Z_{{new}} - Z_{{old}}$ has $2m$ nonzeros: $+1$ in the new cluster and $-1$
in the old cluster of each moved point, and</p>
<p style="text-align:center">$F \\leftarrow F + K\\, \\Delta Z^T .$</p>
<p>A full product computes $F$ in the first iteration and when $m$ is above a threshold. A refresh period (a full
product after a given number of updates) is available and is off in the timed runs.</p>

<h3>2.2 Popcorn</h3>
<p>$\\Delta Z$ is built as a CSR matrix with CUB (select of the moved points, radix sort of the $2m$ entries by cluster) and
multiplied with the same cuSPARSE call as the baseline (<code>CUSPARSE_SPMM_CSR_ALG2</code>), with $\\beta = 1$ to add
to $F$. The cost is $2m$ rows of $K$ in place of $n$. The update is used if $m \\le 0.5\\,n$. The distances
$F(i,c)/|c| + \\tilde c_c$ are written to a second $n \\times k$ array; the argmin and the objective use the same RAFT calls
as the baseline. Additional memory: one $n \\times k$ array and $O(n)$ index arrays.</p>

<h3>2.3 PopcornX</h3>
<p>Only the columns of $K$ of the moved points are needed. The moved points are copied to a compact array, sorted by
cluster, and the existing cross mode of the fused kernel (rows: all $n$ points; columns: another point set; used for
<code>predict</code>) adds $K(\\cdot, \\text{{moved}})$ times the indicator to $F$. The kernel is not changed. It runs two times:
with the moved points sorted by their new cluster (values $+1$) and sorted by their old cluster (values $-1$). During
delta iterations the $n$ points are not sorted again; the sort by cluster is done only before a full pass. The update is
used if $m \\le 0.25\\,n$. Additional memory: a point array for $0.25\\,n$ points.</p>
<p>This is a compacted form of the proposed block skipping. Skipping the blocks of the sorted point array that have no
moved point, without compaction, removes less work: see Section 7.</p>

<h3>2.4 Cost model</h3>
<p>Popcorn: a delta product reads $2m$ rows of $K$ and a full product $n$ rows; the ratio is $2m/n$.
PopcornX: the full pass computes each tile one time for a pair of blocks ($K$ is symmetric), $n^2/2$ kernel values. The delta
update computes $n \\cdot m$ values two times (new and old cluster order), with no symmetry; the ratio is $4m/n$. A kernel
that applies $+1$ and $-1$ to one tile would give $2m/n$; it is not implemented (Section 8).
Each method also has costs that do not depend on $m$: the argmin over $n \\times k$ values and the bookkeeping.</p>

<h2>3. Experimental setup</h2>
<p><b>Hardware and software.</b> One NVIDIA A100-SXM4-80GB (Perlmutter, one node, one job step for all runs), CUDA 12.9,
cuSPARSE and cuBLAS from the same toolkit, RAFT 24.08. PopcornX uses TF32 tensor-core inputs with FP32 accumulation;
Popcorn uses FP32.</p>
{T[1]}
<p><b>Methods.</b> (1) Popcorn, unchanged code. (2) Popcorn with delta V. (3) PopcornX, unchanged code. (4) PopcornX with
delta V. Two controls: the new code of (2) and (4) with a full product in every iteration.</p>
<p><b>Comparable runs.</b> All methods get the same z-score normalized float32 points (normalization in the library is off)
and the same start: each point starts in the cluster of the nearest of $k$ random points (computed in float64 NumPy, seed 1).
All runs do 100 iterations with the convergence test off. The methods use different floating-point arithmetic, so their
label sequences can differ after some iterations (Section 5).</p>
<p><b>What is timed.</b> Each iteration is timed separately with the host clock after <code>cudaDeviceSynchronize</code> at
the end of the iteration. The first iteration includes the buffer allocations of <code>run()</code>. The delta-V
iterations include all of the bookkeeping: the count and list of the moved points, the sort, the copy of the moved points,
the work-item upload, and the read of the count to the host. Each method runs 3 times, in turn with the other methods,
after one warm-up fit of each method; the tables use the median of each iteration over the 3 repetitions. One throw-away
process runs first on the node.</p>
<p><b>What is excluded.</b> Init (copy to the GPU, and for Popcorn the kernel matrix) is not in the iteration times; Table 3
adds it. Loading the data, the normalization, the start, and the float64 objective are not timed. The per-iteration timer
adds one device synchronization per iteration to PopcornX (Popcorn has them already).</p>
<p><b>Iteration count.</b> With a fixed iteration count, a run that reaches its fixed point early continues to do full
products in the unchanged code, while a delta iteration with no moved point does almost no work. To prevent an inflated
speedup, all sums stop at the first iteration in which no point moved in the delta-V run of the method (the unchanged
code and the delta-V code of one method are summed over the same iterations). {n_fixed} of the {n_cases} cases reach a
fixed point in 100 iterations. The library's convergence test (objective change below $10^{{-4}}$) was not used. It stops
no later than one iteration after the fixed point and can stop earlier; in the stacked-run study [2] it stopped
MNIST k = 100 runs after 73 to 146 iterations.</p>

<h2>4. Results</h2>
<h3>4.1 Points that change cluster</h3>
<figure><img src="fig_moved.png" alt="Line plot of the fraction of moved points against the iteration for eight cases">
<figcaption><b>Figure 1.</b> Fraction $m/n$ of the points that change cluster in each iteration (Popcorn delta-V runs).
A line ends where the run reaches its fixed point.</figcaption></figure>
<p>The first iteration moves {100 * min(first_frac):.0f}% to {100 * max(first_frac):.0f}% of the points. The fraction
decreases fast in the first iterations and then slowly. It is above the PopcornX threshold of 0.25 only after the first
iteration, in {n_extra_full} of the {n_cases} cases; all later iterations are delta iterations in the two methods.</p>

<h3>4.2 Time per iteration</h3>
{fig_traces}
{T[4]}
<p>The time of a delta iteration follows the number of moved points. In the last iterations it is near the fixed cost
of the method (argmin and bookkeeping). The PopcornX delta time decreases in steps, one step for each 128-point block of
moved points. For the full product, Popcorn is slower per iteration than PopcornX on the two
datasets with small $d$ (acoustic, synthetic) and faster on MNIST and CIFAR-10. Popcorn's full-product time also
depends on $k$ (it is 1.6 to 2.0 times higher at k = 10 than at k = 100 on all four datasets); the cause is in the
cuSPARSE routine and was not analysed.</p>

<h3>4.3 Total time</h3>
<figure><img src="fig_total20.png" alt="Grouped bar chart of the time of 20 iterations for four methods on eight cases">
<figcaption><b>Figure {nf}.</b> Time of the first 20 iterations (fewer if the fixed point comes first), init not included.
Hatched bars: delta V. The numbers are the speedups of delta V over the unchanged code.</figcaption></figure>
<figure><img src="fig_total_end.png" alt="Grouped bar chart of the time to the fixed point for four methods on eight cases">
<figcaption><b>Figure {nf + 1}.</b> Time of the iterations to the fixed point, or of 100 iterations, init not included.</figcaption></figure>
{T[2]}
{T[3]}
<p>Without init, Popcorn with delta V has the lowest iteration time on MNIST and CIFAR-10 (large $d$), and the two
delta-V methods are near each other on acoustic and synthetic. With init, PopcornX with delta V is the fastest method in
all {n_cases} cases, because Popcorn's kernel matrix computation is now the largest part of its time. Popcorn also needs
$4n^2$ bytes for $K$; PopcornX with delta V does not.</p>

<h3>4.4 Cost model</h3>
<figure><img src="fig_model.png" alt="Log-log scatter plot of the delta iteration time ratio against the moved fraction">
<figcaption><b>Figure {nf + 2}.</b> Time of a delta iteration divided by the time of the full iteration of the unchanged
code at the same iteration number, against $m/n$ before the iteration. All cases, all delta iterations with $m &gt; 0$.
Lines: the models of Section 2.4.</figcaption></figure>
<p>At large $m/n$ the PopcornX ratios are near their model and the Popcorn ratios are below theirs. At small $m/n$ the
fixed costs dominate and the ratio stops to decrease, at 0.5% to 5% of a full iteration. Points above the horizontal line
would be delta iterations slower than a full iteration; there are none, so the thresholds do not cause a slowdown in
these cases.</p>

<h3>4.5 Control: new code with full products</h3>
{T[5]}
<p>The new code path with a full product in every iteration is within {max(pop_ctl):.1f}% (Popcorn) and
{max(fl_ctl):.1f}% (PopcornX) of the unchanged code. Thus the
speedups come from the delta products and not from other differences of the new code (for example the buffers that are
allocated one time).</p>

<h2>5. Accuracy and validation</h2>
{T[9]}
{T[6]}
{T[7]}
<p>On the 5000-point subsets Popcorn with delta V gives the labels of the exact float64 iteration (as the unchanged
Popcorn). PopcornX with delta V gives the same labels as the PopcornX control with full products in the two subsets;
on the acoustic subset all PopcornX variants, the unchanged code included, differ from the float64 labels in 4% to 6%
of the points (TF32 inputs), with a lower objective. On the full datasets the label sequences of the methods separate after some
iterations in several cases, because the arithmetic is different and near-tie points go to different clusters. This also
occurs between the unchanged code and the full-product control, and between Popcorn and PopcornX, with no delta
update. The float64 objectives after 100 iterations differ by a relative {max_rel:.0e} or less between all variants, with
the two signs. There is no sign that delta V gives a worse objective.</p>
{T[8]}
<p>$F$ is updated in FP32 and its rounding errors accumulate. After 100 iterations the largest error is a relative
{max_drift:.0e} of the largest value of $F$. A refresh every 10 updates gives objectives in the same range (Table 6) and
costs full products.</p>

<h2>6. Stacked runs</h2>
<h3>6.1 Method</h3>
<p>For $s$ stacked runs [2] the 0/1 indicator $V$ has one row per cluster of each run ($R = \\sum_r k_r$ rows), and one
product gives $F = K V^T$ ($n \\times R$) for all runs. The rows of different runs are independent, so the update applies
to each run: with $m_r$ moved points in run $r$, $\\Delta V$ has $2M$ nonzeros, $M = \\sum_r m_r$ moved
(run, point) pairs. The stacked driver already uses the 0/1 indicator and normalizes after the product. The delta mode
(<code>StackedOptions::delta</code>) keeps $F$ and the labels that it holds, makes the list of the moved pairs with CUB
(select, radix sort by row of $V$), and adds the update. A run that has stopped has no pairs.</p>
<ul>
<li><b>Popcorn.</b> Two SpMM calls with $\\beta = 1$: the $+1$ entries ($\\alpha = 1$) and the $-1$ entries
($\\alpha = -1$), each a CSR matrix with $M$ nonzeros. Used if $M \\le 0.5\\,a\\,n$ for $a$ active runs (the update then has
at most as many nonzeros as $V$).</li>
<li><b>PopcornX.</b> The moved pairs are sorted by row of $V$, their points are copied to a compact array, and the
cross mode of the fused kernel (unchanged) adds $K(\\cdot, p)$ to column "row of the pair" of $F$; the rows of $V$ take
the place of the clusters. Two passes, $+1$ and $-1$. The $K$ columns are not shared between the runs: a point that
moved in two runs is computed two times. Table 10 shows that little is lost: after the first iterations the runs move
different points. The update is used if $M$ is at most $n/4$ pairs times the cost estimate of the last full pass in
single-run passes (the existing estimate from the feature count and the window count), and at most $n$ pairs (size of
the point buffer).</li>
<li><b>Cluster matching.</b> Without delta V the driver renumbers the clusters of each run in every iteration to match a
reference run. Renumbering changes the rows of all points, so in delta mode it is done only before the first iteration.
The first full passes of PopcornX in delta mode are about 10% slower for this reason (Figure {nf + 5}).</li>
<li>The tree encoding [3] is not combined with the update: in delta mode it applies only to full products, and it was
off in these runs.</li>
</ul>

<h3>6.2 Setup</h3>
<p>$s = 10$ runs from 10 starts (nearest of $k$ random points, the same for all methods), 100 iterations, convergence test
off (no run leaves $V$), 3 repetitions in turn, per-iteration medians. Four methods for each of Popcorn and PopcornX:
stacked (existing code), stacked with delta V, 10 separate single fits (existing code), and 10 separate single fits with
delta V (Section 2). For the separate methods the per-iteration times of the 10 fits are added; init is not included in
any number (a shared kernel matrix would be built one time). The first iteration of each separate fit includes its
buffer allocations. With the convergence test off, a run that reaches its fixed point before the others continues to cost
a full share of the product in the methods without delta V, which favours delta V in the "to the end" columns of
Table 12. The 20-iteration columns are less affected: in Table 2 the single runs of these cases reach no fixed point
before iteration 73 (the other 9 starts were not checked).</p>

<h3>6.3 Results</h3>
{fig_stacked}
{T[12]}
<p>With stacked runs, delta V makes the iterations {srng("popcorn", "d20")} (Popcorn) and {srng("flash", "d20")}
(PopcornX) faster in the first 20 iterations, and {srng("popcorn", "dend")} and {srng("flash", "dend")} faster to the end.
The second comparison is stacked delta V against 10 separate delta-V runs (a value above 1: stacked is faster): to the end
it is {srng("popcorn", "send", 2)} for Popcorn and {srng("flash", "send", 2)} for PopcornX; without delta V, stacking was
{srng0("popcorn")} and {srng0("flash")} faster than separate runs in the same runs. Thus with delta V the gain of
stacking is smaller in most cases, and for Popcorn at k = 100 there is none (0.91x to 1.02x). It stays largest at
k = 10 and for PopcornX at large $d$. Stacking saves work because all runs share one read of $K$ (Popcorn) or one computation of each $K$
tile (PopcornX). The update uses only the $K$ columns of the moved pairs, and different runs move different points, so
there is little to share; what stays shared are the full products of the first iterations.</p>
{T[13]}
{T[14]}
<p>The objectives of single runs differ by a relative {st_max_rel:.0e} or less between the four methods of one
algorithm, with the two signs, as for single runs (Section 5). PopcornX stacked with delta V gives the same objectives as
PopcornX stacked without it in most cases, because the two use the same rounded kernel values and exact $\\pm 1$ factors.</p>

<h3>6.4 Counts</h3>
{T[10]}
<p>Table 10 has counts from 10 single runs (made before the implementation). Column 3 is the fraction of the nonzeros of
the stacked $V$ that the Popcorn update needs. Column 5 shows how much a PopcornX pass that shares the $K$ columns
between the runs (the union $U$ of the moved points) could save over the implemented pass: it is near 1 after about 10
iterations, when the runs move different points.</p>

<h2>7. Block skipping without compaction</h2>
{T[11]}
<p>If the moved points stay in their places in the sorted point array, a $K$ tile can be skipped only when its
128-point column block has no moved point. The moved points are spread over the array: with 1% moved points most blocks
still have one. With the symmetric kernel a tile serves two blocks and can be skipped only if the two have no moved point.
The compacted form of Section 2.3 needs fewer tiles in all rows of Table 11 with fewer than 25% moved points.</p>

<h2>8. Limitations</h2>
<ul>
<li>One GPU model, one kernel (gaussian), four datasets with n from 50,000 to 100,000, one start per case, 3 repetitions.
Popcorn cannot run much larger n on this GPU. PopcornX with delta V was not run at larger n.</li>
<li>The gain depends on the start and on the iteration count. The starts here (nearest of $k$ random points) move
{100 * min(first_frac):.0f}% to {100 * max(first_frac):.0f}% of the points in the first iteration. Other starts (for
example the library default, point $i$ in cluster $i \bmod k$) were not measured and can move more points for more iterations.</li>
<li>PopcornX computes each needed kernel value two times in a delta update. A cross kernel that applies $+1$ and $-1$ to one
tile (the stacked kernel variant has the needed window lists) can remove up to half of that work. Not implemented.</li>
<li>PopcornX FP16 inputs were not run with delta V. The code path is the same, but it is not tested.</li>
<li>The thresholds (0.5 and 0.25) come from the cost models and were not tuned per dataset. Figure {nf + 2} shows whether delta
iterations near the threshold are slower than full iterations.</li>
<li>The unchanged Popcorn code allocates and frees two cuSPARSE buffers in each iteration; the new code keeps one buffer.
The control in Table 5 includes this difference.</li>
<li>The error of $F$ grows with the number of updates. Runs with many more than 100 iterations were not checked;
the refresh option bounds the error at the cost of full products.</li>
<li>The unchanged PopcornX path rounds $1/|c|$ to TF32 in its fused kernel. The delta-V path applies $1/|c|$ in FP32
after the product, so the two PopcornX variants differ in more than the update.</li>
<li>Stacked runs: the "to the end" numbers have the convergence test off (Section 6.2). The stacked driver has fixed
costs per iteration (argmin in double over $n \\times R$ values, statistics, bookkeeping) that are larger than the sum of
the fixed costs of 10 single runs in some cases; they were not profiled or reduced. The PopcornX limit for the update
uses a cost estimate that was fitted on this GPU model.</li>
<li>Delta V is implemented for <code>fit</code> from points: single runs, and stacked runs with a dense kernel matrix
(Popcorn) or PopcornX. It is not connected to precomputed kernels, sparse points or sparse affinities (those stacked
runs use full products), or lists of k (the code path is the same, not tested). Normalized cut with stacked delta V
uses the same driver code and was not tested. The code is not committed.</li>
</ul>

<h2>9. Reproduction</h2>
<p>Code: <code>src/kmeans_delta.cu</code> (Popcorn), <code>FlashKmeans::run_delta</code> in <code>src/flash/flash_kmeans.cu</code>
(PopcornX), stacked runs: <code>src/stacked.cu</code> (delta mode), <code>sums_stacked_delta</code> in <code>src/ncut.cu</code>,
<code>FlashKmeans::stacked_delta</code>; options <code>delta*</code> in <code>src/popcorn_api.hpp</code>, Python argument <code>delta=dict(enabled=True, ...)</code>
of <code>_popcorn.fit</code>. Scripts: <code>experiments/delta_v/</code>.</p>
<pre>
# build (Perlmutter: module load cudatoolkit/12.9; unset NVCC_PREPEND_FLAGS; CXX=g++-13 CUDAHOSTCXX=g++-13)
cmake -S . -B $SCRATCH/popcorn-build/deltav_py -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=80 \\
      -DCMAKE_PREFIX_PATH=$SCRATCH/conda/popcorn -DPOPCORN_BUILD_PYTHON=ON
cmake --build $SCRATCH/popcorn-build/deltav_py -j 16

# all runs, one GPU job step (Tables 2 to 11, Figures 1 to {nf + 2})
cd experiments/delta_v
OUT=$SCRATCH/popcorn-bench/deltav/final
srun -n 1 -c 32 -G 1 ./run_all.sh &gt; $OUT/run_all.log

# stacked runs with delta V (Tables 12 to 14, Figures {nf + 3} to {nf + 5})
OUT2=$SCRATCH/popcorn-bench/deltav/stacked_final
OUT=$OUT2 srun -n 1 -c 32 -G 1 ./run_stacked.sh &gt; $OUT2/run_stacked.log

# single parts
python bench_delta.py mnist -k 100 --iters 100 --reps 3 --json out.json   # Tables 2 to 8, Figures 1 to {nf + 2}
python check_ref.py mnist -k 10 --n 5000 --iters 30                       # Table 9
python stacked_check.py mnist -k 100 -s 10 --iters 100 --json st.json     # Tables 10, 11
python bench_stacked_delta.py mnist -k 100 -s 10 --iters 100 --reps 3 --json sb.json   # Tables 12, 13
python check_stacked.py mnist -k 10 -s 4 --n 5000 --iters 30              # Table 14

# this page (matplotlib: $SCRATCH/conda/topstrat/bin/python)
python make_report.py $OUT $OUT/report $OUT2
</pre>

<h2>References</h2>
<ol class="refs">
<li>J. Bellavita et al., Popcorn: Accelerating Kernel K-means on GPUs through Sparse Linear Algebra, PPoPP 2025.</li>
<li>Stacked kernel k-means runs in Popcorn and FlashKKM, working note, 2026-10-02,
<a href="https://claude.ai/artifact/5fyzdxMMFX5sGWaCm86h8E">claude.ai/artifact/5fyzdxMMFX5sGWaCm86h8E</a>.</li>
<li>Tree encoding of the stacked indicator, working note, 2026-10-02,
<a href="https://claude.ai/artifact/Nf6yAHvjSN3jgCEk9edXSA">claude.ai/artifact/Nf6yAHvjSN3jgCEk9edXSA</a>.</li>
<li>NVIDIA cuSPARSE documentation, <code>cusparseSpMM</code>; NVIDIA CUTLASS 3.x (CuTe).</li>
</ol>
</main>
</body>
</html>
"""
open(os.path.join(OUT, "index.html"), "w").write(html)
print("wrote", os.path.join(OUT, "index.html"))
