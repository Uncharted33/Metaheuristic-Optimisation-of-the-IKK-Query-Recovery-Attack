import shutil
from statistics import mean, stdev
import os, json
from collections import defaultdict
import matplotlib.pyplot as plt
import numpy as np

def load_grouped_scores(folder, param_name, *, runinfo_key="experimental_info", score_key="score"):
    """
    folder: directory with JSON files
    param_name: parameter to group by, e.g. "MU"
    runinfo_key: key that holds dict of run parameters
    score_key: key that holds the run score
    """
    groups = defaultdict(list)

    for fn in os.listdir(folder):
        path = os.path.join(folder, fn)
        if not os.path.isfile(path):
            continue

        try:
            with open(path, "r", encoding="utf-8") as f:
                d = json.load(f)
        except json.JSONDecodeError as e:
            print(f"Error reading {path}: {e}")

        runinfo = d.get(runinfo_key, {})
        g = runinfo.get(param_name, None)
        s = d.get(score_key, None)

        if s is None:
            continue
        if not isinstance(s, (int, float)):
            continue
        if g is None:
            groups[0].append(float(s))
        else:
            groups[g].append(float(s))

    return groups

def pretty_boxplot_minmax(groups, *, title=None, ylabel="score", xlabel="K", xvalue="Selection Pressure", line_color="black", line_width=1.2, box_alpha=0.55):
    keys = sorted(groups.keys(), key=lambda x: (isinstance(x, str), x))
    data = [np.asarray(groups[k], dtype=float) for k in keys]

    fig, ax = plt.subplots(figsize=(10, 5))

    bp = ax.boxplot(
        data,
        labels=[f"${xvalue} = ${str(k)}" for k in keys],
        patch_artist=True,
        showfliers=False,
        whis=(0, 100),  # min/max whiskers
        boxprops=dict(edgecolor=line_color, linewidth=line_width),
        medianprops=dict(color=line_color, linewidth=line_width + 0.4),
        whiskerprops=dict(color=line_color, linewidth=line_width),
        capprops=dict(color=line_color, linewidth=line_width),
        flierprops=dict(markeredgecolor=line_color, markerfacecolor=line_color),
    )

    # Color fills (boxes) but keep linework consistent
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    palette = (colors * ((len(keys) // len(colors)) + 1))[:len(keys)]
    for box, c in zip(bp["boxes"], palette):
        box.set_facecolor(c)
        box.set_alpha(box_alpha)

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)

    ax.grid(True, axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig("<LOCAL_PATH>", bbox_inches="tight")
    plt.show()

def load_grouped_series(folder, param_name, *, runinfo_key="experimental_info", series_key="diversity_over_time"):
    groups = defaultdict(list)

    for fn in os.listdir(folder):
        path = os.path.join(folder, fn)
        if not os.path.isfile(path):
            continue

        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)

        runinfo = d.get(runinfo_key, {})
        g = runinfo.get(param_name, None)
        if g is None:
            g = 0  # treat missing as 0

        series = d.get(series_key, None)
        if not isinstance(series, list) or len(series) == 0:
            continue

        cleaned = [float(v) for v in series if isinstance(v, (int, float))]
        if cleaned:
            groups[g].append(cleaned[1:])

    return groups

def plot_grouped_time_series(groups, *, step=50, title=None, ylabel="diversity",
                             show_std_band=True, line_color="black", line_width=1.2):
    """
    groups: dict[group_value] -> list of runs, each run is list[float]
    step: measurement interval (e.g., every 50 generations)
    """
    if not groups:
        print("No data to plot.")
        return

    # Sort keys (numeric first, then strings)
    keys = sorted(groups.keys(), key=lambda x: (isinstance(x, str), x))

    fig, ax = plt.subplots(figsize=(11, 5))

    # Color per group (lines), but keep axes/labels clean
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    palette = (colors * ((len(keys) // len(colors)) + 1))[:len(keys)]

    for k, c in zip(keys, palette):
        runs = groups[k]
        # Align lengths: truncate to min length across runs in the group
        min_len = min(len(r) for r in runs)
        A = np.array([r[:min_len] for r in runs], dtype=float)  # (R, T)

        x = np.arange(min_len) * step
        m = np.nanmean(A, axis=0)
        s = np.nanstd(A, axis=0, ddof=1) if A.shape[0] > 1 else np.zeros_like(m)

        # mean line
        ax.plot(x, m, color=c, linewidth=2.0, label=f"{k}")

        # std band (optional)
        if show_std_band and A.shape[0] > 1:
            ax.fill_between(x, m - s, m + s, color=c, alpha=0.18, linewidth=0)

    # Consistent “clean black” framing like your boxplots
    for spine in ax.spines.values():
        spine.set_color(line_color)
        spine.set_linewidth(line_width)
    ax.tick_params(colors=line_color, width=line_width)
    ax.yaxis.label.set_color(line_color)
    ax.xaxis.label.set_color(line_color)
    if title:
        ax.set_title(title, color=line_color)

    ax.set_xlabel(f"generation (step={step})")
    ax.set_ylabel(ylabel)
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(frameon=False, ncol=2)
    plt.tight_layout()
    plt.savefig("<LOCAL_PATH>", bbox_inches="tight")
    plt.show()

def load_mu_lam_metric(folder, *, runinfo_key="experimental_info", mu_key="MUTATION_RATE", lam_key="CROSSOVER_RATE", metric_key="score"):
    """
    Returns dict[(mu, lam)] -> list of metric values across runs.
    """
    cells = defaultdict(list)

    for fn in os.listdir(folder):
        path = os.path.join(folder, fn)
        if not os.path.isfile(path):
            continue

        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)

        exp = d.get(runinfo_key, {})
        mu = exp.get(mu_key, None)
        lam = exp.get(lam_key, None)
        val = d.get(metric_key, None)

        if mu is None or lam is None:
            continue
        if not isinstance(val, (int, float)):
            continue

        cells[(float(mu), float(lam))].append(float(val))

    return cells


def plot_mu_lam_heatmap(cells, *, title="Mean accuracy by (m_rate, c_rate)", cmap="viridis",
                        annotate=True, save_pdf=None):
    """
    cells: dict[(mu, lam)] -> list[float]
    """
    if not cells:
        raise ValueError("No data in cells.")

    mus = sorted({mu for (mu, lam) in cells.keys()})
    lams = sorted({lam for (mu, lam) in cells.keys()})

    mu_to_i = {mu: i for i, mu in enumerate(mus)}
    lam_to_j = {lam: j for j, lam in enumerate(lams)}

    # grid of means (NaN for missing)
    Z = np.full((len(mus), len(lams)), np.nan, dtype=float)
    S = np.full_like(Z, np.nan)  # optional std

    for (mu, lam), vals in cells.items():
        i = mu_to_i[mu]
        j = lam_to_j[lam]
        Z[i, j] = np.mean(vals)
        S[i, j] = np.std(vals, ddof=1) if len(vals) > 1 else 0.0

    # mask missing cells
    Zm = np.ma.masked_invalid(Z)

    fig, ax = plt.subplots(figsize=(10, 5.5))
    im = ax.imshow(Zm, aspect="auto", interpolation="nearest", cmap=cmap)

    ax.set_title(title)
    ax.set_xlabel("m_rate")
    ax.set_ylabel("c_rate")

    ax.set_xticks(np.arange(len(lams)))
    ax.set_xticklabels([str(x) for x in lams])
    ax.set_yticks(np.arange(len(mus)))
    ax.set_yticklabels([str(x) for x in mus])

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("mean accuracy")

    # optional: annotate each cell with mean (and optionally std)
    if annotate:
        for i in range(len(mus)):
            for j in range(len(lams)):
                if np.isfinite(Z[i, j]):
                    ax.text(j, i, f"{Z[i,j]:.3f}", ha="center", va="center")

    # cleaner frame (consistent black lines)
    for spine in ax.spines.values():
        spine.set_color("black")
        spine.set_linewidth(1.0)

    plt.tight_layout()

    if save_pdf:
        plt.savefig(save_pdf, format="pdf", bbox_inches="tight")  # best for LaTeX
    plt.show()

    return Z, S, mus, lams

def filter_runs_by_experimental_info(
    src_folder: str,
    dst_folder: str,
    param_name_1: str,
    target_value_1,
    param_name_2: str | None = None,
    target_value_2=None,
    *,
    runinfo_key: str = "experimental_info",
    missing_value=None,     # e.g. 0 if you want None -> 0
    move: bool = False,     # False = copy, True = move
    overwrite: bool = False,
):
    """
    Copy/move all run files from src_folder to dst_folder where:

      d[runinfo_key][param_name_1] == target_value_1

    and, if provided also:

      d[runinfo_key][param_name_2] == target_value_2
    """
    os.makedirs(dst_folder, exist_ok=True)

    matched = 0
    total = 0
    errors = 0

    for fn in os.listdir(src_folder):
        src_path = os.path.join(src_folder, fn)
        if not os.path.isfile(src_path):
            continue
        total += 1

        try:
            with open(src_path, "r", encoding="utf-8") as f:
                d = json.load(f)
        except Exception as e:
            errors += 1
            print(f"[LOAD ERROR] {fn}: {e!r}")
            continue

        exp = d.get(runinfo_key, {})

        val_1 = exp.get(param_name_1, None)
        if val_1 is None and missing_value is not None:
            val_1 = missing_value

        if val_1 != target_value_1:
            continue

        if param_name_2 is not None:
            val_2 = exp.get(param_name_2, None)
            if val_2 is None and missing_value is not None:
                val_2 = missing_value

            if val_2 != target_value_2:
                continue

        dst_path = os.path.join(dst_folder, fn)
        if os.path.exists(dst_path) and not overwrite:
            base, ext = os.path.splitext(fn)
            dst_path = os.path.join(dst_folder, f"{base}__dup{ext}")

        if move:
            shutil.move(src_path, dst_path)
        else:
            shutil.copy2(src_path, dst_path)

        matched += 1

    print(f"Done. matched={matched}/{total}, errors={errors}")

def main():
    folder = "<LOCAL_PATH>"
    param = "POP_SIZE"  # group by this parameter

    groups = load_grouped_scores(folder, param_name=param, runinfo_key="experimental_info", score_key="score")
    pretty_boxplot_minmax(groups, title="Accuracy with different population size (GA)", ylabel="Accuracy", xlabel="Crossover Rate", xvalue="pop_{size}")

    groups = load_grouped_series(folder, param_name=param, series_key="global_diversity")
    plot_grouped_time_series(groups, step=50, title="Diversity over time grouped by population size (GA)", ylabel="Mean Diversity")

    # cells = load_mu_lam_metric(folder, metric_key="score")
    # plot_mu_lam_heatmap(cells, title="Mean accuracy by (m_rate,c_rate)", annotate=True, save_pdf="<LOCAL_PATH>")

    # filter_runs_by_experimental_info(
    #     src_folder="<LOCAL_PATH>",
    #     dst_folder="<LOCAL_PATH>",
    #     param_name_1="CROSSOVER_RATE",
    #     target_value_1=0.4,
    #     param_name_2="MUTATION_RATE",
    #     target_value_2=0.2
    # )

if __name__ == "__main__":
    main()
