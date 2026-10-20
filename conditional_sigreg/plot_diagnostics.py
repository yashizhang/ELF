"""Plot retained conditional diagnostics without loading or changing models."""
import argparse
import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ARMS = ("G1", "G2", "G3")
TIMES = (.01, .05, .1, .25, .5, .75, .9, .95, .99)
MILESTONES = {0: "Initialization", 3815: "1B positions", 11445: "3B positions", 38147: "10B positions"}
COLORS = {0: "#929292", 3815: "#d07b24", 11445: "#7754aa", 38147: "#2265a8"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--table", default="conditional_sigreg/results/conditional_diagnostics.csv")
    parser.add_argument("--output-prefix", default="conditional_sigreg/results/conditional_diagnostics")
    args = parser.parse_args()
    with Path(args.table).open() as stream:
        rows = list(csv.DictReader(stream))
    updates = sorted({int(row["updates"]) for row in rows})
    assert updates and 0 in updates and set(updates) <= MILESTONES.keys()
    assert {row["arm"] for row in rows} == set(ARMS)
    assert all((int(row["parents"]), int(row["views"]), int(row["directions"])) == (64, 128, 512) for row in rows)
    assert all(math.isfinite(float(row[key])) for row in rows for key in
               ("sigreg", "gaussian_sigreg", "projected_variance", "gaussian_projected_variance"))
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "svg.fonttype": "none"})
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True, sharey="row")
    labels = {"G1": "G1 · beta 0.05 · t in [.01, .99]", "G2": "G2 · beta 0.01 · t in [.01, .99]",
              "G3": "G3 · beta 0.05 · t in [.05, .95]"}
    for column, arm in enumerate(ARMS):
        reference = None
        for update in updates:
            group = sorted([row for row in rows if row["arm"] == arm and int(row["updates"]) == update],
                           key=lambda row: float(row["t"]))
            assert tuple(float(row["t"]) for row in group) == TIMES
            current_reference = [(float(row["gaussian_sigreg"]), float(row["gaussian_projected_variance"])) for row in group]
            if reference is None:
                reference = current_reference
            assert current_reference == reference, "Reference draws changed across diagnostic milestones"
            for panel, key in zip(axes[:, column], ("sigreg", "projected_variance")):
                panel.plot(range(len(TIMES)), [float(row[key]) for row in group], color=COLORS[update],
                           marker="o", markersize=3.5, linewidth=1.8 if update == updates[-1] else 1.2,
                           label=MILESTONES[update])
        for index, panel in enumerate(axes[:, column]):
            panel.plot(range(len(TIMES)), [pair[index] for pair in reference], color="#292929", linestyle="--",
                       linewidth=1.2, label="Gaussian reference (128 views)")
            panel.grid(alpha=.2)
            panel.set_xticks(range(len(TIMES)), [f"{t:g}" for t in TIMES])
            panel.margins(y=.15)
        axes[0, column].set_title(labels[arm], fontsize=11, weight="bold")
        axes[1, column].set_xlabel("Held-out t (equally spaced labels)")
    log_rows = []
    for index, keys in enumerate((("sigreg", "gaussian_sigreg"), ("projected_variance", "gaussian_projected_variance"))):
        # A zero diagnostic remains visible; it is never discarded for plotting.
        if all(float(row[key]) > 0 for row in rows for key in keys):
            axes[index, 0].set_yscale("log")
            log_rows.append(index)
    axes[0, 0].set_ylabel("Grouped SIGReg (128-view statistic)")
    axes[1, 0].set_ylabel("Projected residual variance")
    complete = updates == list(MILESTONES)
    title = "Conditional corruption diagnostics · all fixed milestones" if complete else (
        f"Interim conditional diagnostics · through update {updates[-1]:,}")
    fig.suptitle(title, fontsize=15)
    handles, legend_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="lower center", bbox_to_anchor=(.5, .075), ncol=len(handles), frameon=False)
    scale_note = "Both vertical axes are logarithmic. " if len(log_rows) == 2 else "Nonpositive values use a linear axis. "
    fig.text(.5, .025, scale_note + "Each point averages 64 held-out parents with 128 views and 512 directions.\n"
             "Ordinary dropout remains active, including the shared clean center. The 32-view training statistic is not plotted.\n"
             "The finite-sample Gaussian reference is not zero; a low sliced statistic does not establish full conditional Gaussianity.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .14, 1, .95))
    output = Path(args.output_prefix)
    output.parent.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "svg", "pdf"):
        path = output.with_suffix("." + extension)
        fig.savefig(path, dpi=180)
        if extension == "svg":
            path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")
    plt.close(fig)


if __name__ == "__main__":
    main()
