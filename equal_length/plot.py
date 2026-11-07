"""Export measured operating points without interpolating a frontier."""
import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from pathlib import Path
from pa_fluency.plot import read, save
from guidance_sweep.plot import separate_labels

COLORS = {"T5-11B-A": "#3174a1", "T5-11B-B": "#ce6b24", "T5-11B-C": "#43855b",
    "PA-R": "#668ba8", "PA-SG": "#ad8459", "PA-E2E": "#77987d",
    "C": "#7969a1", "D": "#ab5065", "A_measured_local": "#555555"}


def generation(directory, reference=False):
    prefix = "reference_" if reference else ""
    rows, aggregates = read(directory / f"{prefix}per_seed.json"), read(directory / f"{prefix}aggregate.json")
    arms = ("C", "D", "A_measured_local", "PA-R", "PA-SG", "PA-E2E") if reference else ("T5-11B-A", "T5-11B-B", "T5-11B-C")
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    labels = []
    # Zero sets an axis bound only; undefined measurements remain undefined.
    repetition_bounds = [0.] + [r["repeated_4gram_fraction"] for r in rows
                               if r["repeated_4gram_fraction"] is not None]
    repetition_bounds.extend(r["repeated_4gram_fraction"]["mean"] +
        (r["repeated_4gram_fraction"]["sample_sd"] or 0) for r in aggregates
        if r["repeated_4gram_fraction"]["mean"] is not None)
    repetition_max = max(repetition_bounds)
    for column, (sampler, title) in enumerate((("primary", "32 steps · gamma 1.5"), ("secondary", "64 steps · gamma 1.0"))):
        for panel, metric, ylabel in ((0, "gen_ppl", "GenPPL"), (1, "repeated_4gram_fraction", "Repeated 4-gram fraction")):
            ax = axes[panel, column]
            for arm in arms:
                screened = [r for r in rows if r["arm"] == arm and r["sampler"] == sampler and r["stage"] != "confirmation"]
                for row in screened:
                    if row["entropy"] is not None and row[metric] is not None:
                        ax.scatter(row["entropy"], row[metric], marker="^" if row["outside_trained_range"] else "o",
                                   facecolors="none", edgecolors=COLORS[arm], s=34, alpha=.6)
                for row in aggregates:
                    if row["arm"] != arm or row["sampler"] != sampler or row["stage"] != "confirmation":
                        continue
                    x, y = row["entropy"], row[metric]
                    if x["mean"] is None or y["mean"] is None:
                        continue
                    ax.errorbar(x["mean"], y["mean"], xerr=x["sample_sd"], yerr=y["sample_sd"], fmt="D",
                                color=COLORS[arm], capsize=3, markersize=6, lw=1)
                    if panel == 0:
                        labels.append(ax.annotate(f"{row['sc_cfg']:g}",
                            (x["mean"], y["mean"]), xytext=(6, 6), textcoords="offset points", fontsize=8,
                            color=COLORS[arm], arrowprops={"arrowstyle": "-", "color": COLORS[arm], "lw": .5}))
            ax.axvspan(5.1, 5.2, color="#d3c18d", alpha=.15)
            ax.set_ylabel(ylabel)
            ax.set_xlabel("Mean sample entropy (post-cap GPT-2 tokens)")
            ax.grid(alpha=.2)
            ax.margins(x=.15, y=.2)
        axes[0, column].set_title(title)
        axes[0, column].set_yscale("log")
        axes[1, column].set_ylim(0, max(.1, 1.15 * repetition_max))
    legend = [Line2D([], [], color=COLORS[a], marker="o", linestyle="none", label=a.replace("A_measured_local", "A local anchor")) for a in arms]
    legend.extend([Line2D([], [], color="gray", marker="o", markerfacecolor="none", linestyle="none", label="Screen n=250"),
                   Line2D([], [], color="gray", marker="D", linestyle="none", label="Confirmation mean ± SD, 3 seeds × 1,000")])
    fig.legend(handles=legend, loc="lower center", bbox_to_anchor=(.5, .055), ncol=3, frameon=False)
    fig.suptitle("Historical references (separate methods and runs)" if reference else "Equal-length T5-11B A/B/C · generation, entropy, repetition", fontsize=14)
    fig.text(.5, .01, "Open triangles: bounded extrapolation outside trained SC range. Labels: confirmed SC-CFG values.\n"
             "Error bars reflect inference variation only. One training seed per arm. A is one local anchor per sampler, not a frontier."
             if reference else "Open triangles: bounded extrapolation outside trained SC range. Labels: confirmed SC-CFG values.\n"
             "Error bars reflect inference variation only. One training seed per arm. All measured points remain in the tables.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .13, 1, .96))
    separate_labels(fig, labels)
    save(fig, directory, "reference-generation" if reference else "generation")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", default="equal_length/results")
    directory = Path(parser.parse_args().directory)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "svg.fonttype": "none"})
    for reference in (False, True):
        if (directory / ("reference_per_seed.json" if reference else "per_seed.json")).exists():
            generation(directory, reference)


if __name__ == "__main__":
    main()
