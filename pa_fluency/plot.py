"""Standalone figures from audited tables, including explicitly partial results."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from guidance_sweep.plot import separate_labels


COLORS = {"PA-R": "#3174a1", "PA-SG": "#ce6b24", "PA-E2E": "#43855b",
          "C": "#7969a1", "D": "#ab5065", "A_measured_local": "#555555"}


def read(path):
    return json.loads(path.read_text())


def save(fig, directory, name):
    for extension in ("png", "svg", "pdf"):
        target = directory / f"{name}.{extension}"
        fig.savefig(target, dpi=180)
        if extension == "svg":
            target.write_text("\n".join(line.rstrip() for line in target.read_text().splitlines()) + "\n")
    plt.close(fig)


def infilling(directory, partial):
    rows = read(directory / "infilling.json")
    for length in sorted({r["source_token_length"] for r in rows}):
        fig, axes = plt.subplots(2, 2, figsize=(10, 7))
        for ax, metric, label in zip(axes.flat,
            ("noisy_ce", "hinge_cost", "masked_token_recovery", "raw_state_rms"),
            ("Noisy span CE (nats / target token)", "Mean Medium NLL hinge (nats / token)",
             "Exact masked-token recovery", "Raw encoder-state RMS")):
            for arm in ("PA-R", "PA-SG", "PA-E2E"):
                group = sorted([r for r in rows if r["arm"] == arm and r["sigma"] == .1
                                and r["source_token_length"] == length], key=lambda r: r["updates"])
                ax.plot([r["updates"] * 512 * 512 / 1e9 for r in group], [r[metric] for r in group],
                        "o-", color=COLORS[arm], label=arm, markersize=5)
            ax.set_xlabel("Nominal adaptation positions (billions)")
            ax.set_ylabel(label)
            ax.grid(alpha=.2)
        axes[1, 0].set_ylim(0, 1)
        axes[0, 0].legend(frameon=False)
        fig.suptitle(f"Held-out native infilling · {length} source positions · sigma 0.1" + (" · PARTIAL" if partial else ""))
        fig.text(.5, .015, "Same 64 sources across arms and milestones. Lower AR cost alone does not establish fidelity or downstream transfer.",
                 ha="center", fontsize=9)
        fig.tight_layout(rect=(0, .045, 1, .96))
        save(fig, directory, f"infilling-{length}")


def generation(directory, reference=False):
    prefix = "reference_" if reference else ""
    rows, aggregates = read(directory / f"{prefix}per_seed.json"), read(directory / f"{prefix}aggregate.json")
    arms = ("C", "D", "A_measured_local") if reference else ("PA-R", "PA-SG", "PA-E2E")
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    labels = []
    repetition_max = max(r["repeated_4gram_fraction"] for r in rows
                         if r["repeated_4gram_fraction"] is not None)
    repetition_max = max(repetition_max, *(r["repeated_4gram_fraction"]["mean"] +
        (r["repeated_4gram_fraction"]["sample_sd"] or 0) for r in aggregates
        if r["repeated_4gram_fraction"]["mean"] is not None))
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
    fig.suptitle("Historical references (separate from PA comparisons)" if reference else "PA fluency study · generation, entropy, and repetition", fontsize=14)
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
    parser.add_argument("--directory", default="pa_fluency/results")
    directory = Path(parser.parse_args().directory)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "svg.fonttype": "none"})
    infilling(directory, read(directory / "status.json")["state"] == "incomplete")
    for reference in (False, True):
        if (directory / ("reference_per_seed.json" if reference else "per_seed.json")).exists():
            generation(directory, reference)


if __name__ == "__main__":
    main()
