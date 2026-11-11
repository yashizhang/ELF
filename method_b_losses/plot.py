"""One standalone measured GenPPL/entropy/repetition figure per sampler."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from guidance_sweep.plot import separate_labels
from pa_fluency.plot import read, save
ARMS = tuple(read(Path(__file__).with_name("study.json"))["arms"])

COLORS = dict(zip(ARMS, ("#3174a1", "#222222", "#ce6b24", "#43855b", "#9467bd")))


def generation(directory, sampler):
    rows, aggregates = read(directory / "per_seed.json"), read(directory / "aggregate.json")
    assert set(r["arm"] for r in rows) == set(ARMS)
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    labels = []
    for ax, metric, title, scale in zip(axes, ("gen_ppl", "repeated_4gram_fraction"),
        ("GenPPL (lower)", "Repeated 4-grams, % (lower)"), (1, 100)):
        for arm in ARMS:
            screened = [r for r in rows if r["arm"] == arm and r["sampler"] == sampler and r["stage"] != "confirmation"]
            for row in screened:
                if row["entropy"] is not None and row[metric] is not None:
                    ax.scatter(row["entropy"], row[metric] * scale,
                        marker="^" if row["outside_trained_range"] else "o", facecolors="none",
                        edgecolors=COLORS[arm], s=28, alpha=.55)
            for row in aggregates:
                if row["arm"] != arm or row["sampler"] != sampler or row["stage"] != "confirmation":
                    continue
                x, y = row["entropy"], row[metric]
                assert row["seeds"] == [20, 21, 22]
                if x["mean"] is None or y["mean"] is None:
                    continue
                ax.errorbar(x["mean"], scale * y["mean"], xerr=x["sample_sd"], yerr=scale * y["sample_sd"],
                    fmt="*" if row["sc_cfg"] == 3 else "D", color=COLORS[arm], capsize=3,
                    markersize=10 if row["sc_cfg"] == 3 else 5, lw=1)
                if metric == "gen_ppl":
                    labels.append(ax.annotate(f"{row['sc_cfg']:g}", (x["mean"], y["mean"]),
                        xytext=(5, 5), textcoords="offset points", fontsize=8, color=COLORS[arm],
                        arrowprops={"arrowstyle": "-", "color": COLORS[arm], "lw": .5}))
        ax.axvspan(5.10, 5.20, color="#d3c18d", alpha=.18)
        ax.set_xlabel("Mean per-output entropy (post-cap GPT-2 tokens)")
        ax.set_ylabel(title)
        ax.grid(alpha=.2)
        ax.margins(x=.15, y=.2)
    axes[0].set_yscale("log")
    axes[1].set_ylim(bottom=0)
    legend = [Line2D([], [], color=COLORS[a], marker="o", linestyle="none", label=a) for a in ARMS]
    legend.extend([Line2D([], [], color="gray", marker="o", markerfacecolor="none", linestyle="none", label="Screen/refinement n=250"),
        Line2D([], [], color="gray", marker="D", linestyle="none", label="Confirmed mean ± SD, 3 seeds × 1,000"),
        Line2D([], [], color="gray", marker="*", markersize=10, linestyle="none", label="Matched SC=3")])
    fig.legend(handles=legend, loc="lower center", bbox_to_anchor=(.5, .045), ncol=4, frameon=False, fontsize=9)
    sampler_title = "32 SDE steps, gamma 1.5" if sampler == "primary" else "64 SDE steps, gamma 1.0"
    fig.suptitle(f"Fixed Method B · five fluency losses · {sampler_title}")
    fig.text(.5, .01, "Labels: frozen confirmed SC values. Triangles: bounded extrapolation. Bars describe inference-seed variation, not training-seed uncertainty.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .15, 1, .95))
    separate_labels(fig, labels)
    save(fig, directory, f"generation-{sampler}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", default="/home/toolkit/ELF/artifacts/method_b_five_losses/report/tables")
    directory = Path(parser.parse_args().directory)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "svg.fonttype": "none"})
    for sampler in ("primary", "secondary"):
        generation(directory, sampler)
