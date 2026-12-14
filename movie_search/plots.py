import matplotlib.pyplot as plt
import numpy as np

BLUE = "#2357A6"
TEAL = "#008779"
ORANGE = "#CC591F"
COLORS = {"IVF": BLUE, "PQ": ORANGE, "IVF-PQ": TEAL}


def style_axis(ax, grid="x"):
    ax.set_axisbelow(True)
    ax.grid(axis=grid, color="#DFE5EB", linewidth=0.8)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=6, labelsize=9)


def plot_scores(means, metrics):
    height = max(2.4, 0.36 * len(means) + 1)
    fig, axes = plt.subplots(1, len(metrics), figsize=(11, height), sharey=True,
                             layout="constrained", squeeze=False)
    for ax, metric, color in zip(axes[0], metrics, [BLUE, TEAL, ORANGE]):
        bars = ax.barh(means.index, means[metric], color=color, height=0.62)
        ax.bar_label(bars, fmt="%.3f", padding=4, fontsize=9)
        ax.set(xlim=(0, 1.17), xticks=[0, .25, .5, .75, 1], title=metric)
        style_axis(ax)
    axes[0, 0].invert_yaxis()
    plt.show()


def plot_deltas(per_query, pairs):
    scores = per_query["nDCG@10"].unstack("system")
    fig, axes = plt.subplots(len(pairs), 1, figsize=(11, 2.6 * len(pairs) + .5),
                             sharex=True, sharey=True, squeeze=False, layout="constrained")
    for ax, (before, after) in zip(axes[:, 0], pairs):
        delta = scores[after] - scores[before]
        colors = np.where(delta > 0, TEAL, ORANGE)
        ax.bar(delta.index, delta, color=colors, width=.72)
        ax.axhline(0, color="#435268", lw=.9)
        ax.set_title(f"{before} → {after}    ·    Среднее изменение {delta.mean():+.3f}",
                     loc="left", fontsize=11)
        ax.set_ylabel("Δ nDCG@10")
        style_axis(ax, grid="y")
        ax.margins(x=.015, y=.15)
    axes[-1, 0].tick_params(axis="x", labelrotation=60)
    plt.show()


def plot_sweep(table, parameter, panels):
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.4), layout="constrained")
    data = table.sort_values(parameter)
    ticks = sorted(data[parameter].unique())
    for ax, (metric, title) in zip(axes.flat, panels):
        if metric in ("build_s", "docs_scored"):
            shared = data.drop_duplicates(parameter)
            ax.plot(shared[parameter], shared[metric], "o-", color="#53657D", lw=2)
        else:
            for mode, group in data.groupby("mode", sort=False):
                ax.plot(group[parameter], group[metric], "o-", label=mode,
                        color=COLORS[mode], lw=2, ms=5)
        ax.set_xscale("log", base=2)
        ax.set_xticks(ticks, [f"{int(x):,}".replace(",", " ") for x in ticks])
        if parameter == "train_size":
            plt.setp(ax.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")
        ax.set_title(title, fontsize=11, loc="left")
        ax.set_xlabel(parameter, fontsize=9)
        if metric in ("median_ms", "docs_scored", "build_s"):
            ax.set_ylim(bottom=0)
        style_axis(ax, grid="y")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", frameon=False, ncol=len(labels))
    plt.show()
