import argparse

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from common import (ARCHS, DATASETS, ESTIMATORS, FIG_DIR, FIG_W, REGIMES, SCALE,
                    load_summary, method_name, save_fig, select, setup_style)

GREY = "#8a8a86"


def build(df, datasets, arch, est):
    regs = list(REGIMES)
    fig, axes = plt.subplots(len(datasets), len(regs), figsize=(FIG_W, 1.6 * len(datasets) + 0.3),
                             sharex=True, sharey=True, squeeze=False)
    for i, ds in enumerate(datasets):
        for j, r in enumerate(regs):
            ax = axes[i, j]
            d = select(df, dataset=ds, arch=arch, method=method_name(r, est)).sort_values("epsilon")
            if d.empty:
                continue
            e = d.epsilon
            mclf, feas, asr = (d[c] * SCALE for c in ("is_mclf_mean", "is_feas_mean", "asr_mean"))
            ax.plot(e, mclf, color=GREY, lw=1.0, ls="--", zorder=2)
            ax.plot(e, feas, color=GREY, lw=1.0, ls=":", zorder=2)
            ax.fill_between(e, asr, mclf.combine(feas, min), color=REGIMES[r]["color"],
                            alpha=.12, lw=0, zorder=1)
            ax.plot(e, asr, color=REGIMES[r]["color"], lw=2.2, zorder=3)
            ax.set_ylim(-2, 102)
            if i == 0:
                ax.set_title(REGIMES[r]["plot"], fontsize=7.5)
            if i == len(datasets) - 1:
                ax.set_xlabel(r"$\varepsilon$")
        axes[i, 0].set_ylabel(f"{ds}\nrate (%)")
    handles = [Line2D([], [], color="#3a3a38", lw=2.2, label="ASR"),
               Line2D([], [], color=GREY, lw=1.0, ls="--", label="MCR"),
               Line2D([], [], color=GREY, lw=1.0, ls=":", label="FR")]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(pad=0.4, rect=(0, 0, 1, 1 - 0.25 / fig.get_figheight()))
    return fig


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", nargs="+", choices=DATASETS["binary"],
                   default=["IDS", "IoMT", "LCLD", "SWaT"])
    p.add_argument("--arch", choices=ARCHS, default="mlp")
    p.add_argument("--estimator", choices=ESTIMATORS, default="bandit")
    a = p.parse_args()
    setup_style()
    df = load_summary("binary")
    name = "_".join(a.datasets)
    save_fig(build(df, a.datasets, a.arch, a.estimator),
             FIG_DIR / f"fig_tradeoff_{name}_{a.arch}_{a.estimator}.pdf")


if __name__ == "__main__":
    main()
