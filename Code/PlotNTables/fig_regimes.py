import argparse

import matplotlib.pyplot as plt

from common import (ARCHS, ESTIMATORS, EST_LABEL, FIG_DIR, FIG_W, REGIMES, SCALE,
                    load_summary, method_name, save_fig, select, settings, setup_style)


def build(df, mode, arch):
    cols = settings(mode)
    fig, axes = plt.subplots(len(ESTIMATORS), len(cols), figsize=(FIG_W, 3.4),
                             sharey=True, sharex=True, squeeze=False)
    for r, est in enumerate(ESTIMATORS):
        for c, (ds, u, title) in enumerate(cols):
            ax = axes[r, c]
            panel = select(df, dataset=ds, arch=arch, is_untar=u)
            for reg, st in REGIMES.items():
                d = panel[panel.method == method_name(reg, est)].sort_values("epsilon")
                if d.empty:
                    continue
                y, s = d.asr_mean * SCALE, d.asr_std * SCALE
                ax.plot(d.epsilon, y, color=st["color"], marker=st["marker"],
                        ls=":" if reg == "cap" else "-", label=st["plot"], markevery=2)
                ax.fill_between(d.epsilon, y - s, y + s, color=st["color"], alpha=.15, lw=0)
            ax.set_ylim(-2, 102)
            if r == 0:
                ax.set_title(title)
            if r == len(ESTIMATORS) - 1:
                ax.set_xlabel(r"$\varepsilon$")
        axes[r, 0].set_ylabel(f"{EST_LABEL[est]}\nASR (%)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=len(REGIMES), frameon=False,
               bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(pad=0.4, rect=(0, 0, 1, 1 - 0.25 / fig.get_figheight()))
    return fig


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["binary", "multi", "both"], default="both")
    p.add_argument("--arch", nargs="+", choices=ARCHS, default=["mlp"])
    a = p.parse_args()
    setup_style()
    for mode in (["binary", "multi"] if a.mode == "both" else [a.mode]):
        df = load_summary(mode)
        for arch in a.arch:
            save_fig(build(df, mode, arch), FIG_DIR / f"fig_regimes_{mode}_{arch}.pdf")


if __name__ == "__main__":
    main()
