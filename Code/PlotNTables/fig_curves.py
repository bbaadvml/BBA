import argparse

import numpy as np
import matplotlib.pyplot as plt

from common import (ARCHS, DATASETS, EPS_MAIN, ESTIMATORS, EST_LABEL, FIG_DIR, FIG_W,
                    METRICS, REGIMES, load_logs, log_curve, method_name, save_fig,
                    setup_style)


def build(logs, arch, eps, key):
    dss = DATASETS["binary"]
    fig, axes = plt.subplots(len(ESTIMATORS), len(dss), figsize=(FIG_W, 3.4),
                             sharey=True, sharex=True, squeeze=False)
    found = 0
    for r, est in enumerate(ESTIMATORS):
        for c, ds in enumerate(dss):
            ax = axes[r, c]
            for reg, st in REGIMES.items():
                curve = log_curve(logs, ds, arch, method_name(reg, est), eps, key)
                if curve is None:
                    continue
                found += 1
                y, s = curve
                xs = np.arange(len(y)) - 1
                ax.plot(xs, y, color=st["color"], marker=st["marker"],
                        ls=":" if reg == "cap" else "-", label=st["plot"],
                        markevery=max(len(y) // 6, 1))
                ax.fill_between(xs, y - s, y + s, color=st["color"], alpha=.15, lw=0)
            ax.set_ylim(-2, 102)
            if r == 0:
                ax.set_title(ds)
            if r == len(ESTIMATORS) - 1:
                ax.set_xlabel("Iteration")
        axes[r, 0].set_ylabel(f"{EST_LABEL[est]}\nASR (%)")
    if found == 0:
        plt.close(fig)
        raise SystemExit(f"No curves for arch={arch}, eps={eps}, key={key}. "
                         f"Check that method_logs.json has keys '<dataset>_{arch}_<method>'.")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=len(REGIMES), frameon=False,
               bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(pad=0.4, rect=(0, 0, 1, 0.93))
    return fig


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--eps", type=float, default=0.15)
    p.add_argument("--arch", nargs="+", choices=ARCHS, default=["mlp"])
    p.add_argument("--logs", default=None, help="override method_logs.json")
    a = p.parse_args()
    setup_style()
    logs = load_logs(a.logs)
    for arch in a.arch:
        save_fig(build(logs, arch, a.eps, METRICS["asr"]["log_key"]),
                 FIG_DIR / f"fig_curves_{arch}_eps{a.eps:g}.pdf")


if __name__ == "__main__":
    main()
