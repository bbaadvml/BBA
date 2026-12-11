import argparse

from common import (ARCH_LABEL, COLUMNS, DATASETS, EPS_MAIN, OBJ_LABEL, REGIME_NOTE,
                    TAB_DIR, asr_row, load_summary, regime_header, select, table_env,
                    write_tex)


def build(df, mode, arch, eps):
    if mode == "binary":
        body = regime_header(["Dataset"])
        for ds in DATASETS[mode]:
            sub = select(df, dataset=ds, arch=arch, eps=eps)
            body.append(" & ".join([ds] + asr_row(sub)) + r" \\")
        cap = (rf"Attack success rate (\%, mean\,$\pm$\,std over three runs) on binary "
               rf"{ARCH_LABEL[arch]} classifiers at $\varepsilon={eps:g}$. " + REGIME_NOTE +
               r" Bold marks the best black-box attack in each row. The white-box "
               r"\textsc{CAP} is a reference and is shown in gray.")
        return table_env(body, cap, f"tab:main-binary-{arch}", "l" + "c" * len(COLUMNS))

    body = regime_header(["Dataset", "Goal"])
    blocks = [(ds, u) for ds in DATASETS[mode] for u in (1, 0)]
    for i, (ds, u) in enumerate(blocks):
        sub = select(df, dataset=ds, arch=arch, is_untar=u, eps=eps)
        left = [rf"\multirow{{2}}{{*}}{{{ds}}}" if u == 1 else "", OBJ_LABEL[u][0]]
        body.append(" & ".join(left + asr_row(sub)) + r" \\")
        if u == 0 and i < len(blocks) - 1:
            body.append(r"\midrule")
    cap = (rf"Attack success rate (\%, mean\,$\pm$\,std over three runs) on multiclass "
           rf"{ARCH_LABEL[arch]} classifiers at $\varepsilon={eps:g}$. U is untargeted from "
           r"the benign class and T is targeted from each attack class to the benign class, "
           r"averaged over class pairs. " + REGIME_NOTE +
           r" Bold marks the best black-box attack in each row. The white-box "
           r"\textsc{CAP} is a reference and is shown in gray.")
    return table_env(body, cap, f"tab:main-multi-{arch}", "ll" + "c" * len(COLUMNS))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["binary", "multi", "both"], default="both")
    p.add_argument("--arch", choices=list(ARCH_LABEL), default="mlp")
    p.add_argument("--eps", type=float, default=EPS_MAIN)
    a = p.parse_args()
    for mode in (["binary", "multi"] if a.mode == "both" else [a.mode]):
        df = load_summary(mode)
        write_tex(build(df, mode, a.arch, a.eps), TAB_DIR / f"tab_main_{mode}_{a.arch}.tex")


if __name__ == "__main__":
    main()
