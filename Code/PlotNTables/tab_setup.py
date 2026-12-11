import argparse
import importlib
import sys

import numpy as np

from common import ARCH_LABEL, CODE_DIR, DATASETS, TAB_DIR, table_env, write_tex

PROJECT_DIR = CODE_DIR.parent
CLF_DIR = PROJECT_DIR / "Dataset" / "TrainResultAndLog" / "Result" / "Results"


def collect_constraints(dataset, mode):
    import torch
    if str(CODE_DIR) not in sys.path:
        sys.path.append(str(CODE_DIR))
    cls = getattr(importlib.import_module(f"Constraints.{dataset}.{dataset}"),
                  f"{dataset}Constraints")
    suffix = "" if mode == "binary" else "_Multi"
    data = PROJECT_DIR / "Dataset" / dataset / f"TVTDataset{suffix}"
    c = cls(str(data / "X_t_train.pt"), str(data / "y_t_train.pt"),
            str(CODE_DIR / "SavedVars" / f"{dataset}{suffix}"))
    X = torch.load(data / "X_t_test.pt").float()
    y = torch.load(data / "y_t_test.pt")
    Xb = X[y.flatten() == c.benign_label]
    return dict(feat=int(c.feat_count), mutable=int(c.feat_mask.sum().item()),
                h=int(c.lcons_count), g=int(c.nlcons_count),
                classes=int(getattr(c, "n_classes", 0)) or None,
                benign=int(c.benign_label),
                norm=(Xb * c.feat_mask).norm(dim=1).mean().item(),
                feas=100 * c.is_satisfy_cons(Xb).float().mean().item())


def clf_stats(dataset, mode, arch, benign):
    path = CLF_DIR / f"cm_{dataset}_{mode}_{arch}.npy"
    if not path.exists():
        return None
    cm = np.load(path).astype(float)
    recall = cm.diagonal() / cm.sum(1).clip(min=1)
    return dict(acc=100 * cm.trace() / cm.sum(), bal=100 * recall.mean(),
                ben=100 * recall[benign], n=int(cm.sum()))


def build(arch="mlp", collect=collect_constraints):
    head = ["Dataset", "Features", "Constraints", r"$\|\bm x\|_2$", "Feasibility", "Accuracy"]
    body = [" & ".join(head) + r" \\", r"\midrule"]
    for ds in DATASETS["binary"]:
        c = collect(ds, "binary")
        st = clf_stats(ds, "binary", arch, c["benign"])
        body.append(" & ".join([
            ds, rf"{c['mutable']}\,/\,{c['feat']}", rf"{c['g']}\,/\,{c['h'] + c['g']}",
            f"{c['norm']:.2f}", f"{c['feas']:.1f}", f"{st['acc']:.1f}" if st else "--",
        ]) + r" \\")
    cap = (rf"Datasets and binary {ARCH_LABEL[arch]} classifiers. Features reports "
           r"mutable\,/\,total features and Constraints reports nonlinear\,/\,total "
           r"constraints in $\bm g$. $\|\bm x\|_2$ is the mean $\ell_2$ norm of benign test samples "
           r"over the mutable features, which sets the scale of the budget $\epsilon$. "
           r"Feasibility is the percentage of benign test samples that satisfy all "
           r"constraints, and Accuracy is the clean test accuracy (\%).")
    return table_env(body, cap, "tab:setup", "l" + "c" * (len(head) - 1), star=False, colsep="3pt")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arch", choices=list(ARCH_LABEL), default="mlp")
    a = p.parse_args()
    write_tex(build(a.arch), TAB_DIR / "tab_setup.tex")


if __name__ == "__main__":
    main()
