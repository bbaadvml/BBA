import os
import sys
import random
import json
import multiprocessing
import argparse
from copy import deepcopy
from pathlib import Path

import torch
import pandas as pd
import numpy as np
from torch.utils.data import DataLoader, TensorDataset

sys.path.append(str(Path(__file__).resolve().parents[2]))

from Code.Constraints.IDS.IDS import IDSConstraints
from Code.Constraints.IoMT.IoMT import IoMTConstraints

from Code.Attacks.BBBA.bbba import BBBA
from Code.Attacks.CBBA.cbba import CBBA
from Code.Attacks.PBBA.pbba import PBBA
from Code.Attacks.CWBA.cap import CAP

from Dataset.train_model import MLP, CNN

import warnings
warnings.filterwarnings("ignore")


device = "cpu"
torch.set_num_threads(1)
torch.set_num_interop_threads(1)

SCRIPT_DIR = Path(__file__).resolve().parent
CODE_DIR = SCRIPT_DIR.parent
PROJECT_DIR = SCRIPT_DIR.parent.parent
HPARAM_DIR = CODE_DIR / "Hparams" / "hparam_results"

hparams = {
    "tau": 0.1, "up_freq": 20,
    "lr_primal": 0.002, "lr_dual": 0.01,
    "rho_init": 1.0, "dual_init": 0.0,
    "eta": 0.5, "alpha": 0.01,
    "schedule": "additive",
}

METHOD_NAMES = [
    "bbba_zeroth", "bbba_bandit",
    "cbba_zeroth", "cbba_bandit",
    "pbba_zerothWClfBCons", "pbba_zerothBClfWCons",
    "pbba_banditWClfBCons", "pbba_banditBClfWCons",
    "cap",
]

_w_model = None
_w_constraint = None
_w_is_CNN = None


def initWorker(model_state, constraint, is_CNN, feat_count, output_dim, model_cls):
    global _w_model, _w_constraint, _w_is_CNN
    _w_model = model_cls(input_dim=feat_count, output_dim=output_dim)
    _w_model.load_state_dict(model_state)
    _w_model.eval()
    _w_model.requires_grad_(False)
    _w_constraint = constraint
    _w_is_CNN = is_CNN


def loadMethodHparams(dataset_name, objective):
    per_method = {}
    for m in METHOD_NAMES:
        merged = deepcopy(hparams)
        jp = HPARAM_DIR / f"{dataset_name}_multi_{objective}_{m}_best_hparams.json"
        if jp.exists():
            with open(jp) as f:
                merged.update(json.load(f))
            merged.pop("_meta", None)
        else:
            print(f"[{dataset_name}/multi/{objective}/{m}] no hparams, using defaults")
        per_method[m] = merged
    return per_method


def buildMethods(alpha, epsilon, max_iter, method_hparams):
    model, constraint, is_CNN = _w_model, _w_constraint, _w_is_CNN
    def kw_for(m):
        hp = method_hparams[m]
        return dict(
            model=model, constraint=constraint, alpha=hp.get("alpha", alpha),
            epsilon=epsilon, is_CNN=is_CNN, device=device, max_iter=max_iter,
            tau=hp.get("tau", 0.1),
            schedule=hp.get("schedule", "additive"),
            up_freq=hp.get("up_freq", 20),
            lr_primal=hp.get("lr_primal", 0.01),
            lr_dual=hp.get("lr_dual", 0.01),
            dual_init=hp.get("dual_init", 0.0),
            rho_init=hp.get("rho_init", 1.0),
            eta=hp.get("eta", 0.5),
        )

    return [
        ("bbba_zeroth", BBBA(**kw_for("bbba_zeroth")).zeroth),
        ("bbba_bandit", BBBA(**kw_for("bbba_bandit")).bandit),
        ("cbba_zeroth", CBBA(**kw_for("cbba_zeroth")).zeroth),
        ("cbba_bandit", CBBA(**kw_for("cbba_bandit")).bandit),
        ("pbba_zerothWClfBCons", PBBA(**kw_for("pbba_zerothWClfBCons")).zerothWClfBCons),
        ("pbba_zerothBClfWCons", PBBA(**kw_for("pbba_zerothBClfWCons")).zerothBClfWCons),
        ("pbba_banditWClfBCons", PBBA(**kw_for("pbba_banditWClfBCons")).banditWClfBCons),
        ("pbba_banditBClfWCons", PBBA(**kw_for("pbba_banditBClfWCons")).banditBClfWCons),
        ("cap", CAP(**kw_for("cap")).CAPx),
    ]


def runOneSample(args):
    (dataset, sample_idx, x, y, is_untargeted, target_y,
        alpha, epsilon, max_iter, method_hparams, run) = args

    seed = (33 + run * 10_000_000 + int(y) * 100_000 + sample_idx * 100
            + (0 if target_y is None else int(target_y) + 1))
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)

    x_1d = x.reshape(1, -1).to(device)
    y_1d = y.reshape(1, 1).to(device)
    target_y_t = (None if target_y is None
                else torch.tensor([[int(target_y)]], dtype=torch.long, device=device))
    methods = buildMethods(alpha, epsilon, max_iter, method_hparams)

    summary_rows = []
    is_multi_cls = True

    def toInt(v): return int(v) if v is not None else None
    for method_name, attack_fn in methods:
        result = attack_fn(x_1d, y_1d, is_multi_cls, is_untargeted, target_y_t, log=False)
        summary_rows.append({
            "run": run,
            "dataset": dataset,
            "method": method_name,
            "epsilon": epsilon,
            "sample_idx": sample_idx,
            "max_iter": max_iter,
            "is_untar": toInt(is_untargeted),
            "true_y": toInt(y_1d),
            "target_y": toInt(target_y),
            "asr": toInt(result.asr),
            "pseudo_asr": toInt(result.pseudo_asr),
            "n_queries": result.n_queries,
            "best_asr_iter": result.best_asr_iter,
            "is_mclf": toInt(result.is_mclf),
            "is_sat_h": toInt(result.is_sat_h),
            "is_sat_g": toInt(result.is_sat_g),
            "is_norm": toInt(result.is_norm),
            "is_feas": toInt(result.is_sat_h and result.is_sat_g),
        })

    return summary_rows


def sourceTargetPairs(labels, benign, is_untargeted):
    benign = int(benign)
    attacks = [int(t) for t in labels if int(t) != benign]
    if is_untargeted:
        return [(benign, None)]
    return [(c, benign) for c in attacks]


def filterSamples(X_test, y_test, sample_cls, model, constraint, n_samples, run,
        apply_cons=True):
    sample_cls = int(sample_cls)
    y_test_int = y_test.long()
    X_test = X_test[y_test_int == sample_cls]
    y_test = y_test[y_test_int == sample_cls]
    loader = DataLoader(TensorDataset(X_test, y_test), shuffle=False, batch_size=10**4)

    preds, trues, cons = [], [], []
    for xb, yb in loader:
        preds.append(torch.argmax(model(xb), dim=1).flatten())
        trues.append(yb.flatten().long())
        cons.append(constraint.is_satisfy_cons(xb).flatten())
    pred = torch.cat(preds)
    true = torch.cat(trues)
    con = torch.cat(cons)
    mask = (pred == true)
    if apply_cons:
        mask = torch.logical_and(pred == true, con.bool())
    X, Y = X_test[mask], y_test[mask]
    clf_mask = (pred == true)
    con_mask = con.bool()
    both = clf_mask & con_mask
    print(f"class [{sample_cls}] clf_ok={int(clf_mask.sum())} "
          f"con_ok={int(con_mask.sum())} both={int(both.sum())} / {X_test.shape[0]}")

    print(f"class [{sample_cls}] filtered: {X.shape[0]}/{X_test.shape[0]}")
    seed = 33 + run * 100_000 + sample_cls
    random.seed(seed)
    rand_idx = random.sample(range(X.shape[0]), min(n_samples, X.shape[0]))
    idx_t = torch.tensor(rand_idx, dtype=torch.long)
    return torch.index_select(X, 0, idx_t), torch.index_select(Y, 0, idx_t)


def loadDataset(dataset_name):
    data_path = PROJECT_DIR / "Dataset" / dataset_name / "TVTDataset_Multi"
    X_test = torch.load(data_path / "X_t_test.pt")
    y_test = torch.load(data_path / "y_t_test.pt")
    return X_test, y_test


def loadModel(dataset_name, arch="mlp"):
    data_path = PROJECT_DIR / "Dataset" / dataset_name / "TVTDataset_Multi"
    cons_path = CODE_DIR / "SavedVars" / f"{dataset_name}_Multi"
    tag = "_cnn" if arch == "cnn" else ""
    model_path = (CODE_DIR / "Models" / dataset_name / "Multi" /
                  f"model_best_model{tag}.pth")
    X_train_path = data_path / "X_t_train.pt"
    y_train_path = data_path / "y_t_train.pt"
    labels = torch.unique(torch.load(y_train_path))

    constraint_map = {"IDS": IDSConstraints, "IoMT": IoMTConstraints}
    constraint = constraint_map[dataset_name](str(X_train_path),
                            str(y_train_path), str(cons_path))
    model_cls = CNN if arch == "cnn" else MLP
    model = model_cls(input_dim=constraint.feat_count, output_dim=len(labels))
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()
    model.requires_grad_(False)
    return model, constraint, labels


def job_gen(X, Y, dataset_name, epsilon_list, alpha, max_iter,
            is_untargeted, target_y, hparams, run):
    for eps in epsilon_list:
        for idx in range(X.shape[0]):
            yield (
                dataset_name, idx,
                X[idx].clone(), Y[idx].clone(),
                is_untargeted, target_y,
                alpha, eps, max_iter,
                hparams, run
            )


def perturbDataset(dataset_name, epsilon_list, max_iter, n_samples,
        is_untargeted, n_workers, arch="mlp", run=0
):
    print(f"Epsilons: {epsilon_list} | max_iter: {max_iter} | n_samples: {n_samples}")
    objective = "untargeted" if is_untargeted else "targeted"
    method_hparams = loadMethodHparams(dataset_name, objective)
    X_test, y_test = loadDataset(dataset_name)
    model, constraint, labels = loadModel(dataset_name, arch=arch)
    model_state = deepcopy(model.state_dict())
    model_cls = CNN if arch == "cnn" else MLP
    is_CNN = (arch == "cnn")

    alpha = 0.01
    sub_dir = "UnTar" if is_untargeted else "Tar"
    res_dir = (SCRIPT_DIR / "Results" / "x_multi" / dataset_name /
               arch / sub_dir / f"run{run}")
    os.makedirs(res_dir, exist_ok=True)
    attack_summary_path = res_dir / "attack_summary.csv"
    summary_buf = []

    with multiprocessing.Pool(processes=n_workers, initializer=initWorker,
            initargs=(model_state, constraint, is_CNN, constraint.feat_count,
                      len(labels), model_cls)) as pool:
        def all_jobs():
            for src, tgt in sourceTargetPairs(labels, constraint.benign_label,
                                              is_untargeted):
                X, Y = filterSamples(X_test, y_test, src, model, constraint,
                                     n_samples, run,
                                     apply_cons=(src == int(constraint.benign_label)))
                yield from job_gen(X, Y, dataset_name, epsilon_list, alpha,
                                   max_iter, is_untargeted, tgt,
                                   method_hparams, run)
        for s_rows in pool.imap_unordered(runOneSample, all_jobs(), chunksize=1):
            summary_buf.extend(s_rows)
    pd.DataFrame(summary_buf).to_csv(attack_summary_path, index=False)
    print(f"[{dataset_name}] done.")


def parseArgs():
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", nargs="+", default=["IDS", "IoMT"])
    p.add_argument("--arch", nargs="+", default=["mlp", "cnn"])
    p.add_argument("--epsilons", type=float, nargs="+",
                   default=[round(0.025 + 0.025 * i, 3) for i in range(12)])
    p.add_argument("--max_iter", type=int, default=300)
    p.add_argument("--n_samples", type=int, default=1000)
    p.add_argument("--n_workers", type=int, default=int(0.5 * os.cpu_count()))
    p.add_argument("--n_runs", type=int, default=3)
    p.add_argument("--device", type=str, default="cpu")
    return p.parse_args()


if __name__ == "__main__":
    multiprocessing.set_start_method("spawn")
    args = parseArgs()
    device = args.device
    epsilon_list = args.epsilons
    is_untargeted = [True, False]
    for is_untar in is_untargeted:
        for run in range(args.n_runs):
            for dataset in args.datasets:
                for arch in args.arch:
                    perturbDataset(dataset, epsilon_list, args.max_iter, args.n_samples,
                        is_untar, args.n_workers, arch=arch, run=run)
