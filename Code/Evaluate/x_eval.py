import os
import sys
import random
import json
import multiprocessing
import argparse
from copy import deepcopy
from dataclasses import asdict

import torch
import pandas as pd
import numpy as np
from torch.utils.data import DataLoader
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from Constraints.IDS.IDS import IDSConstraints
from Constraints.LCLD.LCLD import LCLDConstraints
from Constraints.IoMT.IoMT import IoMTConstraints
from Constraints.SWaT.SWaT import SWaTConstraints

from Attacks.BBBA.bbba import BBBA
from Attacks.CBBA.cbba import CBBA
from Attacks.PBBA.pbba import PBBA
from Attacks.CWBA.cap import CAP

from Dataset.train_model import MLP, CNN

from Attacks.utils import classify

import warnings
warnings.filterwarnings("ignore")


device = "cpu"
torch.set_num_threads(1)
torch.set_num_interop_threads(1)

_w_model = None
_w_constraint = None
_w_is_CNN = None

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


def initWorker(model_state, constraint, is_CNN, feat_count, model_cls):
    global _w_model, _w_constraint, _w_is_CNN
    _w_model = model_cls(input_dim=feat_count, output_dim=1)
    _w_model.load_state_dict(model_state)
    _w_model.eval()
    _w_model.requires_grad_(False)
    _w_constraint = constraint
    _w_is_CNN = is_CNN


def appendRows(rows, path):
    df = pd.DataFrame(rows)
    write_header = not os.path.exists(path)
    df.to_csv(path, mode="a", header=write_header, index=False)


def appendLogs(method_logs, res_dir):
    for method_name, logs_list in method_logs.items():
        json_path = os.path.join(res_dir, f"{method_name}.json")
        existing = []
        if os.path.exists(json_path):
            with open(json_path, "r") as f:
                existing = json.load(f)
        existing.extend(logs_list)
        with open(json_path, "w") as f:
            json.dump(existing, f)


def loadMethodHparams(dataset_name):
    per_method = {}
    for m in METHOD_NAMES:
        merged = deepcopy(hparams)
        jp = HPARAM_DIR / f"{dataset_name}_binary_untargeted_{m}_best_hparams.json"
        if jp.exists():
            with open(jp) as f:
                merged.update(json.load(f))
            merged.pop("_meta", None)
        else:
            print(f"[{dataset_name}/binary/untargeted/{m}] no hparams, using defaults")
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
    (dataset, sample_idx, x, y, alpha, epsilon, max_iter, method_hparams, run) = args

    seed = 42 + run * 100_000 + int(epsilon * 1000) + sample_idx
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)

    x_1d = x.reshape(1, -1).to(device)
    y_1d = y.reshape(1, 1).to(device)
    methods = buildMethods(alpha, epsilon, max_iter, method_hparams)

    summary_rows = []
    method_logs = {}

    def toInt(v): return int(v) if v is not None else None
    for method_name, attack_fn in methods:
        result = attack_fn(x_1d, y_1d, is_multi_cls=False, log=True)
        summary_rows.append({
            "dataset": dataset,
            "method": method_name,
            "epsilon": epsilon,
            "sample_idx": sample_idx,
            "max_iter": max_iter,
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

        if result.logs is not None:
            method_logs[method_name] = {
                "epsilon": epsilon,
                **{k: v for k, v in asdict(result.logs).items() if v is not None}
            }

    return summary_rows, method_logs


def loadDataset(dataset_name, n_samples=1000, arch="mlp", run=0):
    dataset_path = os.path.join(PROJECT_DIR, "Dataset")
    data_path = os.path.join(dataset_path, dataset_name, "TVTDataset")
    cons_path = os.path.join(CODE_DIR, "SavedVars", dataset_name)

    tag = "_cnn" if arch == "cnn" else ""
    model_path = os.path.join(CODE_DIR, "Models", dataset_name,
                              f"model_best_model{tag}.pth")
    is_CNN = (arch == "cnn")

    X_train_path = os.path.join(data_path, "X_t_train.pt")
    X_test_path = os.path.join(data_path, "X_t_test.pt")
    y_train_path = os.path.join(data_path, "y_t_train.pt")
    y_test_path = os.path.join(data_path, "y_t_test.pt")

    constraint_map = {
            "IDS": IDSConstraints,
            "IoMT": IoMTConstraints,
            "LCLD": LCLDConstraints,
            "SWaT": SWaTConstraints,
    }

    constraint = constraint_map[dataset_name](X_train_path, y_train_path, cons_path)
    model_cls = CNN if arch == "cnn" else MLP
    model = model_cls(input_dim=constraint.feat_count, output_dim=1)
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()
    model.requires_grad_(False)

    X_test = torch.load(X_test_path)
    y_test = torch.load(y_test_path)
    X_test = X_test[y_test == constraint.benign_label]
    y_test = y_test[y_test == constraint.benign_label]

    seed = 42 + run * 100_000
    random.seed(seed)
    loader = DataLoader(list(zip(X_test, y_test)), shuffle=False, batch_size=10**4)
    preds, trues, cons = [], [], []
    for xb, yb in loader:
        preds.append(classify(model, xb, is_CNN).flatten())
        trues.append(yb)
        cons.append(constraint.is_satisfy_cons(xb).flatten())
    pred = torch.cat(preds)
    true = torch.cat(trues)
    con = torch.cat(cons)
    mask = torch.logical_and(torch.logical_and(pred, true), con)
    X, Y = X_test[mask], y_test[mask]

    print(f"[{dataset_name}] filtered samples: {X.shape[0]}")

    rand_idx = random.sample(range(X.shape[0]), min(n_samples, X.shape[0]))
    idx_t = torch.tensor(rand_idx)
    X = torch.index_select(X, 0, idx_t)
    Y = torch.index_select(Y, 0, idx_t)

    return X, Y, model, constraint, is_CNN


def job_gen(X, Y, dataset_name, epsilon_list, alpha, max_iter, hparams, run):
    for eps in epsilon_list:
        for idx in range(X.shape[0]):
            yield (
                dataset_name, idx,
                X[idx].clone(),
                Y[idx].clone(),
                alpha, eps, max_iter,
                hparams, run
            )


def perturbDataset(dataset_name, epsilon_list, max_iter, n_samples, n_workers,
        arch="mlp", run=0
):
    print(f"Epsilons: {epsilon_list} | max_iter: {max_iter} | n_samples: {n_samples}")

    method_hparams = loadMethodHparams(dataset_name)
    X, Y, model, constraint, is_CNN = loadDataset(dataset_name, n_samples,
                                                  arch=arch, run=run)
    model_cls = CNN if arch == "cnn" else MLP
    model_state = deepcopy(model.state_dict())

    alpha = 0.01
    res_dir = os.path.join(SCRIPT_DIR, "Results", "x", dataset_name, arch, f"run{run}")
    os.makedirs(res_dir, exist_ok=True)
    attack_summary_path = os.path.join(res_dir, "attack_summary.csv")

    total_jobs = len(epsilon_list) * X.shape[0]
    print(f"Total jobs: {total_jobs} | workers: {n_workers}")

    flush_every = 200
    summary_buf = []
    logs_buf = {}

    with multiprocessing.Pool(processes=n_workers, initializer=initWorker,
            initargs=(model_state, constraint, is_CNN,
            constraint.feat_count, model_cls)) as pool:

        jobs = job_gen(X, Y, dataset_name, epsilon_list, alpha,
                       max_iter, method_hparams, run)

        for i, (s_rows, method_logs) in enumerate(
                pool.imap_unordered(runOneSample, jobs, chunksize=1), 1):
            summary_buf.extend(s_rows)
            for method_name, logs in method_logs.items():
                if method_name not in logs_buf:
                    logs_buf[method_name] = []
                logs_buf[method_name].append(logs)

            if i % flush_every == 0:
                appendRows(summary_buf, attack_summary_path)
                appendLogs(logs_buf, res_dir)
                summary_buf.clear()
                logs_buf.clear()
                print(f"[{dataset_name}] flushed {i}/{total_jobs} jobs")

    if summary_buf:
        appendRows(summary_buf, attack_summary_path)
    if logs_buf:
        appendLogs(logs_buf, res_dir)

    print(f"[{dataset_name}] done.")


def parseArgs():
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", nargs="+", default=["IDS", "IoMT", "LCLD", "SWaT"])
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
    for run in range(args.n_runs):
        for dataset in args.datasets:
            for arch in args.arch:
                perturbDataset(dataset, epsilon_list, args.max_iter, args.n_samples,
                    args.n_workers, arch=arch, run=run)
