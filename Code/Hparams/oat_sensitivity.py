import os
import sys
import random
import argparse
import numpy as np
import pandas as pd
import torch
from copy import deepcopy
from pathlib import Path
from torch.utils.data import DataLoader

sys.path.append(os.path.dirname(os.getcwd()))

from Constraints.IDS.IDS import IDSConstraints
from Constraints.LCLD.LCLD import LCLDConstraints
from Constraints.IoMT.IoMT import IoMTConstraints
from Constraints.SWaT.SWaT import SWaTConstraints

from Attacks.CWBA.cap import CAP

from Dataset.train_model import MLP, CNN

from multiprocessing import get_context

from Attacks.utils import classify


import warnings
warnings.filterwarnings("ignore")

torch.set_num_threads(1)
torch.set_num_interop_threads(1)


def _multi_margin(logits, true_y, target_y, is_untargeted,
                  gamma_mc=0.05, b_f_margin_mc=0.1):
    idx = torch.arange(logits.size(0), device=logits.device)
    C = logits.size(1)
    band = gamma_mc * float(np.log(max(C - 1, 1)))
    b_f_mc = max(b_f_margin_mc, 1.3 * band)
    masked = logits.clone()
    if is_untargeted:
        cls = true_y.view(-1).long()
        logit_cls = logits[idx, cls]
        masked[idx, cls] = -float('inf')
        lse_others = gamma_mc * torch.logsumexp(masked / gamma_mc, dim=1)
        margin = lse_others - logit_cls - b_f_mc
        is_mclf = (logits.argmax(dim=1) != cls)
    else:
        cls = target_y.view(-1).long()
        logit_cls = logits[idx, cls]
        masked[idx, cls] = -float('inf')
        lse_others = gamma_mc * torch.logsumexp(masked / gamma_mc, dim=1)
        margin = logit_cls - lse_others - b_f_mc
        is_mclf = (logits.argmax(dim=1) == cls)
    return margin, is_mclf


def graded_score(x, delta, model, constraint, is_CNN,
                 true_y=None, margin_eps=1e-6, is_multi_cls=False,
                 is_untargeted=True, target_y=None,
                 gamma_mc=0.05, b_f_margin_mc=0.1):
    with torch.no_grad():
        x_adv = x + delta
        if is_multi_cls:
            logits = model(x_adv.reshape(-1, 1, x.shape[1]) if is_CNN else x_adv)
            margin, is_mclf = _multi_margin(logits, true_y, target_y,
                is_untargeted, gamma_mc=gamma_mc, b_f_margin_mc=b_f_margin_mc)
        else:
            logit = model(x_adv.reshape(-1, 1, x.shape[1])
                          if is_CNN else x_adv).view(-1)
            y_sign = (2.0 * true_y.view(-1).float() - 1.0)
            margin = -y_sign * logit
            is_mclf = (margin > 0)

        m_std = margin.std().clamp(min=1e-3)
        sq_margin = torch.tanh(margin / m_std)

        h = torch.relu(constraint.evaluate_h(x_adv) - constraint.slack_h)
        g = torch.relu(constraint.evaluate_g(x_adv) - constraint.slack_g)
        viol = torch.cat([h, g], dim=1)
        col_scale = viol.max(dim=0).values.clamp(min=1e-6)
        viol_sq = torch.tanh((viol / col_scale).mean(dim=1))
        is_feas = (viol.sum(dim=1) <= 0)

        n = x.shape[0]
        score = torch.empty(n)
        A = is_feas & is_mclf;  B = is_feas & ~is_mclf
        C = ~is_feas & is_mclf; D = ~is_feas & ~is_mclf
        score[A] = 0.5 + 0.5 * sq_margin[A].clamp(min=margin_eps)
        score[B] = (0.25 + 0.25 * sq_margin[B]).clamp(min=margin_eps, max=0.5 - margin_eps)
        score[C] = (-0.5 * viol_sq[C]) - margin_eps
        score[D] = -0.5 - 0.5 * viol_sq[D]
        return score, is_feas, is_mclf


DEFAULTS = {
    "tau": 1.2,
    "up_freq": 20,
    "lr_primal": 0.002,
    "lr_dual": 0.01,
    "dual_init": 0.0,
    "rho_init": 1.0,
    "rho_lo": 1e-2,
    "rho_hi": 1e4,
    "eta": 0.5,
    "dual_max": 1e3,
}


OAT_GRID = {
    "tau": np.round(np.linspace(0.01, 0.99, 10), 3),
    "up_freq": np.round(np.linspace(5, 60, 10)).astype(int),
    "lr_primal": np.round(np.exp(np.linspace(np.log(1e-4), np.log(1e-1), 10)), 6),
    "lr_dual": np.round(np.exp(np.linspace(np.log(1e-4), np.log(1e-1), 10)), 6),
    "rho_init": np.round(np.exp(np.linspace(np.log(0.1), np.log(10.0), 10)), 4),
    "eta": np.round(np.linspace(0.1, 0.9, 10), 2),
    "rho_lo": np.round(np.exp(np.linspace(np.log(1e-4), np.log(1e-1), 10)), 6),
    "rho_hi": np.round(np.exp(np.linspace(np.log(1e1), np.log(1e6), 10)), 2),
    "dual_max": np.round(np.exp(np.linspace(np.log(1e1), np.log(1e5), 10)), 2),
}


_w_model = None
_w_constraint = None
_w_is_CNN = None

def _init_worker(model_state, model_cls, input_dim, output_dim, constraint_cls,
                 X_train_path, y_train_path, cons_path, is_CNN):
    global _w_model, _w_constraint, _w_is_CNN
    m = model_cls(input_dim=input_dim, output_dim=output_dim)
    m.load_state_dict(model_state); m.eval(); m.requires_grad_(False)
    _w_model = m
    _w_constraint = constraint_cls(X_train_path, y_train_path, cons_path)
    _w_is_CNN = is_CNN


_POOL = None


def make_pool(n_workers, model, constraint, input_dim, output_dim, model_cls,
              constraint_cls, X_train_path, y_train_path, cons_path, is_CNN):
    global _POOL
    if _POOL is not None:
        _POOL.close(); _POOL.join()
    ctx = get_context("spawn")
    _POOL = ctx.Pool(n_workers, initializer=_init_worker,
        initargs=(model.state_dict(), model_cls, input_dim, output_dim,
                  constraint_cls, X_train_path, y_train_path, cons_path, is_CNN))
    return _POOL


def close_pool():
    global _POOL
    if _POOL is not None:
        _POOL.close(); _POOL.join()
        _POOL = None


def _correct_clf_mask(model, xb, yb, is_CNN, is_multi_cls):
    if is_multi_cls:
        xx = xb.reshape(xb.shape[0], 1, xb.shape[1]) if is_CNN else xb
        return model(xx).argmax(dim=1).flatten() == yb.flatten()
    return classify(model, xb, is_CNN).flatten() == yb.flatten()


def filterSamples(X, y, model, constraint, is_CNN, max_samples, seed=42,
                  is_multi_cls=False, require_feasible=True, stratified=False):
    loader = DataLoader(list(zip(X, y)), shuffle=False, batch_size=10**4)
    correct, cons = [], []
    for xb, yb in loader:
        correct.append(_correct_clf_mask(model, xb, yb, is_CNN, is_multi_cls))
        cons.append(constraint.is_satisfy_cons(xb).flatten())
    mask = torch.cat(correct)
    if require_feasible:
        mask = torch.logical_and(mask, torch.cat(cons))
    X, y = X[mask], y[mask]

    random.seed(seed)
    if stratified:
        classes = torch.unique(y).tolist()
        per_cls = max(1, max_samples // max(len(classes), 1))
        picks = []
        for c in classes:
            c_idx = (y.flatten() == c).nonzero(as_tuple=True)[0].tolist()
            take = min(per_cls, len(c_idx))
            picks.extend(random.sample(c_idx, take))
        random.shuffle(picks)
        idx_t = torch.tensor(picks, dtype=torch.long)
    else:
        rand_idx = random.sample(range(X.shape[0]),
                                 min(max_samples, X.shape[0]))
        idx_t = torch.tensor(rand_idx, dtype=torch.long)
    return torch.index_select(X, 0, idx_t), torch.index_select(y, 0, idx_t)


def _select_source(split_X_path, split_y_path, model, constraint, is_CNN,
                   n_max, seed, data_mode, objective):
    X_raw = torch.load(split_X_path)
    y_raw = torch.load(split_y_path)
    is_multi = (data_mode == "multi")

    if not is_multi:
        src = (y_raw == 1)
        require_feasible, stratified = True, False
    elif objective == "untargeted":
        src = (y_raw == 0)
        require_feasible, stratified = True, False
    else:
        src = (y_raw != 0)
        require_feasible, stratified = False, True

    X_raw, y_raw = X_raw[src], y_raw[src]
    X, y = filterSamples(X_raw, y_raw, model, constraint, is_CNN,
        max_samples=n_max, seed=seed, is_multi_cls=is_multi,
        require_feasible=require_feasible, stratified=stratified)
    y = y.reshape(-1, 1)
    target_y = (torch.zeros_like(y) if (is_multi and objective == "targeted")
                else None)
    return X, y, target_y


def loadDataset(dataset_name, n_train, n_test=200, n_hold=200, arch="mlp",
                data_mode="binary", objective="untargeted", seed=42):
    parent_dir = Path(os.getcwd()).parents[1]
    code_path = os.path.join(parent_dir, "Code")
    is_multi = (data_mode == "multi")
    data_suffix = "_Multi" if is_multi else ""

    data_path = os.path.join(parent_dir, "Dataset", dataset_name,
                             f"TVTDataset{data_suffix}")
    cons_path = os.path.join(code_path, "SavedVars",
                             f"{dataset_name}{data_suffix}")
    model_dir = os.path.join(code_path, "Models", dataset_name)
    if is_multi:
        model_dir = os.path.join(model_dir, "Multi")
    tag = "_cnn" if arch == "cnn" else ""
    model_path = os.path.join(model_dir, f"model_best_model{tag}.pth")

    X_train_path = os.path.join(data_path, "X_t_train.pt")
    y_train_path = os.path.join(data_path, "y_t_train.pt")
    X_test_path = os.path.join(data_path, "X_t_test.pt")
    y_test_path = os.path.join(data_path, "y_t_test.pt")
    X_val_path = os.path.join(data_path, "X_t_val.pt")
    y_val_path = os.path.join(data_path, "y_t_val.pt")

    is_CNN = (arch == "cnn")

    constraint_map = {"IDS": IDSConstraints, "IoMT": IoMTConstraints,
        "LCLD": LCLDConstraints, "SWaT": SWaTConstraints}
    constraint_cls = constraint_map[dataset_name]
    model_cls = CNN if arch == "cnn" else MLP
    constraint = constraint_cls(X_train_path, y_train_path, cons_path)

    output_dim = 1
    if is_multi:
        output_dim = int(torch.load(y_train_path).unique().numel())
    model = model_cls(input_dim=constraint.feat_count, output_dim=output_dim)
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()
    model.requires_grad_(False)

    X_train, y_train, target_y_train = _select_source(
        X_train_path, y_train_path, model, constraint, is_CNN,
        n_train, seed + 9999, data_mode, objective)
    X_test, y_test, target_y_test = _select_source(
        X_test_path, y_test_path, model, constraint, is_CNN,
        n_test, seed + 9999, data_mode, objective)
    X_hold, y_hold, target_y_hold = _select_source(
        X_val_path, y_val_path, model, constraint, is_CNN,
        n_hold, seed + 9999, data_mode, objective)

    print(f"[{dataset_name}/{data_mode}/{objective}] "
          f"train={X_train.shape[0]} test={X_test.shape[0]} "
          f"hold={X_hold.shape[0]} output_dim={output_dim}")
    if data_mode == "multi" and objective == "targeted":
        cls, cnt = torch.unique(y_train.flatten(), return_counts=True)
        breakdown = "  ".join(f"{int(c)}:{int(n)}" for c, n in zip(cls, cnt))
        print(f"[{dataset_name}/multi/targeted] train per-class: {breakdown}")
    return (X_train, y_train, X_test, y_test, X_hold, y_hold,
            target_y_train, target_y_test, target_y_hold,
            model, constraint, is_CNN, model_cls, output_dim,
            constraint_cls, X_train_path, y_train_path, cons_path)


def makeAttacker(atk_cls, model, constraint, epsilon, max_iter, is_CNN,
        device, hparams, schedule="multiplicative"
):
    return atk_cls(
        deepcopy(model), deepcopy(constraint), epsilon=epsilon,
        max_iter=max_iter, is_CNN=is_CNN, device=device, schedule=schedule,
        alpha=hparams.get("alpha", 0.01),
        tau=hparams["tau"],
        up_freq=hparams["up_freq"],
        lr_primal=hparams.get("lr_primal", 0.002),
        lr_dual=hparams.get("lr_dual", 1e-2),
        rho_init=hparams.get("rho_init", 1.0),
        dual_init=hparams["dual_init"],
        eta=hparams["eta"],
        rho_lo=hparams["rho_lo"],
        rho_hi=hparams["rho_hi"],
        dual_max=hparams["dual_max"],
    )


def _eval_single(args):
    x_np, y_np, ty_np, epsilon, max_iter, device, hparams, atk_cls, \
            method_str, schedule, is_multi_cls, is_untargeted, sample_seed = args
    torch.manual_seed(sample_seed); random.seed(sample_seed)
    x = torch.tensor(x_np).reshape(1, -1)
    y = torch.tensor(y_np).reshape(1, 1)
    target_y = None if ty_np is None else torch.tensor(ty_np).reshape(1, 1)
    attacker = makeAttacker(atk_cls, _w_model, _w_constraint, epsilon, max_iter,
                            _w_is_CNN, device, hparams, schedule)
    res = getattr(attacker, method_str)(x, y, is_multi_cls=is_multi_cls,
                    is_untargeted=is_untargeted, target_y=target_y, log=False)
    return res.delta.reshape(-1).cpu(), y.reshape(-1).cpu(), x.reshape(-1).cpu(), int(res.asr)


def evaluateConfig(hparams, X_train, y_train, model, constraint, epsilon, max_iter,
        is_CNN, device, n_workers, model_cls, constraint_cls, X_train_path,
        y_train_path, cons_path, atk_cls, method_str, schedule="multiplicative",
        seed=42, n_seeds=3, is_multi_cls=False, is_untargeted=True,
        target_y=None
):
    eps_list = epsilon if not np.isscalar(epsilon) else [epsilon]
    n = X_train.shape[0]
    per_eps_asr, per_eps_graded = [], []
    for eps in eps_list:
        tasks = [
            (X_train[idx].numpy(), y_train[idx].numpy(),
             (None if target_y is None else target_y[idx].numpy()),
             eps, max_iter, device, hparams, atk_cls, method_str, schedule,
             is_multi_cls, is_untargeted, seed + s * 100003 + idx)
            for s in range(n_seeds)
            for idx in range(n)
        ]
        results = list(_POOL.imap_unordered(_eval_single, tasks))
        deltas = torch.stack([r[0] for r in results])
        ys = torch.stack([r[1] for r in results])
        xs = torch.stack([r[2] for r in results])
        asrs = [r[3] for r in results]
        ty = (torch.zeros(ys.shape[0], 1) if (is_multi_cls and not is_untargeted)
              else None)
        graded, _, _ = graded_score(xs, deltas, model, constraint, is_CNN,
                        true_y=ys.view(-1, 1), is_multi_cls=is_multi_cls,
                        is_untargeted=is_untargeted, target_y=ty)
        per_eps_asr.append(float(np.mean(asrs)))
        per_eps_graded.append(float(graded.mean().item()))
    return {"asr_mean": float(np.mean(per_eps_asr)),
            "graded_mean": float(np.mean(per_eps_graded))}


def oatSweep(dataset_name, X_train, y_train, model, constraint, epsilon,
        max_iter, is_CNN, device, output_dir, n_workers, model_cls,
        constraint_cls, X_train_path, y_train_path, cons_path
):
    rows = []
    total = sum(len(v) for v in OAT_GRID.values())
    done = 0

    print(f"OAT sweep | {dataset_name} | eps={epsilon} | {total} evaluations")

    for param_name, grid_values in OAT_GRID.items():
        print(f"\n[{dataset_name}] sweeping {param_name} ...")

        for val in grid_values:
            hparams = deepcopy(DEFAULTS)
            hparams[param_name] = float(val) if param_name != "up_freq" else int(val)

            metrics = evaluateConfig(hparams, X_train, y_train, model, constraint,
                         epsilon, max_iter, is_CNN, device, n_workers, model_cls,
                         constraint_cls, X_train_path, y_train_path, cons_path,
                         CAP, "CAPx", n_seeds=1)
            row = {
                "dataset": dataset_name, "param": param_name,
                "value": float(val), "asr_mean": metrics["asr_mean"],
                **{f"fixed_{k}": v for k, v in DEFAULTS.items() if k != param_name},
            }
            rows.append(row)
            done += 1

            print(f"{param_name}={val:<12}  mean_asr={metrics['asr_mean']:.3f} \
                    ({done}/{total})")

    out_path = Path(output_dir) / f"{dataset_name}_eps{epsilon:.2f}_oat.csv"
    pd.DataFrame(rows).to_csv(out_path, index=False)
    return rows


def summarizeSensitivity(all_rows, output_dir, epsilon):
    df = pd.DataFrame(all_rows)

    summary_rows = []
    for param_name in OAT_GRID.keys():
        sub = df[df["param"] == param_name]
        per_dataset = sub.groupby("dataset")["asr_mean"].agg(
            asr_range=lambda x: x.max() - x.min(),
            asr_std="std", asr_min="min",
            asr_max="max",).reset_index()
        per_dataset["param"] = param_name

        per_dataset["range_consistency"] = per_dataset["asr_range"].std()
        summary_rows.append(per_dataset)

    summary = pd.concat(summary_rows, ignore_index=True)

    pivot = summary.pivot_table(index="param", columns="dataset",
                                values="asr_range").round(3)
    pivot["mean_range"] = pivot.mean(axis=1).round(3)
    pivot["range_std"] = pivot.std(axis=1).round(3)
    pivot["consistent"] = (pivot["range_std"] < 0.05).map({True: "YES", False: "NO"})
    pivot["sensitive"] = (pivot["mean_range"] > 0.05).map({True: "YES", False: "NO"})
    pivot = pivot.sort_values("mean_range", ascending=False)

    out_path = Path(output_dir) / f"sensitivity_summary_eps{epsilon:.2f}.csv"
    pivot.to_csv(out_path)

    print("SENSITIVITY SUMMARY  (ASR range = max - min over grid)")
    print(pivot[["mean_range", "range_std", "sensitive", "consistent"]].to_string())

    return pivot


def parse_args():
    p = argparse.ArgumentParser(description="OAT sensitivity analysis for CAPx")
    p.add_argument("--datasets", nargs="+", default=["IDS", "IoMT", "LCLD", "SWaT"])
    p.add_argument("--n_workers", type=int, default = int(0.85 * os.cpu_count()))
    p.add_argument("--epsilon", type=float, default=0.3)
    p.add_argument("--max_iter", type=int, default=300)
    p.add_argument("--n_samples", type=int, default=50)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--output_dir", type=str, default="sensitivity_results")
    p.add_argument("--schedule", type=str, default="multiplicative",
                   choices=["additive", "multiplicative"])
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":

    args = parse_args()
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    if args.schedule == "multiplicative":
        OAT_GRID["tau"] = np.round(np.exp(np.linspace(np.log(1.05), np.log(2.5), 10)), 3)

    all_rows = []

    for dataset in args.datasets:

        (X_train, y_train, X_test, y_test, X_hold, y_hold,
         target_y_train, target_y_test, target_y_hold,
         model, constraint, is_CNN, model_cls, output_dim,
         constraint_cls, X_train_path, y_train_path, cons_path) = loadDataset(
                dataset, n_train=args.n_samples, data_mode="binary",
                objective="untargeted", seed=args.seed)

        make_pool(args.n_workers, model, constraint, constraint.feat_count,
                  output_dim, model_cls, constraint_cls, X_train_path,
                  y_train_path, cons_path, is_CNN)
        try:
            rows = oatSweep(
                dataset_name=dataset,
                X_train=X_train,
                y_train=y_train,
                model=model,
                constraint=constraint,
                epsilon=args.epsilon,
                max_iter=args.max_iter,
                is_CNN=is_CNN,
                device=args.device,
                output_dir=args.output_dir,
                n_workers=args.n_workers,
                model_cls=model_cls,
                constraint_cls=constraint_cls,
                X_train_path=X_train_path,
                y_train_path=y_train_path,
                cons_path=cons_path,
            )
        finally:
            close_pool()

        all_rows.extend(rows)

    summarizeSensitivity(all_rows, args.output_dir, args.epsilon)

    full_path = Path(args.output_dir) / f"all_datasets_eps{args.epsilon:.2f}_oat.csv"
    pd.DataFrame(all_rows).to_csv(full_path, index=False)
