import os
import time
import sys
import json
import random
import argparse
import numpy as np
import pandas as pd
from copy import deepcopy
from pathlib import Path

sys.path.append(os.path.dirname(os.getcwd()))

from scipy.stats import norm as scipy_norm
from scipy.optimize import minimize
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel

from Attacks.BBBA.bbba import BBBA
from Attacks.CBBA.cbba import CBBA
from Attacks.PBBA.pbba import PBBA
from Attacks.CWBA.cap import CAP

from oat_sensitivity import DEFAULTS, loadDataset, evaluateConfig, make_pool, close_pool

import warnings
warnings.filterwarnings("ignore")


PER_CLASS_TARGET = 40
N_ATTACK_CLASSES = {"IoMT": 15, "IDS": 7, "LCLD": None, "SWaT": None}

DATASET_OFFSET = {"IDS": 0, "IoMT": 1, "LCLD": 2, "SWaT": 3}
DATA_MODE_OFFSET = {"binary": 0, "multi": 10}
OBJ_OFFSET = {"untargeted": 0, "targeted": 500}


def _tune_seed(base_seed, dataset, data_mode, objective, method_name):
    method_idx = list(METHOD_REGISTRY).index(method_name)
    return (base_seed + DATASET_OFFSET[dataset] + DATA_MODE_OFFSET[data_mode]
            + OBJ_OFFSET[objective] + method_idx)


CAP_SPACE = {
    "tau": (0.01, 0.99, "linear"),
    "up_freq": (5, 50, "linear"),
    "lr_primal": (1e-3, 1e-2, "log"),
    "lr_dual": (1e-3, 3e-2, "log"),
    "eta": (0.1, 0.9, "linear"),
}

CBBA_SPACE = {
    "alpha": (1e-3, 1e-1, "log"),
    "tau": (0.01, 0.99, "linear"),
    "up_freq": (5, 50, "linear"),
    "eta": (0.1, 0.9, "linear"),
}

PBBA_SPACE = dict(CBBA_SPACE)

METHOD_REGISTRY = {
    "cbba_zeroth": (CBBA, "zeroth", CBBA_SPACE),
    "cbba_bandit": (CBBA, "bandit", CBBA_SPACE),
    "pbba_zerothWClfBCons": (PBBA, "zerothWClfBCons", PBBA_SPACE),
    "pbba_zerothBClfWCons": (PBBA, "zerothBClfWCons", PBBA_SPACE),
    "pbba_banditWClfBCons": (PBBA, "banditWClfBCons", PBBA_SPACE),
    "pbba_banditBClfWCons": (PBBA, "banditBClfWCons", PBBA_SPACE),
    "cap": (CAP,  "CAPx", CAP_SPACE),
    "bbba_zeroth": (BBBA, "zeroth", {"alpha": (1e-3, 1e-1, "log")}),
    "bbba_bandit": (BBBA, "bandit", {"alpha": (1e-3, 1e-1, "log")}),
}


TAU_ADDITIVE = (0.01, 0.99, "linear")
TAU_MULTIPLICATIVE = (1.05, 2.5, "log")

def apply_schedule(space, schedule):
    if "tau" in space:
        space["tau"] = TAU_MULTIPLICATIVE if schedule == "multiplicative" \
                else TAU_ADDITIVE
    return space


def encode(params, space):
    x = []
    for name in space:
        _, _, scale = space[name]
        val = params[name]
        x.append(np.log(val) if scale == "log" else float(val))
    return np.array(x)


def decode(x, space):
    params = deepcopy(DEFAULTS)
    for i, name in enumerate(space):
        _, _, scale = space[name]
        val = float(np.exp(x[i])) if scale == "log" else float(x[i])
        if name == "up_freq":
            val = max(1, int(round(val)))
        params[name] = val
    return params


def getBounds(space):
    bounds = []
    for name in space:
        lo, hi, scale = space[name]
        if scale == "log":
            bounds.append((np.log(lo), np.log(hi)))
        else:
            bounds.append((float(lo), float(hi)))
    return np.array(bounds)


def expected_improvement(X_cand, gp, y_best, xi=0.01):
    mu, sigma = gp.predict(X_cand, return_std=True)
    sigma = sigma.reshape(-1, 1)
    mu = mu.reshape(-1, 1)
    imp = mu - y_best - xi
    Z = imp / (sigma + 1e-9)
    ei = imp * scipy_norm.cdf(Z) + sigma * scipy_norm.pdf(Z)
    ei[sigma < 1e-10] = 0.0
    return ei.ravel()


def next_query(gp, y_best, dim, n_restarts=10):
    best_u, best_ei = None, -np.inf
    for _ in range(n_restarts):
        u0 = np.random.uniform(0.0, 1.0, size=dim)
        res = minimize(
            lambda u: -expected_improvement(u.reshape(1, -1), gp, y_best),
            u0, bounds=[(0.0, 1.0)] * dim, method="L-BFGS-B")
        if -res.fun > best_ei:
            best_ei = -res.fun
            best_u = res.x
    return best_u


def _is_dup(x, X_obs, atol=1e-6):
    return any(np.allclose(x, np.array(xo), atol=atol) for xo in X_obs)


def gridTuneMethod(dataset_name, method_name, X_train, y_train,
        X_hold, y_hold, target_y_train, target_y_hold,
        model, constraint, epsilon, max_iter, is_CNN, device, n_points,
        output_dir, n_workers, model_cls, constraint_cls, X_train_path,
        y_train_path, cons_path, schedule="multiplicative", seed=42, n_seeds=3,
        select_seeds=10, data_mode="binary", objective="untargeted"
):
    is_multi_cls = (data_mode == "multi")
    is_untargeted = (objective == "untargeted")
    seed = _tune_seed(seed, dataset_name, data_mode, objective, method_name)
    np.random.seed(seed); random.seed(seed)

    atk_cls, method_str, space = METHOD_REGISTRY[method_name]
    assert list(space) == ["alpha"], "grid tuner is alpha-only"
    lo, hi, _ = space["alpha"]
    grid = np.exp(np.linspace(np.log(lo), np.log(hi), n_points))

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    stem = f"{dataset_name}_{data_mode}_{objective}_{method_name}"
    trials_path = Path(output_dir) / f"{stem}_grid_trials.csv"

    rows, best_score, best_alpha, best_asr = [], -np.inf, None, None
    for alpha in grid:
        params = deepcopy(DEFAULTS)
        params["alpha"] = float(alpha)
        metrics = evaluateConfig(params, X_train, y_train, model, constraint,
                     epsilon, max_iter, is_CNN, device, n_workers, model_cls,
                     constraint_cls, X_train_path, y_train_path, cons_path,
                     atk_cls, method_str, schedule, seed=seed, n_seeds=n_seeds,
                     is_multi_cls=is_multi_cls, is_untargeted=is_untargeted,
                     target_y=target_y_train)
        rows.append({"dataset": dataset_name, "data_mode": data_mode,
                     "objective": objective, "method": method_name,
                     "param_alpha": float(alpha),
                     "asr_mean": metrics["asr_mean"],
                     "graded_mean": metrics["graded_mean"]})
        pd.DataFrame(rows).to_csv(trials_path, index=False)
        if metrics["graded_mean"] > best_score:
            best_score, best_alpha = metrics["graded_mean"], float(alpha)

    best_cfg = deepcopy(DEFAULTS); best_cfg["alpha"] = best_alpha
    best_asr = evaluateConfig(best_cfg, X_hold, y_hold, model, constraint,
                epsilon, max_iter, is_CNN, device, n_workers, model_cls,
                constraint_cls, X_train_path, y_train_path, cons_path,
                atk_cls, method_str, schedule, seed=seed + 777,
                n_seeds=select_seeds, is_multi_cls=is_multi_cls,
                is_untargeted=is_untargeted, target_y=target_y_hold)["asr_mean"]

    best_params = deepcopy(DEFAULTS)
    best_params["alpha"] = best_alpha
    best_params["schedule"] = schedule
    best_params["_meta"] = {"best_graded": best_score, "best_val_asr": best_asr,
        "tuning_epsilon": epsilon, "dataset": dataset_name,
        "data_mode": data_mode, "objective": objective, "method": method_name,
        "select_seeds": select_seeds}
    json_path = Path(output_dir) / f"{stem}_best_hparams.json"
    with open(json_path, "w") as f:
        json.dump(best_params, f, indent=2)
    print(f"[{stem}] grid picked alpha={best_alpha:.5f}  val_asr={best_asr:.4f}")
    return best_params


def boTuneDataset(dataset_name, method_name, X_train, y_train, X_hold, y_hold,
        target_y_train, target_y_hold, model, constraint, epsilon, max_iter,
        is_CNN, device, n_initial, n_trials, output_dir, n_workers, model_cls,
        constraint_cls, X_train_path, y_train_path, cons_path,
        schedule="multiplicative", seed=42, n_seeds=3, select_topk=5,
        select_seeds=10, data_mode="binary", objective="untargeted"
):
    is_multi_cls = (data_mode == "multi")
    is_untargeted = (objective == "untargeted")
    seed = _tune_seed(seed, dataset_name, data_mode, objective, method_name)
    np.random.seed(seed); random.seed(seed)

    atk_cls, method_str, space = METHOD_REGISTRY[method_name]
    param_names = list(space)
    raw_bounds = getBounds(space)
    lo, hi = raw_bounds[:, 0], raw_bounds[:, 1]
    def to_unit(x): return (np.asarray(x, float) - lo) / (hi - lo)
    def from_unit(u): return lo + np.asarray(u, float) * (hi - lo)

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    stem = f"{dataset_name}_{data_mode}_{objective}_{method_name}"
    trials_path = Path(output_dir) / f"{stem}_bo_trials.csv"

    dim = len(param_names)
    kernel = (ConstantKernel(1.0, (1e-2, 1e2))
              * Matern(nu=2.5, length_scale=[1.0] * dim,
                       length_scale_bounds=(1e-2, 1e2))
              + WhiteKernel(noise_level=1e-2, noise_level_bounds=(1e-5, 1e0)))
    gp = GaussianProcessRegressor(kernel=kernel, alpha=1e-8,
        normalize_y=True, n_restarts_optimizer=10)
    X_obs, y_obs, all_trials = [], [], []

    for trial in range(n_trials):
        for _attempt in range(10):
            if trial < n_initial or len(X_obs) < 2:
                u = np.random.uniform(0.0, 1.0, size=dim)
            else:
                gp.fit(np.array(X_obs), np.array(y_obs))
                u = next_query(gp, max(y_obs), dim)
            params = decode(from_unit(u), space)
            u = to_unit(encode(params, space))
            if not _is_dup(u, X_obs):
                break

        t0 = time.perf_counter()
        metrics = evaluateConfig(params, X_train, y_train, model, constraint,
                         epsilon, max_iter, is_CNN, device, n_workers, model_cls,
                         constraint_cls, X_train_path, y_train_path, cons_path,
                         atk_cls, method_str, schedule, seed=seed, n_seeds=n_seeds,
                         is_multi_cls=is_multi_cls, is_untargeted=is_untargeted,
                         target_y=target_y_train)
        rt = time.perf_counter() - t0
        param_str = "  ".join(
            f"{k}={params[k]:.4f}" if k != "up_freq" else f"{k}={params[k]}"
            for k in param_names)
        print(f"[{stem}] Trial {trial+1:>3}/{n_trials}  {param_str}  "
              f"graded={metrics['graded_mean']:.4f}  ASR={metrics['asr_mean']:.4f} "
              f"  rt={rt:.1f}s", flush=True)
        X_obs.append(u.tolist())
        y_obs.append(metrics["graded_mean"])
        all_trials.append({"dataset": dataset_name, "data_mode": data_mode,
            "objective": objective, "method": method_name,
            "trial": trial + 1, "asr_mean": metrics["asr_mean"],
            "graded_mean": metrics["graded_mean"],
            **{f"param_{k}": params[k] for k in param_names}})
        pd.DataFrame(all_trials).to_csv(trials_path, index=False)

    gp.fit(np.array(X_obs), np.array(y_obs))
    print(f"[{stem}] kernel: {gp.kernel_}")

    FLAT_LS = 50.0
    learned_ls = np.atleast_1d(gp.kernel_.k1.k2.length_scale)

    def decode_guarded(u_row):
        p = decode(from_unit(np.array(u_row)), space)
        for i, name in enumerate(param_names):
            if learned_ls[i] > FLAT_LS:
                p[name] = DEFAULTS[name]
        if schedule == "multiplicative" and "tau" in space:
            p["tau"] = max(p["tau"], TAU_MULTIPLICATIVE[0])
        return p

    topk = min(select_topk, len(y_obs))
    cand_idx = list(np.argsort(y_obs)[::-1][:topk])

    print(f"[{stem}] re-scoring top-{topk} on held-out ({select_seeds} seeds)")
    val_scores = []
    for ci in cand_idx:
        cand = decode_guarded(X_obs[ci])
        m = evaluateConfig(cand, X_hold, y_hold, model, constraint,
                epsilon, max_iter, is_CNN, device, n_workers, model_cls,
                constraint_cls, X_train_path, y_train_path, cons_path,
                atk_cls, method_str, schedule, seed=seed + 777,
                n_seeds=select_seeds, is_multi_cls=is_multi_cls,
                is_untargeted=is_untargeted, target_y=target_y_hold)["asr_mean"]
        val_scores.append(m)
        print(f"  cand #{ci+1}  graded={y_obs[ci]:.4f}  val_asr={m:.4f}")

    best_local = int(np.argmax(val_scores))
    best_idx = cand_idx[best_local]
    best_params = decode_guarded(X_obs[best_idx])
    best_params["schedule"] = schedule
    best_params["_meta"] = {"best_trial": int(best_idx) + 1,
        "best_graded": y_obs[best_idx], "best_val_asr": val_scores[best_local],
        "tuning_epsilon": epsilon, "dataset": dataset_name,
        "data_mode": data_mode, "objective": objective, "method": method_name,
        "select_topk": topk, "select_seeds": select_seeds}
    json_path = Path(output_dir) / f"{stem}_best_hparams.json"
    with open(json_path, "w") as f:
        json.dump(best_params, f, indent=2)
    print(f"[{stem}] picked #{best_idx+1}  val_asr={val_scores[best_local]:.4f}")
    return best_params


def parse_args():
    p = argparse.ArgumentParser(description="Bayesian HPO for CAPams")
    p.add_argument("--datasets", nargs="+", default=["SWaT"])
    p.add_argument("--data_modes", nargs="+", default=["binary", "multi"],
                   choices=["binary", "multi"])
    p.add_argument("--objectives", nargs="+", default=None,
                   choices=["untargeted", "targeted"])
    p.add_argument("--n_workers", type=int, default=int(0.5 * os.cpu_count()))
    p.add_argument("--epsilon", type=float, default=0.3)
    p.add_argument("--max_iter", type=int, default=300)
    p.add_argument("--n_samples", type=int, default=180)
    p.add_argument("--per_class", type=int, default=PER_CLASS_TARGET,
                   help="per-attack-class sample budget for multi")
    p.add_argument("--select_topk", type=int, default=5)
    p.add_argument("--select_seeds", type=int, default=10)
    p.add_argument("--n_test", type=int, default=50)
    p.add_argument("--n_hold", type=int, default=200)
    p.add_argument("--n_initial", type=int, default=20)
    p.add_argument("--n_trials", type=int, default=25)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--output_dir", type=str, default="hparam_results")
    p.add_argument("--methods", nargs="+", default=list(METHOD_REGISTRY))
    p.add_argument("--n_grid", type=int, default=10,
                   help="grid points for alpha-only methods (BBBA)")
    p.add_argument("--tune_epsilons", type=float, nargs="+", default=[0.15, 0.25, 0.35])
    p.add_argument("--tune_epsilons_targeted", type=float, nargs="+", default=None,
                   help="epsilon list for targeted multi; falls back to "
                        "--tune_epsilons if unset")
    p.add_argument("--schedule", type=str, default="multiplicative",
                   choices=["additive", "multiplicative"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n_seeds", type=int, default=3)
    return p.parse_args()


def _size_samples(dataset, data_mode, objective, args):
    if data_mode == "binary":
        return args.n_samples, args.n_hold
    k = N_ATTACK_CLASSES[dataset]
    budget = args.per_class * k
    if objective == "targeted":
        return budget, args.per_class * k
    return budget, args.n_hold


if __name__ == "__main__":
    args = parse_args()
    for space in (CAP_SPACE, CBBA_SPACE, PBBA_SPACE):
        apply_schedule(space, args.schedule)

    for dataset in args.datasets:
        for data_mode in args.data_modes:
            if dataset in ["LCLD", "WADI"] and data_mode == "multi":
                continue
            if args.objectives is not None:
                objectives = args.objectives
            else:
                objectives = (["untargeted", "targeted"]
                              if data_mode == "multi" else ["untargeted"])

            for objective in objectives:
                if data_mode == "binary" and objective == "targeted":
                    continue
                tune_eps = (args.tune_epsilons_targeted
                            if objective == "targeted" and args.tune_epsilons_targeted
                            else args.tune_epsilons)
                n_train, n_hold = _size_samples(dataset, data_mode, objective, args)

                (X_train, y_train, X_test, y_test, X_hold, y_hold,
                 target_y_train, target_y_test, target_y_hold,
                 model, constraint, is_CNN, model_cls, output_dim,
                 constraint_cls, X_train_path, y_train_path,
                 cons_path) = loadDataset(dataset, n_train=n_train,
                        n_test=args.n_test, n_hold=n_hold, data_mode=data_mode,
                        objective=objective, seed=args.seed)

                make_pool(args.n_workers, model, constraint, constraint.feat_count,
                          output_dim, model_cls, constraint_cls, X_train_path,
                          y_train_path, cons_path, is_CNN)
                try:
                    for method_name in args.methods:
                        if method_name.startswith("bbba"):
                            gridTuneMethod(
                                dataset, method_name, X_train, y_train,
                                X_hold, y_hold, target_y_train, target_y_hold,
                                model, constraint, tune_eps, args.max_iter,
                                is_CNN, args.device, args.n_grid, args.output_dir,
                                args.n_workers, model_cls, constraint_cls,
                                X_train_path, y_train_path, cons_path,
                                args.schedule, seed=args.seed, n_seeds=args.n_seeds,
                                select_seeds=args.select_seeds,
                                data_mode=data_mode, objective=objective)
                        else:
                            dim = len(METHOD_REGISTRY[method_name][2])
                            n_init = max(args.n_initial, 5 * dim)
                            n_trials = max(args.n_trials, 20 * dim)
                            boTuneDataset(
                                dataset, method_name, X_train, y_train,
                                X_hold, y_hold, target_y_train, target_y_hold,
                                model, constraint, tune_eps, args.max_iter,
                                is_CNN, args.device, n_init, n_trials,
                                args.output_dir, args.n_workers, model_cls,
                                constraint_cls, X_train_path, y_train_path,
                                cons_path, args.schedule, seed=args.seed,
                                n_seeds=args.n_seeds, select_topk=args.select_topk,
                                select_seeds=args.select_seeds,
                                data_mode=data_mode, objective=objective)
                finally:
                    close_pool()
