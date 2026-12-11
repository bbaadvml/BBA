import os
import json
import numpy as np
import pandas as pd
from pathlib import Path
import argparse


def loadSummaryCSV(results_dir, dataset, arch, n_runs):
    dfs = []
    for run in range(n_runs):
        csv_path = os.path.join(results_dir, dataset, arch, f"run{run}", "attack_summary.csv")
        if os.path.exists(csv_path):
            df = pd.read_csv(csv_path)
            df["run"] = run
            df["arch"] = arch
            dfs.append(df)
        else:
            print(f"Warning: missing {csv_path}")
    if not dfs:
        print(f"{dataset}/{arch} has no availabe attack result")
    return pd.concat(dfs, ignore_index=True) if dfs else None


def aggregateScalarMetrics(df):
    group_cols = ["dataset", "arch", "method", "epsilon"]
    metric_cols = ["asr", "pseudo_asr", "n_queries", "best_asr_iter",
                   "is_mclf", "is_sat_h", "is_sat_g", "is_norm", "is_feas"]
    rows = []
    for keys, group in df.groupby(group_cols):
        row = dict(zip(group_cols, keys))
        for col in metric_cols:
            if col not in group.columns:
                continue
            per_run = group.groupby("run")[col].mean()
            row[f"{col}_mean"] = per_run.mean()
            row[f"{col}_std"] = per_run.std()
        rows.append(row)
    return pd.DataFrame(rows)


def loadMethodLogs(results_dir, dataset, arch, method_name, n_runs):
    all_runs = []
    for run in range(n_runs):
        json_path = os.path.join(results_dir, dataset, arch, f"run{run}", f"{method_name}.json")
        if os.path.exists(json_path):
            with open(json_path, 'r') as f:
                all_runs.append(json.load(f))
        else:
            print(f"Warning: missing {json_path}")
    return all_runs


def aggregateMethodLogs(all_runs):
    curve_keys = set()
    for run_samples in all_runs:
        for sample in run_samples:
            curve_keys.update(k for k, v in sample.items() if isinstance(v, list))

    epsilons = set()
    for run_samples in all_runs:
        for sample in run_samples:
            if "epsilon" in sample:
                epsilons.add(sample["epsilon"])

    final = {}
    for eps in epsilons:
        runs_mean_curves = []

        for run_samples in all_runs:
            eps_samples = [s for s in run_samples if s.get("epsilon") == eps]

            run_curves = {}
            for key in curve_keys:
                sample_curves = [s[key] for s in eps_samples
                                 if key in s and isinstance(s[key], list)]
                if sample_curves:
                    run_curves[key] = np.mean(sample_curves, axis=0)
            runs_mean_curves.append(run_curves)

        eps_final = {}
        for key in curve_keys:
            run_vals = [rc[key] for rc in runs_mean_curves if key in rc]
            if run_vals:
                eps_final[key] = {
                    "mean": np.mean(run_vals, axis=0).tolist(),
                    "std": np.std(run_vals, axis=0).tolist(),
                }
        final[eps] = eps_final

    return final


def getMethodNames(results_dir, dataset, arch, n_runs):
    methods = set()
    for run in range(n_runs):
        run_dir = Path(results_dir) / dataset / arch / f"run{run}"
        for f in run_dir.glob("*.json"):
            methods.add(f.stem)
    return list(methods)


def parseArgs():
    p = argparse.ArgumentParser()
    p.add_argument("--results_dir", type=str,
                   default=os.path.join(os.getcwd(), "Results", "x"))
    p.add_argument("--arch", nargs="+", default=["mlp", "cnn"])
    p.add_argument("--n_runs", type=int, default=3)
    p.add_argument("--datasets", nargs="+", default=["IDS", "IoMT", "LCLD"])
    return p.parse_args()


def main():
    args = parseArgs()
    results_dir = args.results_dir
    n_runs = args.n_runs

    all_dfs = []
    all_logs = {}

    for dataset in args.datasets:
        for arch in args.arch:
            df = loadSummaryCSV(results_dir, dataset, arch, n_runs)
            if df is not None:
                all_dfs.append(df)

            method_names = getMethodNames(results_dir, dataset, arch, n_runs)
            for method_name in method_names:
                key = f"{dataset}_{arch}_{method_name}"
                all_runs = loadMethodLogs(results_dir, dataset, arch, method_name, n_runs)
                if all_runs:
                    all_logs[key] = aggregateMethodLogs(all_runs)

    if all_dfs:
        df_all = pd.concat(all_dfs, ignore_index=True)
        summary_df = aggregateScalarMetrics(df_all)
        summary_path = os.path.join(results_dir, "attack_summary.csv")
        summary_df.to_csv(summary_path, index=False)
        print(f"Summary saved to {summary_path}")
        print(summary_df.to_string())

    curves_path = os.path.join(results_dir, "method_logs.json")
    with open(curves_path, 'w') as f:
        json.dump(all_logs, f)
    print(f"Curves saved to {curves_path}")


if __name__ == "__main__":
    main()
