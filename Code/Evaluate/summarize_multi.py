import os
import pandas as pd
from pathlib import Path
import argparse


def loadRunCSVs(results_dir, n_runs):
    dfs = []
    for split in ["Tar", "UnTar"]:
        for run in range(n_runs):
            csv_path = Path(results_dir) / split / f"run{run}" / "attack_summary.csv"
            if csv_path.exists():
                df = pd.read_csv(csv_path)
                dfs.append(df)
            else:
                print(f"Warning: missing {csv_path}")

    if not dfs:
        raise FileNotFoundError(f"No run CSVs found under {results_dir}")

    return pd.concat(dfs, ignore_index=True)


def aggregateScalarMetrics(df):
    group_cols  = ["dataset", "method", "epsilon", "is_untar"]
    metric_cols = ["asr", "pseudo_asr", "is_mclf", "is_sat_h",
                   "is_sat_g", "is_norm", "is_feas"]

    per_run = df.groupby(["run"] + group_cols)[metric_cols].mean().reset_index()

    rows = []
    for keys, group in per_run.groupby(group_cols):
        row = dict(zip(group_cols, keys))
        for col in metric_cols:
            row[f"{col}_mean"] = group[col].mean()
            row[f"{col}_std"]  = group[col].std()
        rows.append(row)

    return pd.DataFrame(rows)


def parseArgs():
    p = argparse.ArgumentParser()
    p.add_argument("--results_dir", type=str,
                   default=os.path.join(os.getcwd(), "Results", "x_multi"),
                   help="Root directory containing run0/, run1/, ... subdirectories.")
    p.add_argument("--n_runs", type=int, default=3)
    return p.parse_args()


def main():
    args = parseArgs()
    results_dir = args.results_dir

    print(f"Loading CSVs from {results_dir} ({args.n_runs} runs)...")
    df = loadRunCSVs(results_dir, args.n_runs)
    print(f"Loaded {len(df)} rows across {df['run'].nunique()} run(s).")

    summary_df = aggregateScalarMetrics(df)

    out_path = Path(results_dir) / "attack_summary.csv"
    summary_df.to_csv(out_path, index=False)
    print(f"\nSummary saved to {out_path}")
    print(summary_df.to_string())


if __name__ == "__main__":
    main()
