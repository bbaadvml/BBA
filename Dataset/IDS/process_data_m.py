import os
import sys
import json
import torch
import pickle
import numpy as np
import pandas as pd
import multiprocessing
from pathlib import Path
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split

sys.path.append(str(Path(__file__).resolve().parents[2]))
from Code.Constraints.IDS.IDS import IDSConstraints


SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parents[1]

ORIGINAL_DIR = SCRIPT_DIR / "Dataset" / "Original"
MERGED_DIR = SCRIPT_DIR / "Dataset" / "MergedCSV_Multi"
TVT_DIR = SCRIPT_DIR / "TVTDataset_Multi"

SCALER_PATH = ROOT / "Code" / "Models" / "IDS" / "Multi" / "sc.pkl"
CONS_PATH = ROOT / "Code" /"SavedVars" / "IDS_Multi"


merge_map = {
    "Benign": "Benign",

    "DDoS attacks-LOIC-HTTP": "DDoS-LOIC-HTTP",
    "DDOS attack-LOIC-HTTP":  "DDoS-LOIC-HTTP",

    "DDOS attack-HOIC": "DDoS-HOIC",

    "DoS attacks-Hulk": "DoS-Hulk",
    "DoS attacks-GoldenEye": "DoS-GoldenEye",
    "DoS attacks-Slowloris": "DoS-Slowloris",

    "SSH-Bruteforce": "BruteForce-SSH",

    "Bot": "Bot",
}

label_to_id = {
    "Benign": 0,
    "Bot": 1,
    "BruteForce-SSH": 2,
    "DDoS-HOIC": 3,
    "DDoS-LOIC-HTTP": 4,
    "DoS-GoldenEye": 5,
    "DoS-Hulk": 6,
    "DoS-Slowloris": 7,
}


def readCSV(filename):
    df = pd.read_csv(filename, index_col=False)
    drop_columns = ["Flow ID", "Src IP", "Src Port", "Dst IP",
                    "Dst Port", "Protocol", "Timestamp"]
    for col in drop_columns:
        if col in df.columns:
            df.drop(columns=[col], inplace=True)
    df.dropna(axis=0, how="any", ignore_index=True, inplace=True)
    df.drop_duplicates(inplace=True, ignore_index=True)
    Label = df["Label"]
    df.drop(columns=["Label"], inplace=True)
    cols = df.columns
    df = df.apply(pd.to_numeric, errors="coerce")
    X = df.to_numpy()
    is_finite = np.isfinite(X).all(axis=1)
    X = X[is_finite]
    Label = Label[is_finite].reset_index(drop=True)
    df = pd.DataFrame(data=X, columns=cols)
    df["Label"] = Label.astype(str).str.strip()
    return df


def mergeCSVs(csv_dir_path, output_dir_path):
    csv_files = [os.path.join(csv_dir_path, f)
            for _, _, files in os.walk(csv_dir_path)
            for f in files if f.endswith(".csv")
    ]
    with multiprocessing.Pool(os.cpu_count() - 4) as pool:
        results = pool.map(readCSV, csv_files)

    df = pd.concat(results, axis=0, ignore_index=True)
    df.drop_duplicates(inplace=True, ignore_index=True)
    df["Label_merged"] = df["Label"].map(merge_map).fillna("Other")
    df = df[df["Label_merged"] != "Other"].reset_index(drop=True)
    df["Label_id"] = df["Label_merged"].map(label_to_id)

    print("\nRaw counts per class (before constraint filtering):")
    print(df.groupby(["Label_merged", "Label_id"]).size()
            .reset_index(name="count").to_string(index=False))

    with open(os.path.join(SCRIPT_DIR, "label_to_id.json"), "w") as f:
        json.dump(label_to_id, f, indent=4)

    df.to_csv(os.path.join(output_dir_path, "merged.csv"), index=False)


def generateTVTDataset(merged_csv_path, output_dir, cons_path):
    df = pd.read_csv(merged_csv_path, index_col=False)

    y = df["Label_id"].to_numpy().astype(np.int64)
    df.drop(columns=["Label", "Label_merged", "Label_id"], inplace=True)
    X = df.to_numpy()

    id_to_label = {v: k for k, v in label_to_id.items()}
    unique, counts = np.unique(y, return_counts=True)
    for uid, cnt in zip(unique, counts):
        print(f"  {id_to_label.get(int(uid), uid):>22}: {cnt:>6}")

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=1, stratify=y)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=1, stratify=y_temp)

    sc = MinMaxScaler()
    X_train = sc.fit_transform(X_train)
    X_val = sc.transform(X_val)
    X_test = sc.transform(X_test)

    os.makedirs(SCALER_PATH.parent, exist_ok=True)
    with open(SCALER_PATH, "wb") as f:
        pickle.dump(sc, f)
    print(f"\nScaler saved to: {SCALER_PATH}")

    X_t_train = torch.from_numpy(X_train.astype(np.float32))
    X_t_val = torch.from_numpy(X_val.astype(np.float32))
    X_t_test = torch.from_numpy(X_test.astype(np.float32))
    y_t_train = torch.from_numpy(y_train).long()
    y_t_val = torch.from_numpy(y_val).long()
    y_t_test = torch.from_numpy(y_test).long()

    torch.save(X_t_train, os.path.join(output_dir, "X_t_train.pt"))
    torch.save(X_t_val, os.path.join(output_dir, "X_t_val.pt"))
    torch.save(X_t_test,os.path.join(output_dir, "X_t_test.pt"))
    torch.save(y_t_train, os.path.join(output_dir, "y_t_train.pt"))
    torch.save(y_t_val, os.path.join(output_dir, "y_t_val.pt"))
    torch.save(y_t_test, os.path.join(output_dir, "y_t_test.pt"))
    print(f"\nDataset saved to: {output_dir}")


if __name__ == "__main__":
    os.makedirs(MERGED_DIR, exist_ok=True)

    mergeCSVs(str(ORIGINAL_DIR), str(MERGED_DIR))
    merged_file = os.path.join(str(MERGED_DIR), "merged.csv")
    generateTVTDataset(merged_file, str(TVT_DIR), str(CONS_PATH))
