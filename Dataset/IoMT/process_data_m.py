import os
import re
import sys
import torch
import numpy as np
import pandas as pd
import json
import multiprocessing
import pickle
from pathlib import Path
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split

sys.path.append(str(Path(__file__).resolve().parents[2]))
from Code.Constraints.IoMT.IoMT import IoMTConstraints


SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parents[1]

ORIGINAL_DIR = SCRIPT_DIR / "Dataset" / "Original"
MERGED_DIR = SCRIPT_DIR / "Dataset" / "MergedCSV_Multi"
TVT_DIR = SCRIPT_DIR / "TVTDataset_Multi"

SCALER_PATH  = ROOT / "Code" / "Models" / "IoMT" / "Multi" / "sc.pkl"
CONS_PATH = ROOT / "Code" / "SavedVars" / "IoMT_Multi"


def normaliseLabel(raw):
    s = re.sub(r'_(train|test)$', '', raw.strip(), flags=re.IGNORECASE)
    s = re.sub(r'\d+$', '', s)
    return s


label_to_id = {
    "Benign": 0,
    "TCP_IP-DDoS-UDP": 1,
    "TCP_IP-DDoS-ICMP": 2,
    "TCP_IP-DDoS-TCP": 3,
    "TCP_IP-DDoS-SYN": 4,
    "TCP_IP-DoS-SYN": 5,
    "MQTT-DDoS-Connect_Flood": 6,
    "MQTT-DDoS-Publish_Flood": 7,
    "MQTT-DoS-Connect_Flood": 8,
    "MQTT-DoS-Publish_Flood": 9,
    "MQTT-Malformed_Data": 10,
    "Recon-Port_Scan": 11,
    "Recon-OS_Scan": 12,
    "Recon-VulScan": 13,
    "Recon-Ping_Sweep": 14,
    "ARP_Spoofing": 15,
}


LABEL_NORMALISE = {
    "TCP_IP-DoS-UDP": "TCP_IP-DDoS-UDP",
    "TCP_IP-DoS-ICMP": "TCP_IP-DDoS-ICMP",
    "TCP_IP-DoS-TCP": "TCP_IP-DDoS-TCP",
}

NUM_CLASSES = len(label_to_id)


def readCSV(filename):
    df = pd.read_csv(filename, index_col=False)

    drop_columns = [ "Flow ID", "Src IP", "Src Port", "Dst IP", "Dst Port",
        "Protocol", "Timestamp", "flow_id", "src_ip", "dst_ip", "timestamp",
    ]
    for col in drop_columns:
        if col in df.columns:
            df.drop(columns=[col], inplace=True)

    df.dropna(axis=0, how="any", ignore_index=True, inplace=True)
    df.drop_duplicates(inplace=True, ignore_index=True)

    label_col = next((c for c in df.columns if c.lower() == "label"), None)
    if label_col is None:
        raise ValueError(f"No label column in {filename}. Cols: {list(df.columns)}")

    raw_labels = df[label_col].copy()
    df.drop(columns=[label_col], inplace=True)

    cols = df.columns
    df = df.apply(pd.to_numeric, errors="coerce")
    X = df.to_numpy()
    is_finite = np.isfinite(X).all(axis=1)
    X = X[is_finite]
    raw_labels = raw_labels[is_finite].reset_index(drop=True)

    df = pd.DataFrame(data=X, columns=cols)
    df["Label_merged"] = raw_labels.astype(str).apply(normaliseLabel)
    df["Label_merged"] = df["Label_merged"].replace(LABEL_NORMALISE)
    return df


def mergeCSVs(csv_dir_path, output_dir_path):
    csv_files = [os.path.join(root, f)
        for root, _, files in os.walk(csv_dir_path)
        for f in files if f.endswith(".csv")
    ]
    print(f"Merging {len(csv_files)} CSV file(s)...")
    with multiprocessing.Pool(max(1, os.cpu_count() - 4)) as pool:
        results = pool.map(readCSV, csv_files)

    df = pd.concat(results, axis=0, ignore_index=True)
    df.drop_duplicates(inplace=True, ignore_index=True)

    before = len(df)
    df = df[df["Label_merged"].isin(label_to_id)].reset_index(drop=True)
    dropped = before - len(df)
    if dropped:
        print(f"  [warn] dropped {dropped:,} rows with unrecognised labels")

    df["Label_id"] = df["Label_merged"].map(label_to_id)

    print("\nRaw counts per class (before constraint filtering):")
    summary = (df.groupby(["Label_merged", "Label_id"])
                 .size()
                 .reset_index(name="count")
                 .sort_values("Label_id"))
    print(summary.to_string(index=False))

    with open(SCRIPT_DIR / "label_to_id_iomt.json", "w") as f:
        json.dump(label_to_id, f, indent=4)

    os.makedirs(output_dir_path, exist_ok=True)
    out_csv = os.path.join(output_dir_path, "merged.csv")
    df.to_csv(out_csv, index=False)
    print(f"\nMerged CSV saved to: {out_csv}")
    return df


def generateTVTDataset(merged_csv_path, output_dir, cons_path):

    df = pd.read_csv(merged_csv_path, index_col=False)
    df["Label_merged"] = df["Label_merged"].replace(LABEL_NORMALISE)

    y = df["Label_id"].to_numpy().astype(np.int64)
    df.drop(columns=["Label_merged", "Label_id"], inplace=True)
    df = df.select_dtypes(include=[np.number])
    X = df.to_numpy()

    id_to_label = {v: k for k, v in label_to_id.items()}
    unique, counts = np.unique(y, return_counts=True)
    print("\nClass distribution in merged CSV:")
    for uid, cnt in zip(unique, counts):
        print(f"  {id_to_label.get(int(uid), uid):>30}: {cnt:>10,}")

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

    print("\nFinal dataset after constraint filtering:")
    for split_name, yt in [("train", y_t_train), ("val", y_t_val), ("test", y_t_test)]:
        counts = torch.bincount(yt, minlength=NUM_CLASSES)
        count_str = "  ".join(
            f"{id_to_label[i]}={counts[i].item()}" for i in range(NUM_CLASSES))
        print(f"  {split_name}: {count_str}")

    torch.save(X_t_train, os.path.join(output_dir, "X_t_train.pt"))
    torch.save(X_t_val, os.path.join(output_dir, "X_t_val.pt"))
    torch.save(X_t_test, os.path.join(output_dir, "X_t_test.pt"))
    torch.save(y_t_train, os.path.join(output_dir, "y_t_train.pt"))
    torch.save(y_t_val, os.path.join(output_dir, "y_t_val.pt"))
    torch.save(y_t_test, os.path.join(output_dir, "y_t_test.pt"))
    print(f"\nDataset saved to: {output_dir}")



if __name__ == "__main__":
    os.makedirs(MERGED_DIR, exist_ok=True)
    mergeCSVs(str(ORIGINAL_DIR), str(MERGED_DIR))
    merged_file = os.path.join(str(MERGED_DIR), "merged.csv")
    generateTVTDataset(merged_file, str(TVT_DIR), str(CONS_PATH))
