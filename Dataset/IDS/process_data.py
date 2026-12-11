import os
import sys
import torch
import numpy as np
import pandas as pd
import multiprocessing
from pathlib import Path
from sklearn.preprocessing import MinMaxScaler
import pickle
from sklearn.model_selection import train_test_split

sys.path.append(str(Path(__file__).resolve().parents[2]))

from Code.Constraints.IDS.IDS import IDSConstraints


SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parents[1]

ORIGINAL_DIR = SCRIPT_DIR / "Dataset" / "Original"
MERGED_DIR = SCRIPT_DIR / "Dataset" / "MergedCSV"
TVT_DIR = SCRIPT_DIR / "TVTDataset"

SCALER_PATH = ROOT / "Code" / "Models" / "IDS" / "sc.pkl"
CONS_PATH = ROOT / "Code" /"SavedVars" / "IDS"

label_to_id = {"Attack": 0, "Benign": 1}

def readCSV(filename):
    df = pd.read_csv(filename, index_col=False)
    df["label"] = np.where(df["Label"].str.contains("Benign"), 1, 0)
    drop_columns=['Flow ID', 'Src IP', 'Src Port', 'Dst IP', 'Dst Port',
                  'Protocol', 'Timestamp', 'Label']
    for col in drop_columns:
        if col in df.columns:
            df.drop(columns = [col], inplace=True)
    df.dropna(axis=0, how="any", ignore_index=True, inplace=True)
    df.drop_duplicates(inplace=True)
    df = df.apply(pd.to_numeric, errors ='coerce')
    cols = df.columns
    X = df.to_numpy()
    X_new = X[np.isfinite(X).all(axis=1)]
    return pd.DataFrame(data=X_new, columns=cols)


def mergeCSVs(csv_dir_path, output_dir_path):
    csv_file_list = []
    for _, dirs, files in os.walk(csv_dir_path):
        for filename in files:
            if "csv" in filename:
                csv_file_list.append(os.path.join(csv_dir_path, filename))
    with multiprocessing.Pool(os.cpu_count()-4) as pool:
        results = pool.map(readCSV, csv_file_list)
    df_merged = pd.concat([result for result in results], axis=0)
    df_merged.drop_duplicates(inplace=True)
    df_merged.to_csv(os.path.join(output_dir_path, "merged.csv"), index=False)


def generateTVTDataset(merged_csv_path, output_dir, cons_path):
    merged_df = pd.read_csv(merged_csv_path, index_col=False).sample(frac=1)

    y = merged_df.loc[:, 'label']
    print(np.unique(y, return_counts=True))
    print("Total samples in y = {}".format(len(y)))

    y = y.to_numpy()
    X = merged_df.drop(columns=['label']).to_numpy()
    X_train, X_temp, y_train, y_temp = train_test_split(
            X, y, test_size=0.30, random_state=1, stratify=y)
    X_test, X_val, y_test, y_val = train_test_split(
            X_temp, y_temp, test_size=0.50, random_state=1, stratify=y_temp)

    sc = MinMaxScaler()
    X_train = sc.fit_transform(X_train)
    X_test = sc.transform(X_test)
    X_val = sc.transform(X_val)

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
    torch.save(X_t_test, os.path.join(output_dir, "X_t_test.pt"))
    torch.save(y_t_train, os.path.join(output_dir, "y_t_train.pt"))
    torch.save(y_t_val, os.path.join(output_dir, "y_t_val.pt"))
    torch.save(y_t_test, os.path.join(output_dir, "y_t_test.pt"))
    print(f"\nDataset saved to: {output_dir}")


def sampleCount():
    data_dir = os.path.join(os.getcwd(), "Dataset", "TVTDataset")

    X_t_train = torch.load(os.path.join(data_dir, "X_t_train.pt"))
    X_t_val = torch.load(os.path.join(data_dir, "X_t_val.pt"))
    X_t_test = torch.load(os.path.join(data_dir, "X_t_test.pt"))

    print("Train dataset size = {}".format(X_t_train.shape))
    print("Val dataset size = {}".format(X_t_val.shape))
    print("Test dataset size = {}".format(X_t_test.shape))

    y_t_train = torch.load(os.path.join(data_dir, "y_t_train.pt"))
    y_t_val = torch.load(os.path.join(data_dir, "y_t_val.pt"))
    y_t_test = torch.load(os.path.join(data_dir, "y_t_test.pt"))

    print("Train dataset size = {}".format(torch.unique(y_t_train, return_counts=True)))
    print("Val dataset size = {}".format(torch.unique(y_t_val, return_counts=True)))
    print("Test dataset size  = {}".format(torch.unique(y_t_test, return_counts=True)))


def printColIdx(merged_file_path):
    df = pd.read_csv(merged_file_path, nrows=2)
    for i, col in enumerate(df.columns):
        print(i, col)


if __name__ == "__main__":
    os.makedirs(MERGED_DIR, exist_ok=True)
    mergeCSVs(str(ORIGINAL_DIR), str(MERGED_DIR))
    merged_file = os.path.join(str(MERGED_DIR), "merged.csv")
    generateTVTDataset(merged_file, str(TVT_DIR), str(CONS_PATH))
