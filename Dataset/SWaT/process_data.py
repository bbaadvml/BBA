import os
import sys
import torch
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import MinMaxScaler
import pickle
from sklearn.model_selection import train_test_split

sys.path.append(os.path.dirname(os.path.dirname(os.getcwd())))

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parents[1]

RAW_DIR = SCRIPT_DIR / "Dataset"
CSV_DIR = SCRIPT_DIR / "Dataset" / "CSVs"
MERGED_CSV = CSV_DIR / "Merged.csv"
TVT_DIR = SCRIPT_DIR / "TVTDataset"

SCALER_PATH = ROOT / "Models" / "SWaT" / "sc.pkl"
CONS_PATH = ROOT / "SavedVars" / "SWaT"

label_to_id = {"Attack": 0, "Normal": 1}

constraint6 = torch.tensor([1., 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1,
                            1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0,
                            0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1])

def convertExcelToCSV(input_dir_path, output_dir_path):
    file_list = []
    for _, _, files in os.walk(input_dir_path):
        for file_name in files:
            if file_name.endswith("xlsx"):
                file_list.append(file_name)
    for file_name in file_list:
        df = pd.read_excel(os.path.join(input_dir_path, file_name), index_col=False)
        outfile_name = file_name.split(".")[0] + ".csv"
        df.to_csv(os.path.join(output_dir_path, outfile_name), index=False)


def processCSVs(input_dir_path, output_dir_path):
    file_list = []
    for _, _, files in os.walk(input_dir_path):
        for file_name in files:
            if "Attack" in file_name or "Normal" in file_name:
                file_list.append(file_name)

    attack_df = pd.DataFrame()
    normal_df = pd.DataFrame()
    for file_name in file_list:
        if "Attack" in file_name:
            attack_df = pd.read_csv(os.path.join(input_dir_path, file_name), index_col=False)
        if "Normal" in file_name:
            normal_df = pd.read_csv(os.path.join(input_dir_path, file_name), index_col=False)

    attack_df.rename(columns={' MV101': 'MV101', ' AIT201': 'AIT201', ' MV201': 'MV201',
                              ' P201': 'P201', ' P202': 'P202', ' P204': 'P204',
                              ' MV303': 'MV303'}, inplace=True)
    print(attack_df.columns)
    print(normal_df.columns)

    attack_df["Attack_0/Normal_1"] = np.where(attack_df["Normal/Attack"] == "Normal", 1, 0)
    normal_df["Attack_0/Normal_1"] = np.where(normal_df["Normal/Attack"] == "Normal", 1, 0)
    attack_df.drop(columns=[" Timestamp", "Normal/Attack"], inplace=True)
    normal_df.drop(columns=[" Timestamp", "Normal/Attack"], inplace=True)

    df = pd.concat([attack_df, normal_df])
    os.makedirs(output_dir_path, exist_ok=True)
    df.to_csv(os.path.join(output_dir_path, "Merged.csv"), index=False)
    for file_name in file_list:
        if "Attack" in file_name:
            attack_df.to_csv(os.path.join(output_dir_path, file_name), index=False)
        if "Normal" in file_name:
            normal_df.to_csv(os.path.join(output_dir_path, file_name), index=False)


def generateTVTDataset(merged_csv_path, output_dir, cons_path):
    df = pd.read_csv(merged_csv_path, index_col=False).sample(frac=1)

    y = df.loc[:, 'Attack_0/Normal_1']
    print(np.unique(y, return_counts=True))
    print("Total samples in y = {}".format(len(y)))

    y = y.to_numpy()
    X = df.drop(columns=['Attack_0/Normal_1']).to_numpy()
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

    os.makedirs(output_dir, exist_ok=True)
    torch.save(X_t_train, os.path.join(output_dir, "X_t_train.pt"))
    torch.save(X_t_val, os.path.join(output_dir, "X_t_val.pt"))
    torch.save(X_t_test, os.path.join(output_dir, "X_t_test.pt"))
    torch.save(y_t_train, os.path.join(output_dir, "y_t_train.pt"))
    torch.save(y_t_val, os.path.join(output_dir, "y_t_val.pt"))
    torch.save(y_t_test, os.path.join(output_dir, "y_t_test.pt"))
    print(f"\nDataset saved to: {output_dir}")


def sampleCount():
    data_dir = TVT_DIR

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
    os.makedirs(CSV_DIR, exist_ok=True)
    convertExcelToCSV(str(RAW_DIR), str(CSV_DIR))
    processCSVs(str(CSV_DIR), str(CSV_DIR))
    generateTVTDataset(str(MERGED_CSV), str(TVT_DIR), str(CONS_PATH))
