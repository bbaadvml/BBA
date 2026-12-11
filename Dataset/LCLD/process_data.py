import os
import torch
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import MinMaxScaler
import pickle
from sklearn.model_selection import train_test_split


SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parents[1]

PROCESSED_CSV = SCRIPT_DIR / "Dataset" / "processed.csv"
TVT_DIR = SCRIPT_DIR / "TVTDataset"
SCALER_PATH  = ROOT / "Code" / "Models" / "LCLD" / "sc.pkl"
SAVEDVARS_DIR = ROOT / "Code" / "SavedVars" / "LCLD"


def processFiles(accepted_csv):
    loans = pd.read_csv(accepted_csv, index_col=False, low_memory=False)
    loans = loans.loc[loans['loan_status'].isin(['Fully Paid', 'Charged Off'])]

    keep_list = ['addr_state', 'annual_inc', 'application_type', 'dti',
            'earliest_cr_line', 'emp_length', 'emp_title', 'fico_range_high',
            'fico_range_low', 'grade', 'home_ownership', 'id', 'initial_list_status',
            'installment', 'int_rate', 'issue_d', 'loan_amnt', 'loan_status',
            'mort_acc', 'open_acc', 'pub_rec', 'pub_rec_bankruptcies', 'purpose',
            'revol_bal', 'revol_util', 'sub_grade', 'term', 'title', 'total_acc',
            'verification_status', 'zip_code']
    drop_list = [col for col in loans.columns if col not in keep_list]
    print(drop_list)

    loans.drop(labels=drop_list, axis=1, inplace=True)
    loans.drop('id', axis=1, inplace=True)
    loans['term'] = loans['term'].apply(lambda s: np.int8(s.split()[0]))
    loans.drop('sub_grade', axis=1, inplace=True)
    loans.drop(labels='emp_title', axis=1, inplace=True)
    loans.drop('title', axis=1, inplace=True)
    loans.drop(labels=['zip_code', 'addr_state'], axis=1, inplace=True)
    loans['emp_length'] = loans['emp_length'].replace(
            {'10+ years': '10 years', '< 1 year': '0 years'})

    def emp_length_to_int(s):
        if pd.isnull(s):
            return s
        else:
            return np.int8(s.split()[0])

    loans['emp_length'] = loans['emp_length'].apply(emp_length_to_int)
    loans['home_ownership'] = loans['home_ownership'].replace(['NONE', 'ANY'], 'OTHER')
    loans['earliest_cr_line'] = pd.to_datetime(loans['earliest_cr_line'
            ].fillna('1900-01-01')).apply(lambda x: int(x.strftime('%Y%m')))
    loans['earliest_cr_line'] = loans['earliest_cr_line'].replace({190001: np.nan})
    loans['issue_d'] = pd.to_datetime(loans['issue_d']).apply(lambda x: int(x.strftime('%Y%m')))
    loans['fico_score'] = 0.5 * loans['fico_range_low'] + 0.5 * loans['fico_range_high']
    loans.drop(['fico_range_high', 'fico_range_low'], axis=1, inplace=True)

    loans['grade'] = loans['grade'].map({"A":1,"B":2,"C":3,"D":4,"E":5,"F":6,"G":7})

    loans = pd.get_dummies(loans, columns=['initial_list_status', 'application_type'],
                           drop_first=True)

    def date_feature_to_month(df, feature):
        return (df[feature] / 100).apply(np.floor) * 12 + (df[feature] % 100)

    def ratio_pub_rec_pub_rec_bankruptcies(pub_rec_bankruptcies, pub_rec):
        if pub_rec > 0:
            return pub_rec_bankruptcies / pub_rec
        else:
            return -1

    loans['ratio_loan_amnt_annual_inc'] = loans['loan_amnt'] / loans['annual_inc']
    loans['ratio_open_acc_total_acc'] = loans['open_acc'] / loans['total_acc']
    loans['diff_issue_d_earliest_cr_line'] = date_feature_to_month(loans, 'issue_d') \
            - date_feature_to_month(loans, 'earliest_cr_line')
    loans['ratio_pub_rec_diff_issue_d_earliest_cr_line'] = loans['pub_rec'] /\
            loans['diff_issue_d_earliest_cr_line']
    loans['ratio_pub_rec_bankruptcies_diff_issue_d_earliest_cr_line'] = \
            loans['pub_rec_bankruptcies'] / loans['diff_issue_d_earliest_cr_line']
    loans['ratio_pub_rec_bankruptcies_pub_rec'] = loans.apply(
        lambda x: ratio_pub_rec_pub_rec_bankruptcies(
            x.pub_rec_bankruptcies, x.pub_rec), axis=1)

    loans = pd.get_dummies(loans, columns=['home_ownership',
                'verification_status', 'purpose'], drop_first=False)

    loans['charged_off'] = (loans['loan_status'] == 'Charged Off').apply(np.uint8)
    loans.drop('loan_status', axis=1, inplace=True)

    loans.replace([np.inf, -np.inf], np.nan, inplace=True)
    loans.dropna(inplace=True)

    print('Saving dataset', loans.shape)
    print(loans.columns)
    total_nans = loans.isna().sum().sum()
    print(total_nans)
    loans.to_csv(PROCESSED_CSV, index=False)


def TVTDataset(merged_file_path):
    merged_df = pd.read_csv(merged_file_path, index_col=False)
    merged_df["charged_off"] = merged_df["charged_off"].apply(
            lambda x: 0 if x > 0 else 1)
    y = merged_df["charged_off"].to_numpy()
    merged_df.drop(columns=["charged_off"], inplace=True)
    min_max_df = pd.DataFrame({
        'min': merged_df.apply(lambda col: col.astype(int)
                               if col.dtype == bool else col).min(),
        'max': merged_df.apply(lambda col: col.astype(int)
                               if col.dtype == bool else col).max()
    })
    X = merged_df.to_numpy()
    X_train, X_temp, y_train, y_temp = train_test_split(
            X, y, test_size=0.3, random_state=1, stratify=y)
    X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp, test_size=0.5, random_state=1, stratify=y_temp)

    sc = MinMaxScaler()
    X_train_np = sc.fit_transform(X_train)
    X_val_np = sc.transform(X_val)
    X_test_np = sc.transform(X_test)

    os.makedirs(SCALER_PATH.parent, exist_ok=True)
    with open(SCALER_PATH, "wb") as f:
        pickle.dump(sc, f)

    X_t_train = torch.from_numpy(X_train_np.astype(np.float32))
    X_t_val = torch.from_numpy(X_val_np.astype(np.float32))
    X_t_test = torch.from_numpy(X_test_np.astype(np.float32))
    y_t_train = torch.from_numpy(y_train).long()
    y_t_val = torch.from_numpy(y_val).long()
    y_t_test = torch.from_numpy(y_test).long()

    os.makedirs(TVT_DIR, exist_ok=True)
    torch.save(X_t_train, os.path.join(TVT_DIR, "X_t_train.pt"))
    torch.save(X_t_val, os.path.join(TVT_DIR, "X_t_val.pt"))
    torch.save(X_t_test, os.path.join(TVT_DIR, "X_t_test.pt"))
    torch.save(y_t_train, os.path.join(TVT_DIR, "y_t_train.pt"))
    torch.save(y_t_val, os.path.join(TVT_DIR, "y_t_val.pt"))
    torch.save(y_t_test, os.path.join(TVT_DIR, "y_t_test.pt"))
    os.makedirs(SAVEDVARS_DIR, exist_ok=True)
    min_max_df.to_csv(os.path.join(SAVEDVARS_DIR, "feat_min_max.csv"))


def readCols(processed_csv):
    df = pd.read_csv(processed_csv, index_col=False)
    i = 0
    for col in df.columns:
        print(i, col)
        i += 1


def regenerate_feat_min_max():
    df = pd.read_csv(PROCESSED_CSV, index_col=False)
    df.drop(columns=["charged_off"], inplace=True)
    min_max_df = pd.DataFrame({
        'min': df.apply(lambda col: col.astype(int) if col.dtype == bool else col).min(),
        'max': df.apply(lambda col: col.astype(int) if col.dtype == bool else col).max()
    })
    min_max_df.to_csv(os.path.join(SAVEDVARS_DIR, "feat_min_max.csv"))
    print(f"Saved to {SAVEDVARS_DIR}/feat_min_max.csv")



if __name__ == "__main__":
    accepted_csv = SCRIPT_DIR / "Dataset" / "accepted_2007_to_2018Q4.csv"

    processFiles(str(accepted_csv))
    TVTDataset(str(PROCESSED_CSV))
