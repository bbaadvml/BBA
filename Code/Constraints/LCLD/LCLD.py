import os
import sys
import torch
import pandas as pd
from pathlib import Path
sys.path.append(os.path.dirname(os.path.dirname(os.getcwd())))
from Constraints.constraint import Constraints
from torch.utils.data import DataLoader


class LCLDConstraints(Constraints):

    def __init__(self, X_train_path, y_train_path, cons_var_path):
        self.X_train_path = X_train_path
        self.y_train_path = y_train_path
        self.cons_var_path = cons_var_path

        y = torch.load(y_train_path)
        self.n_classes = len(y.unique())
        self.is_binary = self.n_classes == 2
        self.benign_label = 1 if self.is_binary else 0

        pseudo_feat_path = os.path.join(self.cons_var_path, "pseudo_feat.pt")
        feat_mask_path = os.path.join(self.cons_var_path, "feat_mask.pt")
        if not os.path.exists(pseudo_feat_path):
            if not os.path.exists(self.cons_var_path):
                os.makedirs(self.cons_var_path)
            self._get_pseudo_cat_feat()

        import pickle
        current_dir = os.path.dirname(os.path.abspath(__file__))
        root_dir = os.path.dirname(os.path.dirname(current_dir))
        scaler_path = os.path.join(root_dir, "Models", "LCLD", "sc.pkl")
        with open(scaler_path, "rb") as f: sc = pickle.load(f)
        self.feat_min = torch.tensor(sc.data_min_, dtype=torch.float32)
        self.feat_max = torch.tensor(sc.data_max_, dtype=torch.float32)

        self.pseudo_feat = torch.load(pseudo_feat_path)
        self.feat_mask = torch.load(feat_mask_path)
        self.feat_count = self.feat_mask.shape[0]

        self.lcons_count = 2
        self.nlcons_count = 8
        self.slack_h = torch.tensor([1e-2, 2e-4])
        self.slack_g = torch.tensor([1e-2, 1e-4, 1e-2, 1e-2, 1e-2, 1e-2, 1e-2, 1e-2])
        self._load_h_vars()


    def to_device(self, device):
        self.device = device
        self.A_l = self.A_l.to(device)
        self.b_l = self.b_l.to(device)
        self.feat_mask = self.feat_mask.to(device)
        self.feat_min = self.feat_min.to(device)
        self.feat_max = self.feat_max.to(device)
        self.slack_h = self.slack_h.to(device)
        self.slack_g = self.slack_g.to(device)


    def _get_feat_min_max(self, path):
        project_dir = Path(__file__).resolve().parent.parent.parent.parent
        processed_csv = project_dir / "Dataset" / "LCLD" / "Dataset" / "processed.csv"
        df = pd.read_csv(processed_csv, index_col=False)
        df.drop(columns=["charged_off"], inplace=True)
        min_max_df = pd.DataFrame({
            'min': df.apply(lambda col: col.astype(int)
                    if col.dtype == bool else col).min(),
            'max': df.apply(lambda col: col.astype(int)
                    if col.dtype == bool else col).max()
        })
        min_max_df.to_csv(path)


    def _get_h_vars(self, A_l_path, b_l_path, A_lX_mean_path, A_lX_std_path):
        r = self.feat_max - self.feat_min
        m = self.feat_min
        n = self.feat_count
        rows, bs = [], []

        def orig_ineq(coeffs_orig, b_orig=0.0):
            v = torch.zeros(n)
            rhs = b_orig
            for i, c in coeffs_orig.items():
                v[i] = c * r[i].item()
                rhs -= c * m[i].item()
            norm = max(v.abs().max().item(), abs(rhs), 1.0)
            rows.append((v / norm).unsqueeze(0))
            bs.append(torch.tensor([rhs / norm]))

        orig_ineq({10:  1, 14: -1})
        orig_ineq({16:  1, 11: -1})

        A_l = torch.cat(rows, dim=0)
        b_l = torch.cat(bs,   dim=0)
        self.A_l = A_l
        self.b_l = b_l

        X_t_train = torch.load(self.X_train_path)
        y_t_train = torch.load(self.y_train_path)
        X_benign = X_t_train[y_t_train == self.benign_label]
        from torch.utils.data import DataLoader
        data_loader = DataLoader(list(zip(X_benign, torch.zeros(len(X_benign)))),
                shuffle=False, batch_size=10**4)
        eval_list = []
        for X_batch, _ in data_loader:
            eval_list.append(torch.matmul(X_batch, A_l.T) - b_l)
        eval_t = torch.cat(eval_list, dim=0)
        A_lX_mean = torch.mean(eval_t, dim=0)
        A_lX_std = torch.std(eval_t,  dim=0)

        torch.save(A_lX_mean, A_lX_mean_path)
        torch.save(A_lX_std, A_lX_std_path)
        torch.save(A_l, A_l_path)
        torch.save(b_l, b_l_path)

    def _load_h_vars(self):
        A_l_path = os.path.join(self.cons_var_path, "A_l.pt")
        b_l_path = os.path.join(self.cons_var_path, "b_l.pt")
        A_lX_mean_path = os.path.join(self.cons_var_path, "A_lX_mean.pt")
        A_lX_std_path = os.path.join(self.cons_var_path, "A_lX_std.pt")
        if not os.path.exists(A_lX_mean_path) or \
                torch.load(A_lX_mean_path).shape[0] != torch.load(A_l_path).shape[0]:
            self._get_h_vars(A_l_path, b_l_path, A_lX_mean_path, A_lX_std_path)
        self.A_l = torch.load(A_l_path)
        self.b_l = torch.load(b_l_path)
        self.A_lX_mean = torch.load(A_lX_mean_path)
        self.A_lX_std = torch.load(A_lX_std_path)
        self.slack_h = torch.clamp(self.A_lX_mean + 10 * self.A_lX_std, min=0.0)
        self.lcons_count = self.A_l.shape[0]


    def _unscale(self, x, col):
        return x[:, col] * (self.feat_max[col] - self.feat_min[col]) + self.feat_min[col]

    def _rescale(self, val, col, eps=1e-8):
        return (val - self.feat_min[col]) / (self.feat_max[col]
                                - self.feat_min[col] + eps)

    def _date_to_months(self, yyyymm):
        return torch.floor(yyyymm / 100.0) * 12.0 + torch.remainder(yyyymm, 100.0)

    @staticmethod
    def _smooth_abs(v, eps=1e-6):
        return torch.sqrt(v ** 2 + eps)

    def evaluate_h(self, x):
        open_acc = self._unscale(x, 10)
        pub_rec = self._unscale(x, 11)
        total_acc = self._unscale(x, 14)
        pub_rec_bkrp = self._unscale(x, 16)

        h1 = self._smooth_abs(torch.relu(open_acc - total_acc))

        h2 = torch.relu(pub_rec_bkrp - pub_rec)

        return torch.stack([h1, h2], dim=1)

    def evaluate_g(self, x):
        eps = 1e-6

        loan_amnt = self._unscale(x, 0)
        term = self._unscale(x, 1)
        int_rate = self._unscale(x, 2)
        annual_inc = self._unscale(x, 6)
        issue_d = self._unscale(x, 7)
        earliest_cr = self._unscale(x, 9)
        pub_rec = self._unscale(x, 11)
        total_acc = self._unscale(x, 14)
        pub_rec_bkrp = self._unscale(x, 16)
        open_acc = self._unscale(x, 10)

        monthly_rate = int_rate / 1200.0

        def calc_inst_scaled(n_months):
            factor = torch.pow(1.0 + monthly_rate, torch.tensor(float(n_months), device=x.device))
            inst_raw = loan_amnt * monthly_rate * factor / (factor - 1.0 + eps)
            return self._rescale(inst_raw, 3)

        inst_36_sc = calc_inst_scaled(36)
        inst_60_sc = calc_inst_scaled(60)

        g41 = torch.minimum(self._smooth_abs(x[:, 3] - inst_36_sc), self._smooth_abs(x[:, 3] - inst_60_sc)) - 0.099999

        g42 = torch.minimum(self._smooth_abs(term - 36.0), self._smooth_abs(term - 60.0))
        g42 = g42 / 12.0

        safe_annual_inc = torch.where(annual_inc == 0,
                torch.ones_like(annual_inc), annual_inc)
        ratio_43 = torch.where(annual_inc == 0, torch.zeros_like(loan_amnt),
                               loan_amnt / safe_annual_inc)
        ratio_43_sc = self._rescale(ratio_43, 20)
        g43 = self._smooth_abs(x[:, 20] - ratio_43_sc)

        safe_total_acc = torch.where(total_acc == 0,
                torch.ones_like(total_acc), total_acc)
        ratio_44 = torch.where(total_acc == 0, torch.zeros_like(open_acc),
                open_acc / safe_total_acc)
        ratio_44_sc = self._rescale(ratio_44, 21)
        g44 = self._smooth_abs(x[:, 21] - ratio_44_sc)

        diff_raw = self._date_to_months(issue_d) - self._date_to_months(earliest_cr)
        diff_sc = self._rescale(diff_raw, 22)
        g45 = self._smooth_abs(x[:, 22] - diff_sc)

        diff_months = self._unscale(x, 22)
        safe_diff = torch.where(diff_months == 0,
                torch.ones_like(diff_months), diff_months)
        ratio_46 = torch.where(diff_months == 0,
                torch.zeros_like(pub_rec), pub_rec / safe_diff)
        ratio_46_sc = self._rescale(ratio_46, 23)
        g46 = self._smooth_abs(x[:, 23] - ratio_46_sc)

        ratio_47 = torch.where(diff_months == 0,
                    torch.zeros_like(pub_rec_bkrp), pub_rec_bkrp / safe_diff)
        ratio_47_sc = self._rescale(ratio_47, 24)
        g47 = self._smooth_abs(x[:, 24] - ratio_47_sc)

        pub_rec_pos = (pub_rec > 0).float()
        safe_pub_rec = torch.where(pub_rec == 0, torch.ones_like(pub_rec), pub_rec)
        ratio_48 = pub_rec_bkrp / safe_pub_rec
        ratio_48_sc = self._rescale(ratio_48, 25)
        g48 = self._smooth_abs(x[:, 25] - ratio_48_sc) * pub_rec_pos

        constraints = torch.stack([g41, g42, g43, g44, g45, g46, g47, g48], dim=1)
        return constraints


    def diagnose_h(self, x):
        cons = self.evaluate_h(x)
        violated  = cons > self.slack_h
        fail_rate = violated.float().mean(dim=0)
        labels = ["h1_open<=total_acc", "h2_bkrp<=pub_rec"]
        print(f"{'Constraint':<25} {'Fail%':>6}  {'Mean viol':>10}  {'Max viol':>10}")
        print("-" * 58)
        for i, (label, rate) in enumerate(zip(labels, fail_rate)):
            slack_val = self.slack_h[i].item()
            if rate > 0:
                viol = cons[:, i][cons[:, i] > slack_val]
                if viol.numel() > 0:
                    print(f"  {label:<23} {rate*100:6.1f}%  "
                          f"{viol.mean().item():>10.4f}  {viol.max().item():>10.4f}")
            else:
                print(f"  {label:<23}   0.0%")
        overall = self.is_satisfy_h(x).float().mean()
        print(f"\n  Overall h-satisfaction: {overall*100:.1f}%")

    def diagnose_g(self, x):
        cons = self.evaluate_g(x)
        violated  = cons > self.slack_g
        fail_rate = violated.float().mean(dim=0)
        labels = ["g41_installment", "g42_term_36_60", "g43_ratio_loan_inc",
                  "g44_ratio_open_total", "g45_diff_months", "g46_pub_rec_ratio",
                  "g47_bkrp_ratio", "g48_bkrp_pub_rec"]
        print(f"{'Constraint':<25} {'Fail%':>6}  {'Mean viol':>10}  {'Max viol':>10}")
        print("-" * 58)
        for i, (label, rate) in enumerate(zip(labels, fail_rate)):
            if rate > 0:
                viol = cons[:, i][cons[:, i] > self.slack_g[i]]
                if rate > 0 and viol.numel() > 0:
                    print(f"  {label:<23} {rate*100:6.1f}%  "
                          f"{viol.mean().item():>10.4f}  {viol.max().item():>10.4f}")
            else:
                print(f"  {label:<23}   0.0%")
        overall = self.is_satisfy_g(x).float().mean()
        print(f"\n  Overall g-satisfaction: {overall*100:.1f}%")


    def is_satisfy_h(self, x):
        return torch.all(torch.le(self.evaluate_h(x), self.slack_h), dim=1).reshape(-1, 1)

    def is_satisfy_g(self, x):
        return torch.all(torch.le(self.evaluate_g(x), self.slack_g), dim=1).reshape(-1, 1)

    def is_satisfy_cons(self, x):
        return torch.logical_and(self.is_satisfy_h(x), self.is_satisfy_g(x))


    def _get_pseudo_cat_feat(self):
        X_t_train = torch.load(self.X_train_path)
        y_t_train = torch.load(self.y_train_path)
        X_t_pos = X_t_train[y_t_train == self.benign_label]
        pseudo_feat = torch.zeros_like(X_t_pos[0, :])
        feat_mask = torch.ones_like(pseudo_feat)
        for i in range(X_t_train.shape[1]):
            if len(X_t_pos[:, i].unique()) < 10:
                pseudo_feat[i] = 1
                feat_mask[i] = 0.0
        torch.save(pseudo_feat, os.path.join(self.cons_var_path, "pseudo_feat.pt"))
        torch.save(feat_mask, os.path.join(self.cons_var_path, "feat_mask.pt"))


if __name__ == "__main__":
    PROJECT_DIR = Path(__file__).resolve().parent.parent.parent.parent
    data_dir = PROJECT_DIR / "Dataset" / "LCLD" / "TVTDataset"
    saved_var_dir = PROJECT_DIR / "Code" / "SavedVars" / "LCLD"
    if not os.path.exists(saved_var_dir):
        os.makedirs(saved_var_dir)

    X_train_path = os.path.join(data_dir, "X_t_train.pt")
    y_train_path = os.path.join(data_dir, "y_t_train.pt")

    lcld_constraint = LCLDConstraints(X_train_path, y_train_path, saved_var_dir)
    X = torch.load(X_train_path)
    y = torch.load(y_train_path)
    X_benign = X[y == lcld_constraint.benign_label]

    X_t_train = torch.load(X_train_path)
    y_t_train = torch.load(y_train_path)

    label_set = torch.unique(y_t_train)

    for label in label_set:
        X_train = X_t_train[y_t_train == label]
        y_train = y_t_train[y_t_train == label]
        loader = DataLoader(list(zip(X_train, y_train)), shuffle=False, batch_size=10**4)
        cons = []
        for xb, yb in loader:
            is_con_sat = lcld_constraint.is_satisfy_cons(xb).flatten()
            cons.append(is_con_sat)
        con = torch.cat(cons)
        print(f"label {label} = {con.sum().item()} / {con.shape[0]}")


    print("constraint h")
    lcld_constraint.diagnose_h(X_benign)

    print("constraint g")
    lcld_constraint.diagnose_g(X_benign)
