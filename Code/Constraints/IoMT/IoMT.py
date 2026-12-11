import os
import sys
import torch
import pickle
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[2]))
from Constraints.constraint import Constraints
from torch.utils.data import DataLoader
from pathlib import Path


class IoMTConstraints(Constraints):

    def __init__(self, X_train_path, y_train_path, cons_var_path):
        self.X_train_path = X_train_path
        self.y_train_path = y_train_path
        y = torch.load(y_train_path)
        self.n_classes = len(y.unique())
        self.is_binary = self.n_classes == 2
        self.benign_label = 1 if self.is_binary else 0
        self.cons_var_path = cons_var_path

        if not os.path.exists(self.cons_var_path):
            os.makedirs(self.cons_var_path)

        current_dir = os.path.dirname(os.path.abspath(__file__))
        root_dir = os.path.dirname(os.path.dirname(current_dir))
        if self.is_binary:
            scaler_path = os.path.join(root_dir, "Models", "IoMT", "sc.pkl")
        else:
            scaler_path = os.path.join(root_dir, "Models", "IoMT", "Multi", "sc.pkl")
        with open(scaler_path, "rb") as f:
            sc = pickle.load(f)
        self.mins = torch.tensor(sc.data_min_, dtype=torch.float32)
        self.ranges = torch.tensor(sc.data_max_ - sc.data_min_, dtype=torch.float32)

        pseudo_feat_path = os.path.join(self.cons_var_path, "pseudo_feat.pt")
        feat_mask_path   = os.path.join(self.cons_var_path, "feat_mask.pt")
        if not os.path.exists(pseudo_feat_path):
            self._get_pseudo_cat_feat()
        self.pseudo_feat = torch.load(pseudo_feat_path)
        self.feat_mask = torch.load(feat_mask_path)
        self.feat_count = self.feat_mask.shape[0]

        self.slack_h = torch.tensor([0.0])
        self.slack_g = torch.tensor([1e-2])

        self._load_g_thresholds()

        self.lcons_count = 0
        self._load_h_vars()

        self.lcons_count  = self.A_l.shape[0]
        dummy = torch.zeros(1, self.feat_count)
        self.nlcons_count = self.evaluate_g(dummy).shape[1]


    def to_device(self, device):
        self.device = device
        self.A_l = self.A_l.to(device)
        self.b_l = self.b_l.to(device)
        self.feat_mask = self.feat_mask.to(device)
        self.slack_h = self.slack_h.to(device)
        self.slack_g = self.slack_g.to(device)
        self.mins = self.mins.to(device)
        self.ranges = self.ranges.to(device)
        self.g_thresh  = self.g_thresh.to(device)
        self.g_thresh_99 = self.g_thresh_99.to(device)


    def _load_g_thresholds(self):
        p1_path = os.path.join(self.cons_var_path, "g_thresh_p1.pt")
        p99_path = os.path.join(self.cons_var_path, "g_thresh_p99.pt")
        slack_path = os.path.join(self.cons_var_path, "slack_g_vec.pt")

        if not os.path.exists(p1_path):
            X = torch.load(self.X_train_path)
            y = torch.load(self.y_train_path)
            X_benign = X[y == self.benign_label]
            torch.save(torch.quantile(X_benign, 0.01, dim=0), p1_path)
            torch.save(torch.quantile(X_benign, 0.99, dim=0), p99_path)
        self.g_thresh = torch.load(p1_path)
        self.g_thresh_99 = torch.load(p99_path)

        self.slack_g = torch.tensor([1e-2])
        if not os.path.exists(slack_path) or torch.load(slack_path).shape[0] \
                != self.evaluate_g(torch.zeros(1, self.feat_count)).shape[1]:
            X = torch.load(self.X_train_path)
            y = torch.load(self.y_train_path)
            X_benign = X[y == self.benign_label]
            raw = self.evaluate_g(X_benign[:5000])
            slack = torch.zeros(raw.shape[1])
            for i in range(raw.shape[1]):
                pos = raw[:, i][raw[:, i] > 0]
                slack[i] = pos.quantile(0.99).item() if len(pos) > 10 else 0.0
            torch.save(slack, slack_path)
        self.slack_g = torch.load(slack_path)


    def _get_h_vars(self, A_l_path, b_l_path, A_lX_mean_path, A_lX_std_path):
        m = self.mins
        r = self.ranges
        t = self.g_thresh
        t99 = self.g_thresh_99
        n  = self.feat_count
        rows, bs = [], []

        def orig_ineq(coeffs_orig, b_orig=0.0):
            v   = torch.zeros(n)
            rhs = b_orig
            for i, c in coeffs_orig.items():
                v[i]  = c * r[i].item()
                rhs  -= c * m[i].item()
            rows.append(v.unsqueeze(0))
            bs.append(torch.tensor([float(rhs)]))

        def x_ineq(coeffs_x, b=0.0):
            v = torch.zeros(n)
            for i, c in coeffs_x.items():
                v[i] = c
            rows.append(v.unsqueeze(0))
            bs.append(torch.tensor([float(b)]))

        orig_ineq({33: 1, 35: -1})
        orig_ineq({35: 1, 34: -1})
        orig_ineq({36: 1, 34: -0.5, 33: 0.5})
        orig_ineq({33: 1, 32: -1})

        x_ineq({37: -1}, -t[37].item())
        x_ineq({33: -1}, -t[33].item())
        x_ineq({38: -1}, -t[38].item())
        x_ineq({39: -1}, -t[39].item())
        x_ineq({44: -1}, -t[44].item())
        x_ineq({39:  1},  t99[39].item())

        for i in [36, 43, 41, 42, 2, 3, 4]:
            x_ineq({i: -1}, 0.0)

        orig_ineq({39: 1, 44: -1})
        orig_ineq({13: 1, 39: -1})
        orig_ineq({14: 1, 39: -1})

        x_ineq({7: 1, 8: 1}, 1.0)
        x_ineq({6: 1, 7: 1}, 1.0)
        x_ineq({9: 1, 10: -1})
        x_ineq({6: 1, 10: -1})

        orig_ineq({40: 1, 35: -0.35})
        orig_ineq({35: 0.01, 40: -1})

        x_ineq({24: 1, 25: 1}, 1.0)
        x_ineq({28: 1, 24: 1}, 1.0)
        x_ineq({28: 1, 25: 1}, 1.0)
        x_ineq({17: 1, 24: -1})
        x_ineq({18: 1, 24: -1})
        x_ineq({19: 1, 25: -1})
        x_ineq({20: 1, 24: -1})
        x_ineq({22: 1, 24: -1})
        x_ineq({21: 1, 24: -1})
        x_ineq({23: 1, 24: -1})
        x_ineq({27: 1, 24: 1}, 1.0)
        x_ineq({27: 1, 25: 1}, 1.0)
        x_ineq({24: 1, 30: -1})
        x_ineq({25: 1, 30: -1})
        x_ineq({28: 1, 30: -1})

        A_l = torch.cat(rows, dim=0)
        b_l = torch.cat(bs, dim=0)
        self.A_l = A_l
        self.b_l = b_l

        X_t_train = torch.load(self.X_train_path)
        y_t_train = torch.load(self.y_train_path)
        X = X_t_train[y_t_train == self.benign_label]
        Y = y_t_train[y_t_train == self.benign_label]
        data_loader = DataLoader(list(zip(X, Y)), shuffle=False, batch_size=10**4)
        eval_list = []
        for X_batch, _ in data_loader:
            eval_list.append(self.evaluate_h(X_batch))
        eval_t = torch.cat(eval_list, dim=0)
        A_lX_mean = torch.mean(eval_t, dim=0)
        A_lX_std = torch.std(eval_t,  dim=0)

        torch.save(A_lX_mean, A_lX_mean_path)
        torch.save(A_lX_std,  A_lX_std_path)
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
        self.slack_h = torch.clamp(self.A_lX_mean + self.A_lX_std, min=0.0)
        self.lcons_count = self.A_l.shape[0]


    def evaluate_h(self, x):
        return torch.matmul(x, torch.transpose(self.A_l, 0, 1)) - self.b_l


    def evaluate_g(self, x):
        m = self.mins
        r = self.ranges
        def orig(i): return x[:, i] * r[i] + m[i]

        c1 = orig(32) - 1.5  * orig(39) * orig(35)
        c2 = -(orig(32) - 0.7 * orig(39) * orig(35))
        c3 = orig(36)**2 - ((orig(34) - orig(33))**2) / 4.0
        c5 = -(orig(44) - 1.264 * orig(39)**2)
        c6 = orig(44) - 0.0285 * orig(32) * orig(39)

        cons = torch.stack((c1, c2, c3, c5, c6), axis=0)
        return torch.transpose(cons, 0, 1)


    def is_satisfy_h(self, x):
        return torch.all(torch.le(self.evaluate_h(x), self.slack_h), dim=1).reshape(-1, 1)

    def is_satisfy_g(self, x):
        return torch.all(torch.le(self.evaluate_g(x), self.slack_g), dim=1).reshape(-1, 1)

    def is_satisfy_cons(self, x):
        return torch.logical_and(self.is_satisfy_h(x), self.is_satisfy_g(x))


    def diagnose_g(self, x):
        cons = self.evaluate_g(x)
        violated = cons > self.slack_g
        fail_rate = violated.float().mean(dim=0)
        labels = [
            "TotSum<=1.5*N*AVG",
            "TotSum>=0.7*N*AVG",
            "Std^2<=(Max-Min)^2/4",
            "Weight>=1.264*N^2",
            "Weight<=0.0285*Sum*N",
        ]
        n = cons.shape[0]
        counts = violated.sum(dim=0)
        print(f"{'Constraint':<25} {'Fail%':>8} {'#Viol':>8}  {'Mean viol':>10}  {'Max viol':>10}")
        print("-" * 68)
        for i, (label, rate) in enumerate(zip(labels, fail_rate)):
            c = int(counts[i].item())
            if c > 0:
                viol = cons[:, i][violated[:, i]]
                print(f"  {label:<23} {rate*100:8.3f} {c:>8}  "
                      f"{viol.mean().item():>10.4f}  {viol.max().item():>10.4f}")
            else:
                print(f"  {label:<23} {0.0:8.3f} {0:>8}  {'-':>10}  {'-':>10}")
        overall = self.is_satisfy_g(x)
        print(f"\n  Overall g-satisfaction: {overall.float().mean()*100:.2f}%  "
              f"({int(overall.sum().item())}/{n})")
        print(self.benign_label)


    def diagnose_h(self, x):
        res = self.evaluate_h(x)
        violated = res > self.slack_h
        fail_rate = violated.float().mean(dim=0)
        print(f"{'Row':<6} {'Fail%':>6}  {'Mean viol':>10}  {'Max viol':>10}  {'slack_h':>10}")
        print("-" * 52)
        for i, rate in enumerate(fail_rate):
            slack_val = self.slack_h[i].item() if self.slack_h.dim() > 0 else self.slack_h.item()
            if rate > 0:
                viol = res[:, i][res[:, i] > slack_val]
                print(f"  [{i:<3}] {rate*100:6.1f}%  "
                      f"{viol.mean().item():>10.4f}  {viol.max().item():>10.4f}  {slack_val:>10.4f}")
            else:
                print(f"  [{i:<3}]   0.0%  {'':>10}  {'':>10}  {slack_val:>10.4f}")
        overall = self.is_satisfy_h(x).float().mean()
        print(f"\n  Overall h-satisfaction: {overall*100:.1f}%")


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

    root_dir = Path(os.path.dirname(os.getcwd())).parent.parent
    mode = "bin"
    suffix = "" if mode == "bin" else "_Multi"
    data_dir = root_dir / "Dataset" / "IoMT" / f"TVTDataset{suffix}"
    saved_var_dir = root_dir / "Code" / "SavedVars" / f"IoMT{suffix}"

    X_train_path = os.path.join(data_dir, "X_t_train.pt")
    y_train_path = os.path.join(data_dir, "y_t_train.pt")

    ids_constraints = IoMTConstraints(X_train_path, y_train_path, saved_var_dir)

    X_t_train = torch.load(X_train_path)
    y_t_train = torch.load(y_train_path)

    label_set = torch.unique(y_t_train)

    for label in label_set:
        X_train = X_t_train[y_t_train == label]
        y_train = y_t_train[y_t_train == label]
        loader = DataLoader(list(zip(X_train, y_train)), shuffle=False, batch_size=10**4)
        cons = []
        for xb, yb in loader:
            is_con_sat = ids_constraints.is_satisfy_cons(xb).flatten()
            cons.append(is_con_sat)
        con = torch.cat(cons)
        print(f"label {label} = {con.sum().item()} / {con.shape[0]}")


    print()
