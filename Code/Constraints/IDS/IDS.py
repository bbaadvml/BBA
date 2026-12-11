import os
import sys
import torch
import pickle
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[2]))
from Constraints.constraint import Constraints
from torch.utils.data import DataLoader


class IDSConstraints(Constraints):

    def __init__(self, X_train_path, y_train_path, cons_var_path):
        self.X_train_path = X_train_path
        self.y_train_path = y_train_path

        y = torch.load(y_train_path)
        self.n_classes = len(y.unique())
        self.is_binary = self.n_classes == 2
        self.benign_label = 1 if self.is_binary else 0

        self.cons_var_path = cons_var_path

        Path(self.cons_var_path).mkdir(parents=True, exist_ok=True)

        script_dir = Path(__file__).parent.parent.parent
        if self.is_binary:
            scaler_path = script_dir / "Models" / "IDS" / "sc.pkl"
        else:
            scaler_path = script_dir / "Models" / "IDS" / "Multi" / "sc.pkl"
        with open(scaler_path, "rb") as f:
            sc = pickle.load(f)
        self.mins = torch.tensor(sc.data_min_, dtype=torch.float32)
        self.ranges = torch.tensor(sc.data_max_ - sc.data_min_, dtype=torch.float32)

        pseudo_feat_path = os.path.join(self.cons_var_path, "pseudo_feat.pt")
        feat_mask_path = os.path.join(self.cons_var_path, "feat_mask.pt")
        if not os.path.exists(pseudo_feat_path):
            self._get_pseudo_cat_feat()
        self.pseudo_feat = torch.load(pseudo_feat_path)
        self.feat_mask = torch.load(feat_mask_path)
        self.feat_count = self.feat_mask.shape[0]

        self.slack_h = torch.tensor([1e-2])
        self.slack_g = torch.tensor([0.1, 0.1, 0.2, 0.05, 0.1, 0.1, 0.1, 0.1])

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
        self.g_thresh = self.g_thresh.to(device)
        self.g_thresh_99 = self.g_thresh_99.to(device)
        self.g_scale = self.g_scale.to(device)


    def _load_g_thresholds(self):
        p1_path = os.path.join(self.cons_var_path, "g_thresh_p1.pt")
        p99_path = os.path.join(self.cons_var_path, "g_thresh_p99.pt")
        scale_path = os.path.join(self.cons_var_path, "g_scale.pt")

        if not os.path.exists(p1_path):
            X = torch.load(self.X_train_path)
            y = torch.load(self.y_train_path)
            X_benign = X[y == self.benign_label]
            torch.save(torch.quantile(X_benign, 0.01, dim=0), p1_path)
            torch.save(torch.quantile(X_benign, 0.99, dim=0), p99_path)

        self.g_thresh = torch.load(p1_path)
        self.g_thresh_99 = torch.load(p99_path)

        self.g_scale = torch.ones(8)

        if not os.path.exists(scale_path):
            X = torch.load(self.X_train_path)
            y = torch.load(self.y_train_path)
            X_benign = X[y == self.benign_label]
            raw = self._evaluate_g_ungated(X_benign[:5000])
            scale = torch.quantile(raw.abs(), 0.99, dim=0).clamp(min=1.0)
            torch.save(scale, scale_path)
        self.g_scale = torch.load(scale_path)


    def _get_h_vars(self, A_l_path, b_l_path, A_lX_mean_path, A_lX_std_path):
        m = self.mins
        r = self.ranges
        t = self.g_thresh
        t99 = self.g_thresh_99
        n = self.feat_count
        rows, bs = [], []

        def orig_ineq(coeffs_orig, b_orig=0.0):
            v = torch.zeros(n)
            rhs = b_orig
            for i, c in coeffs_orig.items():
                v[i] = c * r[i].item()
                rhs -= c * m[i].item()
            norm = max(v.abs().max().item(), abs(rhs), 1.0)
            rows.append((v/norm).unsqueeze(0))
            bs.append(torch.tensor([rhs/norm]))

        def x_ineq(coeffs_x, b=0.0):
            v = torch.zeros(n)
            for i, c in coeffs_x.items():
                v[i] = c
            rows.append(v.unsqueeze(0))
            bs.append(torch.tensor([float(b)]))

        orig_ineq({7: 1, 5: -1})
        orig_ineq({6: 1, 7: -1})
        orig_ineq({11: 1, 9: -1})
        orig_ineq({10: 1, 11: -1})
        orig_ineq({39: 1, 38: -1})
        orig_ineq({37: 1, 39: -1})

        orig_ineq({15: 1, 17: -1})
        orig_ineq({18: 1, 15: -1})
        orig_ineq({20: 1, 22: -1})
        orig_ineq({23: 1, 20: -1})
        orig_ineq({25: 1, 27: -1})
        orig_ineq({28: 1, 25: -1})

        orig_ineq({69: 1, 71: -1})
        orig_ineq({72: 1, 69: -1})
        orig_ineq({73: 1, 75: -1})

        x_ineq({0: -1}, -t[0].item())
        x_ineq({1: -1}, -t[1].item())
        x_ineq({2: -1}, -t[2].item())
        x_ineq({43: 1}, t99[43].item())
        x_ineq({44: 1}, t99[44].item())

        orig_ineq({35: 1, 14: -1})
        orig_ineq({36: 1, 14: -1})

        orig_ineq({61: 1, 1: -1})
        orig_ineq({63: 1, 2: -1})
        orig_ineq({62: 1, 3: -1})
        orig_ineq({64: 1, 4: -1})

        orig_ineq({46: 1, 1: -1, 2: -1})
        orig_ineq({43: 1, 1: -1, 2: -1})
        orig_ineq({45: 1, 1: -1, 2: -1})
        orig_ineq({42: 1, 1: -1, 2: -1})
        orig_ineq({47: 1, 1: -1, 2: -1})
        orig_ineq({44: 1, 1: -1, 2: -1})
        orig_ineq({49: 1, 1: -1, 2: -1})
        orig_ineq({48: 1, 1: -1, 2: -1})

        orig_ineq({29: 1, 1: -1})
        orig_ineq({30: 1, 2: -1})
        orig_ineq({31: 1, 1: -1})
        orig_ineq({32: 1, 2: -1})

        orig_ineq({5: 1, 38: -1})
        orig_ineq({9: 1, 38: -1})
        orig_ineq({37: 1, 6: -1})
        orig_ineq({52: 1, 5: -1})
        orig_ineq({37: 1, 51: -1})
        orig_ineq({67: 1, 1: -1})
        orig_ineq({71: 1, 0: -1})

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
        if not os.path.exists(A_lX_mean_path) or torch.load(A_lX_mean_path).shape[0] \
                != torch.load(A_l_path).shape[0]:
            self._get_h_vars(A_l_path, b_l_path, A_lX_mean_path, A_lX_std_path)
        self.A_l = torch.load(A_l_path)
        self.b_l = torch.load(b_l_path)
        self.A_lX_mean = torch.load(A_lX_mean_path)
        self.A_lX_std = torch.load(A_lX_std_path)
        self.slack_h = torch.clamp(self.A_lX_mean + 10 * self.A_lX_std, min=0.0)
        self.lcons_count = self.A_l.shape[0]


    def evaluate_h(self, x):
        return torch.matmul(x, torch.transpose(self.A_l, 0, 1)) - self.b_l

    def evaluate_g(self, x):
        def orig(i): return x[:, i] * self.ranges[i] + self.mins[i]

        gate_10 = torch.clamp((orig(1) + orig(2) - 10.0) / 10.0,  0.0, 1.0)
        gate_100 = torch.clamp((orig(1) + orig(2) - 100.0) / 100.0, 0.0, 1.0)

        c1 = gate_10 * (orig(41) - 1.37 * orig(40)**2)
        c2 = gate_10 * (-(orig(41) - 0.55 * orig(40)**2))
        c3 = gate_100 * (orig(51)*(orig(1)+orig(2)) - 1.31*(orig(3)+orig(4)))
        c4 = gate_100 * (-(orig(51)*(orig(1)+orig(2)) - 0.74*(orig(3)+orig(4))))
        c5 = orig(3) - orig(5) * orig(1)
        c6 = -(orig(3) - orig(6) * orig(1))
        c7 = -(orig(4) - orig(10) * orig(2))
        gate_50 = torch.clamp((orig(1) - 50.0) / 50.0, 0.0, 1.0)
        c8 = gate_50 * (-(orig(22) - orig(20)))

        cons = torch.stack((c1, c2, c3, c4, c5, c6, c7, c8), axis=0)
        return torch.transpose(cons, 0, 1) / self.g_scale


    def _evaluate_g_ungated(self, x):
        def orig(i): return x[:, i] * self.ranges[i] + self.mins[i]

        c1 = orig(41) - 1.37 * orig(40)**2
        c2 = -(orig(41) - 0.55 * orig(40)**2)
        c3 = orig(51)*(orig(1)+orig(2)) - 1.31*(orig(3)+orig(4))
        c4 = -(orig(51)*(orig(1)+orig(2)) - 0.74*(orig(3)+orig(4)))
        c5 = orig(3) - orig(5) * orig(1)
        c6 = -(orig(3) - orig(6) * orig(1))
        c7 = -(orig(4) - orig(10) * orig(2))
        c8 = -(orig(22) - orig(20))

        cons = torch.stack((c1, c2, c3, c4, c5, c6, c7, c8), axis=0)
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
            "Var<=1.37*Std^2(N>10)",
            "Var>=0.55*Std^2(N>10)",
            "PktAvg*N<=1.31*Bytes(N>100)",
            "PktAvg*N>=0.74*Bytes(N>100)",
            "FwdBytes<=FwdMax*FwdN",
            "FwdBytes>=FwdMin*FwdN",
            "BwdBytes>=BwdMin*BwdN",
            "FwdIATMax>=FwdIATMean(N>50)",
        ]
        print(f"{'Constraint':<30} {'Fail%':>6}  {'Mean viol':>10}  {'Max viol':>10}")
        for i, (label, rate) in enumerate(zip(labels, fail_rate)):
            if rate > 0:
                viol = cons[:, i][cons[:, i] > self.slack_g[i]]
                print(f"  {label:<28} {rate*100:6.1f}%  "
                      f"{viol.mean().item():>10.4f}  {viol.max().item():>10.4f}")
            else:
                print(f"  {label:<28}   0.0%")
        overall = self.is_satisfy_g(x).float().mean()
        print(f"\n  Overall g-satisfaction: {overall*100:.1f}%")
        print(f"Clean sample count = {self.is_satisfy_g(x).sum().item():.0f}")


    def diagnose_h(self, x):
        res = self.evaluate_h(x)
        violated  = res > self.slack_h
        fail_rate = violated.float().mean(dim=0)
        print(f"{'Row':<6} {'Fail%':>6}  {'Mean viol':>10}  {'Max viol':>10}  {'slack_h':>10}")
        print("-" * 52)
        for i, rate in enumerate(fail_rate):
            slack_val = self.slack_h[i].item() if self.slack_h.dim() > 0 \
                                                else self.slack_h.item()
            if rate > 0:
                viol = res[:, i][res[:, i] > slack_val]
                print(f"  [{i:<3}] {rate*100:6.1f}%  "
                      f"{viol.mean().item():>10.4f}  {viol.max().item():>10.4f}  {slack_val:>10.4f}")
            else:
                print(f"  [{i:<3}]   0.0%  {'':>10}  {'':>10}  {slack_val:>10.4f}")
        overall = self.is_satisfy_h(x).float().mean()
        print(f"\n Overall h-satisfaction: {overall*100:.1f}%")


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
    data_dir = root_dir / "Dataset" / "IDS" / f"TVTDataset{suffix}"
    saved_var_dir = root_dir / "Code" / "SavedVars" / f"IDS{suffix}"

    X_train_path = os.path.join(data_dir, "X_t_train.pt")
    y_train_path = os.path.join(data_dir, "y_t_train.pt")

    ids_constraints = IDSConstraints(X_train_path, y_train_path, saved_var_dir)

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

    exit()
    X_benign = X_t_train[y_t_train == ids_constraints.benign_label]

    print()
    ids_constraints.diagnose_h(X_benign)
    print()
    ids_constraints.diagnose_g(X_benign)
