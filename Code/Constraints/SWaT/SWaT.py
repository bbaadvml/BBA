import os
import sys
import random
import torch
import numpy as np
from pathlib import Path
from scipy.linalg import null_space
sys.path.append(os.path.dirname(os.path.dirname(os.getcwd())))
from Constraints.constraint import Constraints
from torch.utils.data import DataLoader


FEAT_UNIQUE_THRESH = 2
SLACK_K = 1.0
N_RANDOM_CONS = 2
NS_SAMPLE_SIZE = 20000
SEED = 0


class SWaTConstraints(Constraints):

    def __init__(self, X_train_path, y_train_path, cons_var_path):
        self.X_train_path = X_train_path
        self.y_train_path = y_train_path
        self.cons_var_path = cons_var_path

        y = torch.load(y_train_path)
        self.n_classes = len(y.unique())
        self.is_binary = self.n_classes == 2
        self.benign_label = 1 if self.is_binary else 0

        Path(self.cons_var_path).mkdir(parents=True, exist_ok=True)

        pseudo_feat_path = os.path.join(self.cons_var_path, "pseudo_feat.pt")
        feat_mask_path = os.path.join(self.cons_var_path, "feat_mask.pt")
        if not os.path.exists(pseudo_feat_path):
            self._get_pseudo_cat_feat()
        self.pseudo_feat = torch.load(pseudo_feat_path)
        self.feat_mask = torch.load(feat_mask_path)
        self.feat_count = self.feat_mask.shape[0]

        self.slack_h = torch.tensor([0.0])
        self.slack_g = torch.tensor([0.0])
        self._load_h_vars()

        self.lcons_count = self.A_l.shape[0]
        dummy = torch.zeros(1, self.feat_count)
        self.nlcons_count = self.evaluate_g(dummy).shape[1]


    def to_device(self, device):
        self.device = device
        self.A_l = self.A_l.to(device)
        self.b_l = self.b_l.to(device)
        self.feat_mask = self.feat_mask.to(device)
        self.slack_h = self.slack_h.to(device)
        self.slack_g = self.slack_g.to(device)
        self.nl_cons = self.nl_cons.to(device)


    def _get_ns(self, ns_path):
        X_t_train = torch.load(self.X_train_path)
        y_t_train = torch.load(self.y_train_path)
        X_normal = X_t_train[y_t_train == self.benign_label]
        n = min(NS_SAMPLE_SIZE, X_normal.shape[0])
        random.seed(SEED)
        rand_idx = random.sample(range(X_normal.shape[0]), n)
        sampled = torch.index_select(X_normal, 0, torch.tensor(rand_idx))
        X_orth = torch.tensor(null_space(sampled.numpy()), dtype=torch.float32)
        if X_orth.shape[1] == 0:
            print("[SWaT] WARNING: normal data is full-rank; null space is empty -> "
                  "linear constraints will be trivial (all-zero rows).")
        torch.save(X_orth, ns_path)


    def _get_h_vars(self, A_l_path, b_l_path, A_lX_mean_path, A_lX_std_path):
        ns_path = os.path.join(self.cons_var_path, "null_space.pt")
        if not os.path.exists(ns_path):
            self._get_ns(ns_path)
        ns = torch.load(ns_path).float()

        torch.manual_seed(SEED)
        pseudo = self.pseudo_feat.reshape(1, -1) > 0

        def ns_direction(coeff):
            coeff = coeff / torch.norm(coeff)
            row = torch.matmul(ns, coeff).reshape(1, self.feat_count)
            row[pseudo] = 0.0
            return row

        rows = [ns_direction(torch.ones(ns.shape[1]))]
        for _ in range(N_RANDOM_CONS):
            rows.append(ns_direction(torch.rand(ns.shape[1])))
        A_l = torch.cat(rows, dim=0)
        b_l = torch.zeros(A_l.shape[0])

        self.A_l = A_l
        self.b_l = b_l

        X_t_train = torch.load(self.X_train_path)
        y_t_train = torch.load(self.y_train_path)
        X = X_t_train[y_t_train == self.benign_label]
        Y = y_t_train[y_t_train == self.benign_label]
        loader = DataLoader(list(zip(X, Y)), shuffle=False, batch_size=10**4)
        eval_list = []
        for X_batch, _ in loader:
            eval_list.append(self.evaluate_h(X_batch))
        eval_t = torch.cat(eval_list, dim=0)
        A_lX_mean = torch.mean(eval_t, dim=0)
        A_lX_std = torch.std(eval_t, dim=0)

        torch.save(A_lX_mean, A_lX_mean_path)
        torch.save(A_lX_std, A_lX_std_path)
        torch.save(A_l, A_l_path)
        torch.save(b_l, b_l_path)


    def _load_h_vars(self):
        A_l_path = os.path.join(self.cons_var_path, "A_l.pt")
        b_l_path = os.path.join(self.cons_var_path, "b_l.pt")
        A_lX_mean_path = os.path.join(self.cons_var_path, "A_lX_mean.pt")
        A_lX_std_path = os.path.join(self.cons_var_path, "A_lX_std.pt")

        regen = not all(os.path.exists(p) for p in
                        [A_l_path, b_l_path, A_lX_mean_path, A_lX_std_path])
        if not regen:
            regen = torch.load(A_lX_mean_path).shape[0] != torch.load(A_l_path).shape[0]
        if regen:
            self._get_h_vars(A_l_path, b_l_path, A_lX_mean_path, A_lX_std_path)

        self.A_l = torch.load(A_l_path)
        self.b_l = torch.load(b_l_path)
        self.A_lX_mean = torch.load(A_lX_mean_path)
        self.A_lX_std = torch.load(A_lX_std_path)
        self.slack_h = torch.clamp(self.A_lX_mean + SLACK_K * self.A_lX_std, min=0.0)
        self.lcons_count = self.A_l.shape[0]
        self.nl_cons = torch.zeros(2, self.feat_count)


    def evaluate_h(self, x):
        return torch.abs(torch.matmul(x, torch.transpose(self.A_l, 0, 1)) - self.b_l)

    def evaluate_g(self, x):
        return torch.matmul(x, torch.transpose(self.nl_cons, 0, 1))

    def is_satisfy_h(self, x):
        return torch.all(torch.le(self.evaluate_h(x), self.slack_h), dim=1).reshape(-1, 1)

    def is_satisfy_g(self, x):
        return torch.all(torch.le(self.evaluate_g(x), self.slack_g), dim=1).reshape(-1, 1)

    def is_satisfy_cons(self, x):
        return torch.logical_and(self.is_satisfy_h(x), self.is_satisfy_g(x))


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

    def diagnose_g(self, x):
        overall = self.is_satisfy_g(x).float().mean()
        print(f"  g is a no-op placeholder (no nonlinear constraints). "
              f"g-satisfaction: {overall*100:.1f}%")


    def _get_pseudo_cat_feat(self):
        X_t_train = torch.load(self.X_train_path)
        y_t_train = torch.load(self.y_train_path)
        X_t_pos = X_t_train[y_t_train == self.benign_label]
        pseudo_feat = torch.zeros_like(X_t_pos[0, :])
        feat_mask = torch.ones_like(pseudo_feat)
        for i in range(X_t_train.shape[1]):
            if len(X_t_pos[:, i].unique()) < FEAT_UNIQUE_THRESH:
                pseudo_feat[i] = 1
                feat_mask[i] = 0.0
        torch.save(pseudo_feat, os.path.join(self.cons_var_path, "pseudo_feat.pt"))
        torch.save(feat_mask, os.path.join(self.cons_var_path, "feat_mask.pt"))


if __name__ == "__main__":
    parent_dir = Path(os.path.dirname(os.getcwd())).parent.parent
    data_dir = parent_dir / "Dataset" / "SWaT" / "TVTDataset"
    saved_var_dir = parent_dir / "SavedVars" / "SWaT"

    X_train_path = os.path.join(data_dir, "X_t_train.pt")
    y_train_path = os.path.join(data_dir, "y_t_train.pt")

    swat_constraints = SWaTConstraints(X_train_path, y_train_path, saved_var_dir)

    X_t_train = torch.load(X_train_path)
    y_t_train = torch.load(y_train_path)

    label_set = torch.unique(y_t_train)
    for label in label_set:
        X_train = X_t_train[y_t_train == label]
        y_train = y_t_train[y_t_train == label]
        loader = DataLoader(list(zip(X_train, y_train)), shuffle=False, batch_size=10**4)
        cons = []
        for xb, yb in loader:
            cons.append(swat_constraints.is_satisfy_cons(xb).flatten())
        con = torch.cat(cons)
        print(f"label {label} = {con.sum().item()} / {con.shape[0]}")

