import csv
import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix


ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = Path(__file__).resolve().parent / "TrainResultAndLog" / "Result"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODE_DEFAULTS = {
    "binary": dict(lr=1e-3, weight_decay=0.0),
    "multi":  dict(lr=1e-3, weight_decay=1e-4),
}


class MLP(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dims=(512, 256, 128), dropout=0.3):
        super().__init__()
        layers, in_dim = [], input_dim
        for h in hidden_dims:
            layers += [nn.Linear(in_dim, h), nn.BatchNorm1d(h),
                       nn.ReLU(inplace=True), nn.Dropout(dropout)]
            in_dim = h
        layers.append(nn.Linear(in_dim, output_dim))
        self.net = nn.Sequential(*layers)

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)

    def forward(self, x):
        return self.net(x)


class CNN(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.relu = nn.ReLU()
        self.flatten = nn.Flatten()
        self.l1_conv = nn.Conv1d(1, 64, kernel_size=5)
        self.l1_bn = nn.BatchNorm1d(64)
        self.l2_pool = nn.AvgPool1d(kernel_size=3)
        self.l3_conv = nn.Conv1d(64, 128, kernel_size=3)
        self.l3_bn = nn.BatchNorm1d(128)
        with torch.no_grad():
            d = torch.zeros(1, 1, input_dim)
            d = self.l2_pool(self.relu(self.l1_conv(d)))
            d = self.flatten(self.relu(self.l3_conv(d)))
            flat = d.shape[1]
        self.l4_lin = nn.Linear(flat, 256)
        self.l4_bn = nn.BatchNorm1d(256)
        self.l5_lin = nn.Linear(256, output_dim)

        for m in self.modules():
            if isinstance(m, (nn.Conv1d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)

    def forward(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(1)
        x = self.relu(self.l1_bn(self.l1_conv(x)))
        x = self.l2_pool(x)
        x = self.flatten(self.relu(self.l3_bn(self.l3_conv(x))))
        x = self.relu(self.l4_bn(self.l4_lin(x)))
        return self.l5_lin(x)


def log_result(row, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows, key = [], (row["dataset"], row["mode"], row["arch"])
    if path.exists():
        with open(path) as f:
            rows = [r for r in csv.DictReader(f)
                    if (r["dataset"], r["mode"], r["arch"]) != tuple(map(str, key))]
    rows.append({k: str(v) for k, v in row.items()})
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        w.writeheader()
        w.writerows(rows)


@torch.no_grad()
def test_metrics(model, X, y, binary, batch_size=1024 * 16):
    model.eval()
    preds, ys = [], []
    for i in range(0, len(X), batch_size):
        xb = X[i:i+batch_size]
        logits = model(xb)
        p = (logits.squeeze(1) >= 0).long() if binary else logits.argmax(dim=1)
        preds.append(p.cpu()); ys.append(y[i:i+batch_size].cpu())
    p = torch.cat(preds).numpy()
    t = torch.cat(ys).numpy()
    acc = (p == t).mean()
    cm  = confusion_matrix(t, p)
    l2 = X.norm(dim=1).mean().item()
    return acc, cm, l2


def resolve_paths(dataset, mode):
    suffix = "" if mode == "binary" else "_Multi"
    data_dir = ROOT / "Dataset" / dataset / f"TVTDataset{suffix}"
    model_dir = ROOT / "Code" / "Models" / dataset
    if mode == "multi":
        model_dir = model_dir / "Multi"
    return data_dir, model_dir


def load_split(data_dir, name):
    X = torch.load(data_dir / f"X_t_{name}.pt").float().to(DEVICE)
    y = torch.load(data_dir / f"y_t_{name}.pt").long().to(DEVICE)
    return X, y


@torch.no_grad()
def eval_counts(model, X, y, binary, n_classes, batch_size=1024 * 16):
    model.eval()
    correct = torch.zeros(n_classes, device=X.device)
    total = torch.zeros(n_classes, device=X.device)
    for i in range(0, len(X), batch_size):
        xb, yb = X[i:i+batch_size], y[i:i+batch_size]
        logits = model(xb)
        pred = (logits.squeeze(1) >= 0).long() if binary else logits.argmax(dim=1)
        for c in range(n_classes):
            m = yb == c
            correct[c] += (pred[m] == c).sum()
            total[c] += m.sum()
    return correct, total


def metrics_from_counts(correct, total):
    overall = (correct.sum() / total.sum().clamp(min=1)).item()
    return overall


def train(dataset, mode, arch, epochs, batch_size, lr, weight_decay):
    data_dir, model_dir = resolve_paths(dataset, mode)
    model_dir.mkdir(parents=True, exist_ok=True)

    X_train, y_train = load_split(data_dir, "train")
    X_val, y_val = load_split(data_dir, "val")

    n_classes = int(y_train.unique().numel())
    binary = n_classes == 2
    if binary != (mode == "binary"):
        raise ValueError(f"mode={mode} but data has {n_classes} classes")
    output_dim = 1 if binary else n_classes

    if arch == "cnn":
        model = CNN(X_train.shape[1], output_dim).to(DEVICE)
    else:
        model = MLP(X_train.shape[1], output_dim).to(DEVICE)
    print(f"{dataset}/{mode}/{arch}: feat={X_train.shape[1]} classes={n_classes}")

    if binary:
        criterion = nn.BCEWithLogitsLoss()
    else:
        criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_model = deepcopy(model)
    best_val = 0.0
    n = len(X_train)
    eval_train_every = 5

    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(n, device=X_train.device)
        loss_sum = torch.zeros((), device=X_train.device)
        n_batches = 0

        for i in range(0, n, batch_size):
            idx = perm[i:i+batch_size]
            if len(idx) == 1:
                continue
            xb, yb = X_train[idx], y_train[idx]

            optimizer.zero_grad()
            logits = model(xb)
            loss = (criterion(logits.squeeze(1), yb.float())
                    if binary else criterion(logits, yb))
            loss.backward()
            optimizer.step()
            loss_sum += loss.detach()
            n_batches += 1

        last_loss = (loss_sum / max(n_batches, 1)).item()

        v_correct, v_total = eval_counts(model, X_val, y_val, binary, n_classes)
        val_acc = metrics_from_counts(v_correct, v_total)

        if epoch % eval_train_every == 0:
            t_correct, t_total = eval_counts(model, X_train, y_train, binary, n_classes)
            train_acc = metrics_from_counts(t_correct, t_total)
            train_str = f"train_acc={train_acc:.4f}  "
        else:
            train_str = ""

        print(f"  epoch {epoch:3d}  loss={last_loss:.4f}  "
              f"{train_str}val_acc={val_acc:.4f}")
        if val_acc > best_val:
            best_val = val_acc
            best_model = deepcopy(model)

    X_test, y_test = load_split(data_dir, "test")
    acc, cm, l2 = test_metrics(best_model, X_test, y_test, binary)
    log_result({"dataset": dataset, "mode": mode, "arch": arch,
            "n_classes": n_classes, "feat": X_test.shape[1], "n_test": len(y_test),
            "split": "test", "acc": round(acc, 4), "l2": round(l2, 4),
            "opt": type(optimizer).__name__, "lr": lr, "wd": weight_decay,
            "batch": batch_size, "epochs": epochs
        },
        RESULT_DIR / "Results" / "classifier_metrics.csv"
    )
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    np.save(RESULT_DIR / "Results" / f"cm_{dataset}_{mode}_{arch}.npy", cm)
    print(f"[done] acc={acc:.4f}  -> Results/classifier_metrics.csv")

    tag = "_cnn" if arch == "cnn" else ""
    torch.save(best_model.state_dict(), model_dir / f"model_best_model{tag}.pth")
    torch.save(model.state_dict(), model_dir / f"model_last_model{tag}.pth")
    print(f"\nbest val_acc={best_val:.4f}  saved to {model_dir}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=["IDS", "IoMT", "LCLD", "SWaT"])
    p.add_argument("--arch", default="mlp", choices=["mlp", "cnn"])
    p.add_argument("--mode", required=True, choices=["binary", "multi"])
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=4096)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--weight_decay", type=float, default=None)
    args = p.parse_args()

    d = MODE_DEFAULTS[args.mode]
    lr = args.lr if args.lr is not None else d["lr"]
    wd = args.weight_decay if args.weight_decay is not None else d["weight_decay"]

    train(args.dataset, args.mode, args.arch, args.epochs, args.batch_size, lr, wd)
