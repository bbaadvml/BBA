import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
CODE_DIR = HERE.parent
RESULTS_DIR = CODE_DIR / "Evaluate" / "Results"
SUMMARY_CSV = {"binary": RESULTS_DIR / "x" / "attack_summary.csv",
               "multi": RESULTS_DIR / "x_multi" / "attack_summary.csv"}
LOGS_JSON = RESULTS_DIR / "x" / "method_logs.json"
OUT_DIR = HERE / "Output"
TAB_DIR = OUT_DIR / "Tables"
FIG_DIR = OUT_DIR / "Figures"

DATASETS = {"binary": ["IDS", "IoMT", "LCLD", "SWaT"], "multi": ["IDS", "IoMT"]}
ARCHS = ["mlp", "cnn"]
ARCH_LABEL = {"mlp": "MLP", "cnn": "CNN"}
OBJ_LABEL = {1: "Untargeted", 0: "Targeted"}
ESTIMATORS = ["zeroth", "bandit"]
EST_LABEL = {"zeroth": "Zeroth", "bandit": "Bandit"}
EPS_MAIN = 0.15
SCALE = 100.0

REGIMES = {
    "bbba": dict(plot=r"BBBA ($\bullet f\,\times g$)",
                 tex=r"\textsc{BBBA} ($\bullet f\,\times g$)", color="#e87ba4", marker="x"),
    "cbba": dict(plot=r"CBBA ($\bullet f\,\bullet g$)",
                 tex=r"\textsc{CBBA} ($\bullet f\,\bullet g$)", color="#c98500", marker="s"),
    "pbba_BClfWCons": dict(plot=r"PBBA ($\bullet f\,\circ g$)",
                           tex=r"\textsc{PBBA} ($\bullet f\,\circ g$)", color="#2a78d6", marker="v"),
    "pbba_WClfBCons": dict(plot=r"PBBA ($\circ f\,\bullet g$)",
                           tex=r"\textsc{PBBA} ($\circ f\,\bullet g$)", color="#1baf7a", marker="^"),
    "cap": dict(plot=r"CAP ($\circ f\,\circ g$)",
                tex=r"\textsc{CAP} ($\circ f\,\circ g$)", color="#3a3a38", marker="o"),
}
BLACK_BOX = [r for r in REGIMES if r != "cap"]
WHITE_BOX = {"cap"}

METRICS = {
    "is_mclf": dict(label="Mclf.", tex=r"MCR", color="#2a78d6", hatch="", ls="--",
                    log_key="mclf_curve"),
    "is_feas": dict(label="Feasible", tex=r"FR", color="#c98500", hatch="////", ls=":",
                    log_key="feas_curve"),
    "asr": dict(label="ASR", tex=r"ASR", color="#1baf7a", hatch="", ls="-",
                log_key="best_asr_curve"),
}

REGIME_NOTE = (r"Each attack is labelled by what it observes of the classifier $f$ and "
               r"the constraints $g$, with $\bullet$ black-box, $\circ$ white-box and "
               r"$\times$ ignored. Zeroth and Bandit denote the gradient estimator.")


def method_name(regime, est=None):
    if regime == "cap":
        return "cap"
    if regime.startswith("pbba_"):
        return f"pbba_{est}{regime.split('_', 1)[1]}"
    return f"{regime}_{est}"


COLUMNS = [(r, e) for r in BLACK_BOX for e in ESTIMATORS] + [("cap", None)]


FIG_W = 7.0


def setup_style():
    plt.rcParams.update({
        "font.family": "serif", "font.size": 8, "axes.titlesize": 9,
        "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7,
        "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#888", "axes.grid": True, "grid.color": "#e6e6e6",
        "grid.linewidth": 0.6, "lines.linewidth": 1.6, "lines.markersize": 4,
        "pdf.fonttype": 42, "ps.fonttype": 42, "hatch.linewidth": 0.5,
    })


def save_fig(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"saved {path}")


def write_tex(text, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    print(f"saved {path}")


def load_summary(mode, path=None):
    path = Path(path or SUMMARY_CSV[mode])
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run summarize{'' if mode == 'binary' else '_multi'}.py first.")
    df = pd.read_csv(path)
    for col in ("dataset", "arch", "method", "epsilon"):
        if col not in df.columns:
            raise ValueError(f"{path} has no '{col}' column. The scripts need one row per "
                             f"dataset, arch, method and epsilon.")
    if "is_untar" not in df.columns:
        df["is_untar"] = 1
    df["epsilon"] = df["epsilon"].round(3)
    return df


def settings(mode):
    if mode == "binary":
        return [(ds, 1, ds) for ds in DATASETS[mode]]
    return [(ds, u, f"{ds}, {OBJ_LABEL[u].lower()}") for ds in DATASETS[mode] for u in (1, 0)]


def select(df, dataset=None, arch=None, is_untar=None, eps=None, method=None):
    m = np.ones(len(df), dtype=bool)
    if dataset is not None:
        m &= (df.dataset == dataset).values
    if arch is not None:
        m &= (df.arch == arch).values
    if is_untar is not None:
        m &= (df.is_untar == is_untar).values
    if eps is not None:
        m &= np.isclose(df.epsilon.values, eps)
    if method is not None:
        m &= (df.method == method).values
    return df[m]


def cell(df, method, metric="asr"):
    r = df[df.method == method]
    if r.empty:
        return np.nan, np.nan
    if len(r) > 1:
        raise ValueError(f"{len(r)} rows for {method}. Filter on dataset, arch, goal and epsilon first.")
    return r[f"{metric}_mean"].iloc[0] * SCALE, r[f"{metric}_std"].iloc[0] * SCALE


def load_logs(path=None):
    path = Path(path or LOGS_JSON)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run summarize.py first.")
    with open(path) as f:
        return json.load(f)


def log_curve(logs, dataset, arch, method, eps, key):
    entry = logs.get(f"{dataset}_{arch}_{method}")
    if entry is None:
        return None
    eps_key = next((k for k in entry if np.isclose(float(k), eps)), None)
    if eps_key is None or key not in entry[eps_key]:
        return None
    c = entry[eps_key][key]
    return np.asarray(c["mean"], float) * SCALE, np.asarray(c["std"], float) * SCALE


def table_env(body, caption, label, colspec, star=True, size=None, colsep="3.2pt"):
    env = "table*" if star else "table"
    return "\n".join([
        rf"\begin{{{env}}}[t]", r"\centering",
        rf"\setlength{{\tabcolsep}}{{{colsep}}}", *([size] if size else []),
        r"\begin{tabular}{" + colspec + "}", r"\toprule",
        *body,
        r"\bottomrule", r"\end{tabular}",
        r"\caption{" + caption + "}", r"\label{" + label + "}",
        rf"\end{{{env}}}", "",
    ])


def regime_header(first_cols):
    n_left = len(first_cols)
    top, rules, col = [""] * n_left, [], n_left + 1
    for reg in BLACK_BOX:
        top.append(rf"\multicolumn{{2}}{{c}}{{{REGIMES[reg]['tex']}}}")
        rules.append(rf"\cmidrule(lr){{{col}-{col + 1}}}")
        col += 2
    top.append(REGIMES["cap"]["tex"])
    sub = list(first_cols) + [EST_LABEL[e] for e in ESTIMATORS] * len(BLACK_BOX) + [""]
    return [" & ".join(top) + r" \\", "".join(rules), " & ".join(sub) + r" \\", r"\midrule"]


def fmt(mu, sd=None, bold=False, gray=False):
    if np.isnan(mu):
        return "--"
    s = f"{mu:.1f}"
    if bold:
        s = rf"\textbf{{{s}}}"
    if sd is not None and not np.isnan(sd):
        s = rf"{s}\std{{{sd:.1f}}}"
    if gray:
        s = rf"\textcolor{{gray}}{{{s}}}"
    return s


def asr_row(sub, with_std=True):
    vals = {(r, e): cell(sub, method_name(r, e)) for r, e in COLUMNS}
    bb = [v[0] for (r, _), v in vals.items() if r not in WHITE_BOX and not np.isnan(v[0])]
    best = max(bb) if bb else np.nan
    return [fmt(mu, sd if with_std else None,
                bold=(r not in WHITE_BOX and abs(mu - best) < 0.05),
                gray=(r in WHITE_BOX))
            for (r, e), (mu, sd) in vals.items()]
