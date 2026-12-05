"""CSV loading / validation / aggregation. Never merges runs: each CSV (or each value of a `run` column) is one configuration."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd

METRICS = {  # key: (label, better)
    "test_acc": ("Clean test accuracy", "higher"),
    "asr": ("Backdoor ASR", "lower"),
    "A_audit_acc": ("Hospital A audit accuracy", "info"),
    "agree_clean": ("Clean prediction agreement", "higher"),
    "agree_trig": ("Triggered prediction agreement", "higher"),
    "js_clean": ("JS divergence (clean)", "lower"),
    "js_trig": ("JS divergence (triggered)", "lower"),
    "time_s": ("Runtime (s)", "lower"),
    "test_f1": ("Macro F1", "higher"), "test_rocauc": ("ROC-AUC", "higher"),
    "test_prec": ("Macro precision", "higher"), "test_rec": ("Macro recall", "higher"),
    "R_audit_acc": ("Retained-hospital audit accuracy", "higher"),
    "mia_auc": ("Membership-attack AUC", "info"), "tpr_at_1fpr": ("Membership TPR@1%FPR", "info"),
    "dist_ref2": ("Parameter distance to reference", "info"), "dist_to_retrain": ("Parameter distance to retrain", "info"),
    "time_incl_ref_s": ("Runtime incl. reference (s)", "lower"), "comm_MB": ("Simulated communication (MB)", "lower"),
}
CORE_METRICS = ["test_acc", "asr", "A_audit_acc", "agree_clean", "agree_trig", "js_clean", "js_trig", "time_s"]

METHOD_LABEL = {
    "original": "Original FedAvg", "retrain": "Full retraining (reference)",
    "retrain_seed2": "Retrain, 2nd seed (noise floor)", "finetune": "Fine-tuning",
    "grad_ascent": "Gradient ascent", "federaser": "FedEraser-style (simplified)",
    "naive_removal": "Naive removal", "fedase_au": "FedErase-AU (approx.)",
}
METHOD_ORDER = ["original", "retrain", "retrain_seed2", "finetune", "grad_ascent", "federaser", "naive_removal", "fedase_au"]


def method_label(m: str) -> str: return METHOD_LABEL.get(m, m)
def metric_label(k: str) -> str: return METRICS.get(k, (k, ""))[0]


def order_methods(methods):
    known = [m for m in METHOD_ORDER if m in methods]
    return known + sorted(m for m in methods if m not in METHOD_ORDER)


def looks_like_results(path: Path) -> bool:
    try:
        cols = pd.read_csv(path, nrows=0).columns
        return {"method", "dist"} <= set(c.strip() for c in cols)
    except Exception:
        return False


def discover_csvs(dirs) -> list[Path]:
    seen, out = set(), []
    for d in dirs:
        d = Path(d)
        if not d.is_dir(): continue
        for p in sorted(d.glob("*.csv")):
            rp = p.resolve()
            if rp in seen: continue
            seen.add(rp)
            if looks_like_results(p): out.append(p)
    return out


def load_csv(src) -> pd.DataFrame:
    df = pd.read_csv(src)
    df.columns = [c.strip() for c in df.columns]
    if "dist" in df: df["dist"] = df["dist"].astype(str).str.strip().str.lower()
    if "method" in df: df["method"] = df["method"].astype(str).str.strip()
    return df


def check(df: pd.DataFrame) -> list[tuple[str, str]]:
    """Return (level, message) issues. level in {'error','warning','info'}."""
    msgs = []
    for c in ("dist", "method"):
        if c not in df.columns: msgs.append(("error", f"Required column `{c}` is missing."))
    if msgs: return msgs
    if "seed" not in df.columns:
        msgs.append(("warning", "No `seed` column: seed-level variation cannot be shown."))
    else:
        keys = ["seed", "dist", "method"] + (["run"] if "run" in df.columns else [])
        dup = df.duplicated(keys, keep=False)
        if dup.any():
            msgs.append(("warning", f"{int(dup.sum())} rows share the same (seed, dist, method). The file may contain several "
                                    "experiment configurations stacked together; means below would silently mix them. "
                                    "Split the file or add a `run` column."))
        n = df.groupby(["dist", "method"])["seed"].nunique()
        if n.nunique() > 1:
            msgs.append(("info", "Methods have different numbers of seeds: " + ", ".join(f"{d}/{m}={v}" for (d, m), v in n.items())))
    missing = [m for m in CORE_METRICS if m not in df.columns]
    if missing: msgs.append(("info", "Metrics absent from this file (hidden in the UI): " + ", ".join(missing)))
    return msgs


def available_metrics(df: pd.DataFrame) -> list[str]:
    known = [k for k in METRICS if k in df.columns and pd.api.types.is_numeric_dtype(df[k])]
    return known


def aggregate(df: pd.DataFrame, dist: str, metrics: list[str]) -> pd.DataFrame:
    """Per-method mean/std/min/max/n for ONE distribution. std uses ddof=1 (NaN when n=1)."""
    sub = df[df["dist"] == dist]
    rows = []
    for m in order_methods(sub["method"].unique()):
        s = sub[sub["method"] == m]
        r = {"method": m, "label": method_label(m), "n_rows": len(s)}
        if "seed" in s: r["n_seeds"] = s["seed"].nunique()
        for k in metrics:
            v = s[k].dropna() if k in s else pd.Series(dtype=float)
            r[f"{k}_mean"] = v.mean() if len(v) else np.nan
            r[f"{k}_std"] = v.std(ddof=1) if len(v) > 1 else np.nan
            r[f"{k}_min"] = v.min() if len(v) else np.nan
            r[f"{k}_max"] = v.max() if len(v) else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def reference_note(df: pd.DataFrame, dist: str) -> str:
    """Detect which method the agreement columns were measured against (the one that agrees with itself at ~1.0)."""
    if "agree_trig" not in df.columns: return ""
    sub = df[df["dist"] == dist]
    g = sub.groupby("method")["agree_trig"].mean()
    refs = [m for m, v in g.items() if v > 0.9999]
    if not refs: return "Agreement/JS reference could not be identified from this file."
    return (f"Agreement and JS columns in this file are measured against **{method_label(refs[0])}** "
            f"(`{refs[0]}`, which scores 1.000 against itself by construction).")
