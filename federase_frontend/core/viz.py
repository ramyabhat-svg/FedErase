"""Plotly figures: hospital network, metric charts, live curves."""
from __future__ import annotations
import math
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from .results import method_label, metric_label

HOSP = ["A", "B", "C", "D", "E"]
P = dict(text="#E8ECFF", muted="#8A94BF", server="#7C5CFF", server_hot="#B39DFF", node="#3B82F6", train="#F59E0B",
         up="#22C55E", down="#38BDF8", out="#6B7280", bad="#EF4444", unlearn="#14B8A6", db="#1E2A55", grid="rgba(138,148,191,.18)")
METHOD_COLOR = {"original": "#EF4444", "retrain": "#22C55E", "retrain_seed2": "#16A34A", "finetune": "#38BDF8",
                "grad_ascent": "#F59E0B", "federaser": "#A78BFA", "naive_removal": "#F472B6", "fedase_au": "#14B8A6"}


def _color(m): return METHOD_COLOR.get(m, "#94A3B8")


def _pos(i, r=1.0):
    a = math.radians(90 + 72 * i)
    return r * math.cos(a), r * math.sin(a)


def _layout(fig, height, title=None):
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=height,
                      margin=dict(l=10, r=10, t=44 if title else 14, b=10), font=dict(color=P["text"]),
                      title=dict(text=title, x=0.01, font=dict(size=15)) if title else None)
    return fig


# ---------------------------------------------------------------- network
def network_figure(status: dict, phase="idle", tone="train", sizes: dict | None = None, caption="", subcaption="", height=540):
    """status[h] in {'active','withdrawn'}; phase in idle|broadcast|local|upload|aggregate; tone train|unlearn."""
    base = P["unlearn"] if tone == "unlearn" else P["node"]
    fig = go.Figure()
    active = [i for i, h in enumerate(HOSP) if status.get(h) != "withdrawn"]
    for i, h in enumerate(HOSP):
        x, y = _pos(i); out = status.get(h) == "withdrawn"
        fig.add_trace(go.Scatter(x=[0, x], y=[0, y], mode="lines", hoverinfo="skip", showlegend=False,
                                 line=dict(color=P["out"] if out else "rgba(138,148,191,.5)", width=1.5 if out else 2.5,
                                           dash="dot" if out else "solid")))
    if phase in ("broadcast", "upload"):
        col = P["down"] if phase == "broadcast" else P["up"]
        for i in active:
            x, y = _pos(i); a, b = ((0.25, 0.72) if phase == "broadcast" else (0.72, 0.25))
            fig.add_annotation(x=x * b, y=y * b, ax=x * a, ay=y * a, xref="x", yref="y", axref="x", ayref="y",
                               showarrow=True, arrowhead=3, arrowsize=1.6, arrowwidth=3.5, arrowcolor=col, text="")
    # local data glyphs
    for i, h in enumerate(HOSP):
        x, y = _pos(i); dx, dy = _pos(i, 1.45); out = status.get(h) == "withdrawn"
        fig.add_trace(go.Scatter(x=[x * 1.2, dx], y=[y * 1.2, dy], mode="lines", hoverinfo="skip", showlegend=False,
                                 line=dict(color=P["muted"], width=1, dash="dot")))
        fig.add_trace(go.Scatter(x=[dx], y=[dy], mode="markers+text", text=["DB"], textfont=dict(size=11, color=P["text"]),
                                 marker=dict(symbol="square", size=34, color=P["db"], line=dict(color=P["out"] if out else P["muted"], width=1.5)),
                                 hovertext=f"Hospital {h}: raw records never leave the hospital", hoverinfo="text", showlegend=False))
        lab = "withdrawn" if out else (f"{sizes[h]:,} records<br>stay on-site" if sizes and h in sizes else "local data<br>stays on-site")
        fig.add_annotation(x=dx, y=dy - 0.17, text=lab, showarrow=False, font=dict(size=10, color=P["bad"] if out else P["muted"]))
    # hospitals
    xs, ys, cols, txt, hov = [], [], [], [], []
    for i, h in enumerate(HOSP):
        x, y = _pos(i); out = status.get(h) == "withdrawn"
        xs.append(x); ys.append(y)
        cols.append(P["out"] if out else (P["train"] if phase == "local" else base))
        txt.append("✕" if out else h)
        hov.append(f"Hospital {h} — {'WITHDRAWN' if out else 'participating'}")
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="markers+text", text=txt, textfont=dict(size=22, color="white"),
                             marker=dict(size=62, color=cols, line=dict(color="white", width=2)), hovertext=hov, hoverinfo="text", showlegend=False))
    for i, h in enumerate(HOSP):
        x, y = _pos(i)
        name = f"Hospital {h}"
        fig.add_annotation(x=x, y=y + (0.17 if y >= -0.5 else -0.17) * (1 if y >= -0.5 else 1), text=f"<b>{name}</b>", showarrow=False,
                           font=dict(size=11, color=P["bad"] if status.get(h) == "withdrawn" else P["text"]),
                           yshift=(24 if y >= -0.5 else -24), yanchor="middle")
        if status.get(h) == "withdrawn":
            fig.add_annotation(x=x, y=y, text="<b>WITHDRAWN</b>", showarrow=False, yshift=-44 if y >= -0.5 else 44,
                               font=dict(size=10, color=P["bad"]))
    # server
    fig.add_trace(go.Scatter(x=[0], y=[0], mode="markers+text", text=["SERVER"], textfont=dict(size=13, color="white"),
                             marker=dict(symbol="hexagon", size=96, color=P["server_hot"] if phase == "aggregate" else P["server"],
                                         line=dict(color="white", width=2.5 if phase == "aggregate" else 1.5)),
                             hovertext="Central aggregation server (FedAvg)", hoverinfo="text", showlegend=False))
    fig.add_annotation(x=0, y=-0.24, text="aggregation only", showarrow=False, font=dict(size=10, color=P["muted"]))
    if caption: fig.add_annotation(xref="paper", yref="paper", x=0.01, y=1.0, xanchor="left", yanchor="top", showarrow=False,
                                   text=f"<b>{caption}</b>", font=dict(size=15))
    if subcaption: fig.add_annotation(xref="paper", yref="paper", x=0.01, y=0.94, xanchor="left", yanchor="top", showarrow=False,
                                      text=subcaption, font=dict(size=11, color=P["muted"]))
    _layout(fig, height)
    fig.update_xaxes(visible=False, range=[-2.1, 2.1]); fig.update_yaxes(visible=False, range=[-1.95, 1.95], scaleanchor="x", scaleratio=1)
    return fig


# ---------------------------------------------------------------- results charts
def bar_with_seeds(df: pd.DataFrame, metric: str, methods: list, title=None):
    """Mean bar, ±1 std error bar, and every seed as a point (single configuration, single distribution)."""
    fig = go.Figure()
    for m in methods:
        s = df[df["method"] == m]
        s = s[s[metric].notna()] if metric in s else s.iloc[0:0]
        if s.empty: continue
        v = s[metric].astype(float); lab = method_label(m)
        sd = v.std(ddof=1) if len(v) > 1 else 0.0
        fig.add_trace(go.Bar(x=[lab], y=[v.mean()], marker_color=_color(m), opacity=0.72, showlegend=False,
                             error_y=dict(type="data", array=[sd], visible=len(v) > 1, color=P["text"]),
                             hovertemplate=f"{lab}<br>mean %{{y:.4f}}<extra></extra>"))
        seeds = [f"seed {int(x)}" for x in s["seed"]] if "seed" in s else [""] * len(v)
        fig.add_trace(go.Box(x=[lab] * len(v), y=v, boxpoints="all", jitter=0.55, pointpos=0, fillcolor="rgba(0,0,0,0)",
                             line=dict(color="rgba(0,0,0,0)"), marker=dict(color="white", size=7, line=dict(color="#0B1020", width=1)),
                             hovertext=seeds, hovertemplate="%{hovertext}: %{y:.4f}<extra></extra>", showlegend=False))
    _layout(fig, 420, title or metric_label(metric))
    fig.update_layout(yaxis_title=metric_label(metric), xaxis_title=None)
    fig.update_yaxes(gridcolor=P["grid"])
    return fig


def tradeoff(summary: pd.DataFrame, x: str, y: str, size: str | None = None):
    fig = go.Figure()
    for _, r in summary.iterrows():
        if pd.isna(r.get(f"{x}_mean")) or pd.isna(r.get(f"{y}_mean")): continue
        sz = 22
        if size and not pd.isna(r.get(f"{size}_mean")):
            mx = np.nanmax(summary[f"{size}_mean"]) or 1; sz = 14 + 34 * float(r[f"{size}_mean"]) / mx
        fig.add_trace(go.Scatter(x=[r[f"{x}_mean"]], y=[r[f"{y}_mean"]], mode="markers+text", name=r["label"], text=[r["label"]],
                                 textposition="top center", marker=dict(size=sz, color=_color(r["method"]), line=dict(color="white", width=1)),
                                 error_x=dict(type="data", array=[0 if pd.isna(r.get(f"{x}_std")) else r[f"{x}_std"]], thickness=1),
                                 error_y=dict(type="data", array=[0 if pd.isna(r.get(f"{y}_std")) else r[f"{y}_std"]], thickness=1),
                                 showlegend=False))
    _layout(fig, 460, f"{metric_label(y)} vs {metric_label(x)}" + (f"  (marker size = {metric_label(size)})" if size else ""))
    fig.update_xaxes(title=metric_label(x), gridcolor=P["grid"]); fig.update_yaxes(title=metric_label(y), gridcolor=P["grid"])
    return fig


def grouped_bars(models: dict, metrics: list, errs: dict | None = None, colors: dict | None = None):
    """models: {label: {metric: value or None}}. One small panel per metric."""
    metrics = [m for m in metrics if any(v.get(m) is not None for v in models.values())]
    if not metrics: return None
    n = len(metrics); cols = min(4, n); rows = math.ceil(n / cols)
    fig = make_subplots(rows=rows, cols=cols, subplot_titles=[metric_label(m) for m in metrics], vertical_spacing=0.2)
    for j, m in enumerate(metrics):
        r, c = divmod(j, cols)
        for lab, vals in models.items():
            v = vals.get(m)
            if v is None: continue
            e = (errs or {}).get(lab, {}).get(m)
            fig.add_trace(go.Bar(x=[lab], y=[v], name=lab, marker_color=(colors or {}).get(lab, "#94A3B8"), showlegend=(j == 0),
                                 error_y=dict(type="data", array=[e or 0], visible=e is not None), legendgroup=lab),
                          row=r + 1, col=c + 1)
    _layout(fig, 260 * rows + 60)
    fig.update_xaxes(showticklabels=False); fig.update_yaxes(gridcolor=P["grid"])
    fig.update_layout(legend=dict(orientation="h", y=-0.12), barmode="group")
    return fig


def live_curves(curves: list):
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    r = [c["round"] for c in curves]
    fig.add_trace(go.Scatter(x=r, y=[c["test_acc"] for c in curves], name="Clean test accuracy", mode="lines+markers", line=dict(color="#22C55E", width=3)), secondary_y=False)
    fig.add_trace(go.Scatter(x=r, y=[c["asr"] for c in curves], name="Backdoor ASR", mode="lines+markers", line=dict(color="#EF4444", width=3)), secondary_y=True)
    _layout(fig, 340, "Global model per FedAvg round (live, computed on the held-out test set)")
    fig.update_xaxes(title="Round", dtick=1); fig.update_yaxes(title="Accuracy", range=[0, 1.02], secondary_y=False, gridcolor=P["grid"])
    fig.update_yaxes(title="ASR", range=[0, 1.02], secondary_y=True, showgrid=False)
    fig.update_layout(legend=dict(orientation="h", y=-0.25))
    return fig


def update_norms(norms: list):
    """norms: list over rounds of {client_idx: ||delta||}."""
    fig = go.Figure()
    for i, h in enumerate(HOSP):
        fig.add_trace(go.Scatter(x=list(range(1, len(norms) + 1)), y=[n.get(i) for n in norms], name=f"Hospital {h}", mode="lines+markers"))
    _layout(fig, 340, "Size of each hospital's local update per round  (‖Δ‖₂, from the logged history)")
    fig.update_xaxes(title="Round", dtick=1, gridcolor=P["grid"]); fig.update_yaxes(title="‖Δ‖₂", gridcolor=P["grid"])
    return fig


def runtime_bars(times: dict):
    fig = go.Figure(go.Bar(x=list(times.keys()), y=list(times.values()), marker_color=[_color(k) for k in times.keys()],
                           text=[f"{v:.1f}s" for v in times.values()], textposition="outside"))
    _layout(fig, 320, "Measured wall-clock runtime in this live demo")
    fig.update_yaxes(title="seconds", gridcolor=P["grid"])
    return fig
