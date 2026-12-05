"""FedErase — Client-Level Federated Unlearning in Healthcare Networks (Streamlit frontend).
Frontend only: the research code (federase_v2.py / v3) and CSV results are read, never modified."""
from __future__ import annotations
import importlib.util
import time
from dataclasses import replace
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st

from core import results as R, viz as V, bridge as B

st.set_page_config(page_title="FedErase", page_icon="🏥", layout="wide", initial_sidebar_state="expanded")
ss = st.session_state

PAGES = ["🏠 Overview", "1 · Federated Training", "2 · Hospital Withdrawal", "3 · Unlearning Engine",
         "4 · Forgetting Verification", "📊 Results Explorer", "ℹ️ Methodology"]
LIVE_MODE, SIM_MODE = "Live execution (real model)", "Visual simulation (animation only)"
VER_KEYS = ["test_acc", "asr", "A_audit_acc", "agree_clean", "agree_trig", "js_clean", "js_trig", "time_s"]
METHODS = {  # key -> (title, caption)
    "retrain_indep": ("Full retraining (independent re-run)",
                      "Retrains FedAvg from scratch on the remaining hospitals only. The reference model is always trained first; "
                      "this second retrain (different seed) shows how much two honest retrains differ from each other."),
    "finetune": ("Fine-tuning", "Continues FedAvg from the ORIGINAL global model on the remaining hospitals only. "
                                "No explicit removal step — the withdrawn hospital's influence is only diluted."),
    "grad_ascent": ("Gradient ascent", "The withdrawing hospital runs bounded gradient ASCENT on its own data locally, then the remaining "
                                       "hospitals run recovery rounds. (Uses the withdrawing hospital's data on its own side.)"),
    "federaser": ("FedEraser-style (simplified)", "Replays the logged updates of the remaining hospitals, re-estimating each direction with short "
                                                  "calibration training and keeping the logged update norm. A simplified project implementation "
                                                  "inspired by FedEraser — NOT the canonical paper algorithm."),
}
LABEL = {"original": "Original global model", "retrain_ref": "Full retraining reference", **{k: v[0] for k, v in METHODS.items()}}
COLOR = {"Original global model": "#EF4444", "Full retraining reference": "#22C55E"}

st.markdown("""<style>
.block-container{padding-top:1.6rem;max-width:1400px}
.hero{background:linear-gradient(120deg,#1B2352 0%,#2B1B5E 55%,#0F3B4C 100%);border:1px solid #2E3A78;border-radius:18px;padding:22px 28px;margin-bottom:14px}
.hero h1{margin:0;font-size:1.9rem}.hero p{margin:.35rem 0 0;color:#B9C3F2}
.card{background:#131A33;border:1px solid #243061;border-radius:14px;padding:14px 16px;height:100%}
.card h4{margin:.1rem 0 .3rem}.card p{color:#AEB8E8;font-size:.9rem;margin:0}
.stepper{display:flex;gap:8px;margin:2px 0 14px}.step{flex:1;padding:8px 12px;border-radius:10px;font-size:.88rem;border:1px solid #243061;background:#101733;color:#7F8ABF}
.step.done{border-color:#22C55E;color:#86EFAC;background:#0E2A22}.step.active{border-color:#7C5CFF;color:#fff;background:#251C5C;font-weight:600}
.badge{display:inline-block;padding:3px 10px;border-radius:999px;font-size:.78rem;font-weight:600;margin-right:6px}
.b-live{background:#0E2A22;color:#86EFAC;border:1px solid #22C55E}.b-sim{background:#33260A;color:#FCD34D;border:1px solid #F59E0B}.b-csv{background:#0E2338;color:#7DD3FC;border:1px solid #38BDF8}
</style>""", unsafe_allow_html=True)


# ---------------------------------------------------------------- helpers
_ctr = [0]  # script is re-executed on every rerun, so keys are unique within a run


def _key():
    _ctr[0] += 1
    return f"fe_el_{_ctr[0]}"


def pchart(c, fig):
    try: c.plotly_chart(fig, width="stretch", key=_key())
    except TypeError: c.plotly_chart(fig, use_container_width=True, key=_key())


def show_df(df, c=st, **kw):
    try: c.dataframe(df, width="stretch", hide_index=True, key=_key(), **kw)
    except TypeError:
        try: c.dataframe(df, use_container_width=True, hide_index=True, **kw)
        except TypeError: c.dataframe(df, **kw)


def go_to(page): ss.nav = page


def hero(title, sub):
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{sub}</p></div>', unsafe_allow_html=True)


def card(title, body): return f'<div class="card"><h4>{title}</h4><p>{body}</p></div>'


def fmt(v, d=3):
    return "—" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{d}f}"


@st.cache_resource(show_spinner=False)
def load_research_cached(path: str, mtime: float): return B.load_research(path)


@st.cache_data(show_spinner=False)
def read_csv_cached(path: str, mtime: float): return R.load_csv(path)


for k, v in dict(nav=PAGES[0], mode=LIVE_MODE, live=None, sim_trained=False, sim_rounds=0, withdrawn=None, unl={}, unl_meta={},
                 sim_unlearned=[], verified=False, research_path="", results_dir="").items():
    ss.setdefault(k, v)

script = B.find_script(ss.research_path)
FE_AVAIL = script is not None and importlib.util.find_spec("torch") is not None   # cheap check, does NOT import torch
FE, FE_MSG, LIVE = None, "Research code and PyTorch are imported only when a live page opens.", False


def trained(): return ss.live is not None or ss.sim_trained
def n_rounds(): return ss.live["cfg"].rounds if ss.live else ss.sim_rounds
def sizes_by_letter(): return {V.HOSP[k]: n for k, n in ss.live["S"]["sizes"].items()} if ss.live else None
def status_map(): return {h: ("withdrawn" if ss.withdrawn == i else "active") for i, h in enumerate(V.HOSP)}


def mode_banner():
    if ss.mode == LIVE_MODE and FE is None:
        st.error(f"Live execution is unavailable: {FE_MSG}  Falling back to visual simulation (animation only, no metrics).")
    elif LIVE:
        st.markdown('<span class="badge b-live">LIVE · real model execution via your research code</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="badge b-sim">VISUAL SIMULATION · animation only — no model is trained and no metrics are produced</span>', unsafe_allow_html=True)


def stepper():
    done = [trained(), ss.withdrawn is not None, bool(ss.unl) or bool(ss.sim_unlearned), ss.verified]
    names = ["① Federated Training", "② Hospital Withdrawal", "③ Unlearning", "④ Verification"]
    cur = next((i for i, d in enumerate(done) if not d), 3)
    html = "".join(f'<div class="step {"done" if done[i] else ("active" if i == cur else "")}">{"✓ " if done[i] else ""}{n}</div>' for i, n in enumerate(names))
    st.markdown(f'<div class="stepper">{html}</div>', unsafe_allow_html=True)


def draw(ph, status, phase, tone="train", sizes=None, cap="", sub=""):
    pchart(ph, V.network_figure(status, phase, tone, sizes, cap, sub))


def need(cond, msg, target):
    if not cond:
        st.info(msg); st.button(f"Go to {target} →", on_click=go_to, args=(target,)); st.stop()


def reset_downstream():
    ss.withdrawn = None; ss.unl = {}; ss.unl_meta = {}; ss.sim_unlearned = []; ss.verified = False


# ---------------------------------------------------------------- results picker
def results_sources():
    dirs = [Path.cwd().parent, Path.cwd(), Path.cwd() / "results", Path.cwd().parent / "results"]
    if ss.results_dir: dirs.insert(0, Path(ss.results_dir))
    return R.discover_csvs(dirs)


def pick_results(prefix, label="Experiment results file"):
    """Returns (df, name) for ONE configuration, or (None, None). Files are never merged."""
    paths = {p.name: p for p in results_sources()}
    up = st.file_uploader("…or upload a results CSV", type="csv", key=f"{prefix}_up")
    options = list(paths) + (["📎 uploaded file"] if up else [])
    if not options:
        st.info("No results CSV found. Put CSVs next to the project (or in `results/`), set the folder in the sidebar, or upload one.")
        return None, None
    default = options.index("📎 uploaded file") if up else 0
    sel = st.selectbox(label, options, index=default, key=f"{prefix}_sel")
    df = R.load_csv(up) if sel == "📎 uploaded file" else read_csv_cached(str(paths[sel]), paths[sel].stat().st_mtime)
    name = sel
    issues = R.check(df)
    for lvl, msg in issues:
        {"error": st.error, "warning": st.warning, "info": st.caption}[lvl](msg)
    if any(l == "error" for l, _ in issues): return None, None
    if "run" in df.columns:
        run = st.selectbox("Experiment configuration (`run` column — one configuration at a time)", sorted(df["run"].astype(str).unique()), key=f"{prefix}_run")
        df = df[df["run"].astype(str) == run]; name = f"{sel} › {run}"
    return df, name


# ---------------------------------------------------------------- pages
def page_overview():
    hero("FedErase — Client-Level Federated Unlearning in Healthcare Networks",
         "Five simulated hospitals train a shared model with FedAvg. One hospital withdraws. We remove its influence from the global model and verify what was actually forgotten.")
    c = st.columns(4)
    for col, (t, b) in zip(c, [("① Federated Training", "Five hospitals train locally; only weights reach the server."),
                                ("② Hospital Withdrawal", "Pick a hospital to leave. Its logged contribution becomes the unlearning target."),
                                ("③ Unlearning Engine", "Fine-tuning, gradient ascent, FedEraser-style, or full retraining."),
                                ("④ Verification", "Compare original, unlearned and retrained reference on backdoor ASR, agreement and JS.")]):
        col.markdown(card(t, b), unsafe_allow_html=True)
    st.write("")
    st.button("▶ Start the guided demo", type="primary", on_click=go_to, args=(PAGES[1],))
    st.markdown("### What is connected to real execution?")
    n_csv = len(results_sources())
    rows = [
        ("Federated training (FedAvg rounds)", "LIVE" if FE_AVAIL else "Visual only", "Calls `fedavg()` from your research file one round at a time." if FE_AVAIL else "Research script or PyTorch not found."),
        ("Training metrics, update norms", "LIVE" if FE_AVAIL else "Unavailable", "Computed from the real model after each round."),
        ("Hospital network animation", "Visual", "Always an illustration; the phases mirror what the real code does."),
        ("Hospital withdrawal", "Frontend logic", "Excludes the chosen hospital from every correction step; contribution stats are real in live mode."),
        ("Fine-tuning · Gradient ascent · FedEraser-style · Full retraining", "LIVE" if FE_AVAIL else "Visual only", "Your `finetune`, `grad_ascent`, `federaser`, `fedavg` functions."),
        ("Verification (live run)", "LIVE" if FE_AVAIL else "Unavailable", "Single seed — see Results Explorer for seed-level variation."),
        ("Results Explorer / CSV verification", "CSV", f"{n_csv} results file(s) discovered. Never merges configurations."),
    ]
    show_df(pd.DataFrame(rows, columns=["Component", "Status", "Notes"]))
    st.caption(f"PyTorch installed: {'✅' if importlib.util.find_spec('torch') else '❌'}   ·   Research script: {('✅ ' + script.name) if script else '❌ not found'}   ·   Live mode loads them when you open step 1.")


def page_training():
    hero("1 · Federated Training", "Five hospitals, one aggregation server. Raw records never leave a hospital — only model weights travel.")
    stepper(); mode_banner()
    left, right = st.columns([3, 2], gap="large")
    with right:
        st.markdown("#### Configuration")
        rounds = st.slider("FedAvg rounds", 3, 30, 10, key="cfg_rounds")
        dis = not LIVE
        c1, c2 = st.columns(2)
        local_ep = c1.slider("Local epochs", 1, 3, 2, key="cfg_ep", disabled=dis)
        poison = c2.slider("Backdoor fraction", 0.1, 0.8, 0.5, 0.1, key="cfg_poison", disabled=dis,
                           help="Share of the probe hospital's records carrying the trigger patch (the project's best config uses 0.5).")
        dist = st.radio("Data distribution", ["IID", "Non-IID"], horizontal=True, key="cfg_dist", disabled=dis)
        c3, c4 = st.columns(2)
        probe = c3.selectbox("Backdoor-probe hospital", V.HOSP, 0, key="cfg_probe", disabled=dis,
                             help="Experiments plant the backdoor in Hospital A. Keep A unless you want to explore.")
        seed = c4.number_input("Seed", 0, 999, 0, key="cfg_seed", disabled=dis)
        data = st.radio("Dataset", ["PneumoniaMNIST", "Synthetic smoke-test"], horizontal=True, key="cfg_data", disabled=dis)
        if LIVE: st.caption("Live runs execute real training on this machine; more rounds/epochs = longer. Results differ slightly from the CSV runs (see Methodology).")
        start = st.button("▶ Start Training", type="primary")
    with left:
        ph = st.empty(); prog = st.progress(0.0, text="Ready"); chart_ph = st.empty()
    status = {h: "active" for h in V.HOSP}
    sizes = sizes_by_letter()
    draw(ph, status, "idle", "train", sizes, "Hospital network", "Press Start Training to begin federated learning")

    if start:
        reset_downstream()
        if LIVE:
            cfg = B.LiveConfig(seed=int(seed), rounds=rounds, local_ep=local_ep, poison_frac=float(poison), noniid=(dist == "Non-IID"),
                               synthetic=(data != "PneumoniaMNIST"), probe=V.HOSP.index(probe))
            with st.spinner("Loading data and partitioning hospitals…"):
                S = B.build_setup(FE, cfg)
            sizes = {V.HOSP[k]: n for k, n in S["sizes"].items()}
            model = B.new_model(FE, S["init_flat"]); hist, curves, norms, ct = [], [], [], 0.0
            for r in range(cfg.rounds):
                cap = f"Round {r + 1}/{cfg.rounds}"
                draw(ph, status, "broadcast", "train", sizes, cap, "Server sends the current global weights to every hospital"); time.sleep(0.25)
                draw(ph, status, "local", "train", sizes, cap, "Each hospital trains on its own records (REAL local training)")
                t0 = time.time(); norms.append(B.global_round(FE, model, S, cfg, r, hist)); ct += time.time() - t0
                draw(ph, status, "upload", "train", sizes, cap, "Hospitals upload weight updates only — never raw data"); time.sleep(0.2)
                draw(ph, status, "aggregate", "train", sizes, cap, "Server computes the FedAvg weighted average")
                curves.append(dict(round=r + 1, **B.quick_eval(FE, model, S)))
                prog.progress((r + 1) / cfg.rounds, text=f"Round {r + 1}/{cfg.rounds} · test acc {curves[-1]['test_acc']:.3f} · ASR {curves[-1]['asr']:.3f}")
                pchart(chart_ph, V.live_curves(curves))
            ss.live = dict(cfg=cfg, S=S, g0_flat=FE.flat(model).detach().cpu().clone(), hist=hist, curves=curves, norms=norms, train_time=ct)
            ss.sim_trained = False
            draw(ph, status, "idle", "train", sizes, "Global model ready", f"{cfg.rounds} FedAvg rounds finished (real execution)")
        else:
            ss.live = None
            for r in range(rounds):
                cap = f"Round {r + 1}/{rounds}  ·  SIMULATED"
                for ph_name, sub in [("broadcast", "Server sends the global weights"), ("local", "Hospitals train on local data (animation)"),
                                     ("upload", "Hospitals upload weight updates only"), ("aggregate", "Server aggregates (FedAvg)")]:
                    draw(ph, status, ph_name, "train", None, cap, sub + " — illustration only"); time.sleep(0.3)
                prog.progress((r + 1) / rounds, text=f"Round {r + 1}/{rounds} (simulated)")
            ss.sim_trained, ss.sim_rounds = True, rounds
            draw(ph, status, "idle", "train", None, "Global model ready (simulated)", "No real model was trained in this mode")
    if ss.live is not None:
        live = ss.live; cfg = live["cfg"]
        prog.progress(1.0, text=f"Done · {cfg.rounds} rounds")
        pchart(chart_ph, V.live_curves(live["curves"]))
        fin = live["curves"][-1]; m = st.columns(4)
        m[0].metric("Clean test accuracy", f"{fin['test_acc']:.3f}"); m[1].metric("Backdoor ASR", f"{fin['asr']:.3f}")
        m[2].metric("Training compute time", f"{live['train_time']:.1f}s"); m[3].metric("Distribution", "Non-IID" if cfg.noniid else "IID")
        t1, t2 = st.tabs(["Hospital updates", "Data at each hospital"])
        with t1: pchart(t1, V.update_norms(live["norms"]))
        with t2:
            S = live["S"]; N = sum(S["sizes"].values())
            show_df(pd.DataFrame([dict(Hospital=V.HOSP[k], Records=n, **{"FedAvg weight n/N": round(n / N, 3)},
                                        **{"Backdoor probe": f"{S['n_poisoned']} poisoned" if k == cfg.probe else "—"}) for k, n in S["sizes"].items()]), t2)
    elif ss.sim_trained:
        st.success("Simulated training finished. Switch to Live execution in the sidebar to train a real model.")
    if trained():
        st.button("Next: Hospital Withdrawal →", type="primary", on_click=go_to, args=(PAGES[2],))


def page_withdrawal():
    hero("2 · Hospital Withdrawal", "A hospital leaves the network. Its records can be deleted — but the global model already learned from them.")
    stepper(); mode_banner()
    need(trained(), "Train the federated model first.", PAGES[1])
    live = ss.live
    c1, c2 = st.columns([3, 2], gap="large")
    default = live["cfg"].probe if live else 0
    with c2:
        choice = st.radio("Select the hospital that withdraws", V.HOSP, index=default if ss.withdrawn is None else ss.withdrawn, horizontal=True, key="wd_choice")
        go = st.button(f"🚨 Withdraw Hospital {choice}", type="primary")
        if ss.withdrawn is not None: st.button("↩ Undo withdrawal", on_click=reset_downstream)
    ph = c1.empty()
    if go:
        reset_downstream(); ss.withdrawn = V.HOSP.index(choice)
    wid = ss.withdrawn
    draw(ph, status_map(), "idle", "train", sizes_by_letter(), "Hospital network" if wid is None else f"Hospital {V.HOSP[wid]} has withdrawn",
         "Select a hospital and press the red button" if wid is None else "The remaining four hospitals will carry on")
    with c2:
        if wid is None: st.info("Nothing withdrawn yet.")
        else:
            h = V.HOSP[wid]; rem = [x for x in V.HOSP if x != h]
            st.error(f"**Hospital {h} withdrawn.** Remaining participants: {', '.join(rem)}.")
            st.markdown(f"Deleting Hospital {h}'s records does **not** remove its influence from the global weights. Over {n_rounds()} FedAvg rounds the server "
                        f"added its weighted update every round. **That historical contribution is the target of unlearning.**")
            if live:
                ci = B.contribution_info(FE, live["hist"], live["S"], wid)
                a, b, c = st.columns(3)
                a.metric("Hospital records", f"{ci['n']:,}"); b.metric("Aggregation weight n/N", f"{ci['weight']:.3f}"); c.metric("Logged rounds", ci["rounds"])
                st.caption(f"Norm of Hospital {h}'s summed weighted contribution ‖Σₜ (n/N)·Δₜ‖₂ = {ci['norm']:.3f} (real, from the logged history).")
                if wid != live["cfg"].probe:
                    st.warning(f"The backdoor probe lives in Hospital {V.HOSP[live['cfg'].probe]}, not {h}. Withdrawing {h} will NOT remove the backdoor, "
                               "so ASR is expected to stay high — a useful illustration of why the probe hospital must be the one withdrawn.")
            st.button("Next: Unlearning Engine →", type="primary", on_click=go_to, args=(PAGES[3],))


def page_unlearning():
    hero("3 · Unlearning Engine", "Choose methods to remove the withdrawn hospital's influence. Only the remaining hospitals take part in correction.")
    stepper(); mode_banner()
    need(trained() and ss.withdrawn is not None, "Withdraw a hospital first.", PAGES[2])
    wid = ss.withdrawn; h = V.HOSP[wid]; status = status_map()
    left, right = st.columns([3, 2], gap="large")
    with right:
        st.markdown(f"#### Methods (Hospital {h} excluded)")
        chosen = [k for k, (t, cap) in METHODS.items() if st.checkbox(t, value=(k == "federaser"), key=f"m_{k}", help=cap)]
        for k in chosen: st.caption(f"**{METHODS[k][0]}** — {METHODS[k][1]}")
        cfg0 = ss.live["cfg"] if ss.live else B.LiveConfig()
        with st.expander("Method parameters (defaults = best configuration `run_cal2_rec2`)"):
            a, b = st.columns(2)
            cal = a.number_input("FedEraser calibration epochs", 1, 5, cfg0.cal_ep, key="p_cal", disabled=not LIVE)
            stride = b.number_input("FedEraser stride", 1, 8, cfg0.stride, key="p_stride", disabled=not LIVE)
            recd = a.number_input("Recovery divisor (rounds ÷ d)", 1, 8, cfg0.rec_div, key="p_recd", disabled=not LIVE)
            ga = b.number_input("Gradient-ascent epochs", 1, 3, cfg0.ga_steps, key="p_ga", disabled=not LIVE)
        run = st.button("⚙️ Run unlearning", type="primary", disabled=not chosen)
    with left:
        ph = st.empty(); prog = st.progress(0.0, text="Ready"); out = st.container()
    sizes = sizes_by_letter()
    draw(ph, status, "idle", "unlearn", sizes, f"Hospital {h} withdrawn", "Select methods and press Run unlearning")
    if run and LIVE:
        live = ss.live; S = live["S"]; cfg = replace(live["cfg"], cal_ep=int(cal), stride=int(stride), rec_div=int(recd), ga_steps=int(ga))

        def cb_factory(label):
            def cb(r, n):
                draw(ph, status, "upload", "unlearn", sizes, f"{label}: round {r}/{n}", "Remaining hospitals send corrected updates"); time.sleep(0.12)
                draw(ph, status, "aggregate", "unlearn", sizes, f"{label}: round {r}/{n}", "Server aggregates the correction")
                prog.progress(r / n, text=f"{label}: round {r}/{n}")
                if r < n: draw(ph, status, "local", "unlearn", sizes, f"{label}: round {r + 1}/{n}", "Remaining hospitals train")
            return cb
        if "retrain_ref" not in ss.unl:
            draw(ph, status, "local", "unlearn", sizes, "Training full-retraining reference", "Remaining hospitals only, from scratch")
            m, dt = B.run_method(FE, "retrain_ref", S, live["hist"], live["g0_flat"], wid, cfg, cb_factory("Full retraining reference"))
            ss.unl["retrain_ref"] = dict(flat=FE.flat(m).detach().cpu().clone(), time=dt, metrics=None)
            ss.unl_meta["ref"] = B.ref_probs(FE, m, S)
            ss.unl["retrain_ref"]["metrics"] = B.full_eval(FE, m, S, wid, None)
            g0m = B.new_model(FE, live["g0_flat"])
            ss.unl_meta["orig"] = B.full_eval(FE, g0m, S, wid, ss.unl_meta["ref"]); ss.unl_meta["orig"]["time_s"] = live["train_time"]
            ss.unl["retrain_ref"]["metrics"]["time_s"] = dt
        for k in chosen:
            lab = METHODS[k][0]
            if k == "federaser":
                draw(ph, status, "local", "unlearn", sizes, lab, "Replaying logged updates with calibration (single call — no per-round progress)")
                prog.progress(0.5, text=f"{lab}: running…")
            else:
                draw(ph, status, "broadcast", "unlearn", sizes, lab, "Server sends the current model to the remaining hospitals"); time.sleep(0.2)
            m, dt = B.run_method(FE, k, S, live["hist"], live["g0_flat"], wid, cfg, cb_factory(lab))
            met = B.full_eval(FE, m, S, wid, ss.unl_meta["ref"]); met["time_s"] = dt
            ss.unl[k] = dict(flat=FE.flat(m).detach().cpu().clone(), time=dt, metrics=met)
            prog.progress(1.0, text=f"{lab} finished in {dt:.1f}s")
        draw(ph, status, "idle", "unlearn", sizes, "Unlearning finished", "Open Forgetting Verification to compare the models")
    elif run:
        for k in chosen:
            lab = METHODS[k][0]; n = 3 if k == "federaser" else 4
            for r in range(n):
                cap = f"{lab}: step {r + 1}/{n} · SIMULATED"
                for p, sub in [("broadcast", "Server sends model to remaining hospitals"), ("local", "Remaining hospitals train"), ("upload", "Updates uploaded"), ("aggregate", "Server aggregates")]:
                    draw(ph, status, p, "unlearn", None, cap, sub + " — illustration only"); time.sleep(0.2)
                prog.progress((r + 1) / n, text=cap)
            if k not in ss.sim_unlearned: ss.sim_unlearned.append(k)
        draw(ph, status, "idle", "unlearn", None, "Unlearning animation finished (simulated)", "No model was changed; runtime is not reported in simulation")
    with out:
        done = [k for k in METHODS if k in ss.unl]
        if done and LIVE:
            times = {LABEL["retrain_ref"]: ss.unl["retrain_ref"]["time"], **{LABEL[k]: ss.unl[k]["time"] for k in done}}
            pchart(out, V.runtime_bars(times))
            st.caption("Runtimes are wall-clock seconds on this machine for this single live run. Fine-tuning/gradient-ascent/FedEraser use the recovery budget set above.")
        elif ss.sim_unlearned:
            st.info("Simulation shows the workflow only. Use Live execution, or the CSV verification on the next page, for real numbers.")
        if done or ss.sim_unlearned:
            st.button("Next: Forgetting Verification →", type="primary", on_click=go_to, args=(PAGES[4],))


def page_verification():
    hero("4 · Forgetting Verification", "Does the unlearned model behave like a model that never saw the withdrawn hospital?")
    stepper(); mode_banner()
    src = st.radio("Data source", ["Live demo run", "Experiment CSV (mean ± std over seeds)"], horizontal=True)
    if src.startswith("Live"):
        need(bool(ss.unl) and "retrain_ref" in ss.unl, "Run at least one unlearning method live first (this view needs real models).", PAGES[3])
        ss.verified = True
        done = [k for k in METHODS if k in ss.unl]
        if not done: st.info("Run a method on the previous page."); st.stop()
        k = st.selectbox("Unlearned model to inspect", done, format_func=lambda x: METHODS[x][0])
        st.markdown('<span class="badge b-live">LIVE · single seed · numbers from this session only</span>', unsafe_allow_html=True)
        models = {LABEL["original"]: ss.unl_meta["orig"], LABEL[k]: ss.unl[k]["metrics"], LABEL["retrain_ref"]: ss.unl["retrain_ref"]["metrics"]}
        wl = f"Hospital {V.HOSP[ss.withdrawn]} audit accuracy"
        render_comparison(models, wl)
    else:
        st.markdown('<span class="badge b-csv">CSV · actual experiment results · one configuration at a time</span>', unsafe_allow_html=True)
        df, name = pick_results("ver")
        if df is None: return
        ss.verified = True
        dists = sorted(df["dist"].unique()); dist = st.radio("Distribution", dists, horizontal=True, key="ver_dist",
                                                              format_func=lambda d: {"iid": "IID", "noniid": "Non-IID"}.get(d, d))
        mets = [m for m in VER_KEYS if m in df.columns]
        agg = R.aggregate(df, dist, mets).set_index("method")
        cands = [m for m in ["finetune", "grad_ascent", "federaser", "retrain_seed2", "naive_removal", "fedase_au"] if m in agg.index]
        if not cands or "original" not in agg.index or "retrain" not in agg.index:
            st.warning("This file needs `original`, `retrain` and at least one method row."); return
        k = st.selectbox("Unlearned model", cands, format_func=R.method_label)
        models, errs = {}, {}
        for key, lab in (("original", LABEL["original"]), (k, R.method_label(k)), ("retrain", LABEL["retrain_ref"])):
            models[lab] = {m: (None if pd.isna(agg.loc[key, f"{m}_mean"]) else float(agg.loc[key, f"{m}_mean"])) for m in mets}
            errs[lab] = {m: (None if pd.isna(agg.loc[key, f"{m}_std"]) else float(agg.loc[key, f"{m}_std"])) for m in mets}
        st.caption(f"{name} · {int(agg.loc[k, 'n_seeds']) if 'n_seeds' in agg else '?'} seeds per method · bars show mean ± 1 std.")
        render_comparison(models, "Hospital A audit accuracy", errs)
        note = R.reference_note(df, dist)
        if note: st.caption(note)


def render_comparison(models: dict, wl: str, errs: dict | None = None):
    keys = [m for m in VER_KEYS if any(v.get(m) is not None for v in models.values())]
    labs = list(models)
    rows = []
    for m in keys:
        r = {"Metric": wl if m == "A_audit_acc" else R.metric_label(m)}
        for lab in labs:
            v = models[lab].get(m); e = (errs or {}).get(lab, {}).get(m)
            r[lab] = "—" if v is None else (f"{v:.3f} ± {e:.3f}" if e is not None else f"{v:.3f}")
        rows.append(r)
    show_df(pd.DataFrame(rows))
    st.caption("“—” = not applicable (the reference compared with itself, or a metric absent from this source). Lower ASR, JS and runtime are better; higher accuracy and agreement are better.")
    orig, unl, ref = (models[l] for l in labs)
    if all(x.get("asr") is not None for x in (orig, unl, ref)):
        c = st.columns(4)
        c[0].metric("Backdoor ASR: original → unlearned", f"{unl['asr']:.3f}", f"{unl['asr'] - orig['asr']:+.3f} vs original", delta_color="inverse")
        c[1].metric("ASR gap to retrained reference", f"{unl['asr'] - ref['asr']:+.3f}", help="Closer to 0 means the unlearned model behaves more like retraining.")
        if unl.get("test_acc") is not None: c[2].metric("Clean test accuracy", f"{unl['test_acc']:.3f}", f"{unl['test_acc'] - orig['test_acc']:+.3f} vs original")
        if unl.get("agree_trig") is not None: c[3].metric("Triggered agreement with reference", f"{unl['agree_trig']:.3f}")
    fig = V.grouped_bars(models, [m for m in keys if m != "time_s"] + (["time_s"] if "time_s" in keys else []), errs,
                         {**COLOR, labs[1]: "#A78BFA"})
    if fig: pchart(st, fig)
    st.info("Interpretation guide: a method that matches the reference on ASR **and** triggered agreement while keeping clean accuracy is behaving like retraining on these probes. "
            "This is an empirical check on one backdoor probe, not a proof of deletion. The reference is itself one random retrain; compare against the noise-floor row in the Results Explorer.")


def page_results():
    hero("📊 Results Explorer", "Actual experiment CSVs. One configuration and one data distribution at a time — nothing is silently averaged together.")
    mode_banner_csv = st.markdown('<span class="badge b-csv">CSV · actual experiment results</span>', unsafe_allow_html=True)
    df, name = pick_results("res")
    if df is None: return
    dists = sorted(df["dist"].unique())
    c1, c2 = st.columns([1, 3])
    dist = c1.radio("Distribution", dists, key="res_dist", format_func=lambda d: {"iid": "IID", "noniid": "Non-IID"}.get(d, d))
    sub = df[df["dist"] == dist]
    methods = R.order_methods(sub["method"].unique())
    pick = c2.multiselect("Methods", methods, default=methods, format_func=R.method_label, key="res_methods")
    avail = R.available_metrics(df)
    if not avail or not pick: st.warning("Nothing to plot."); return
    metric = st.selectbox("Metric", avail, format_func=R.metric_label, key="res_metric")
    n_seeds = sub["seed"].nunique() if "seed" in sub else "?"
    st.caption(f"**{name}** · {len(sub)} rows · {n_seeds} seeds · {len(methods)} methods · distribution: {dist}")
    t1, t2, t3, t4 = st.tabs(["Mean ± std with seeds", "Seed-level table", "Trade-offs", "Compare two runs side by side"])
    sd = sub[sub["method"].isin(pick)]
    with t1:
        pchart(t1, V.bar_with_seeds(sd, metric, pick))
        agg = R.aggregate(df, dist, [metric]); agg = agg[agg["method"].isin(pick)]
        tab = agg[["label", "n_seeds" if "n_seeds" in agg else "n_rows", f"{metric}_mean", f"{metric}_std", f"{metric}_min", f"{metric}_max"]]
        tab.columns = ["Method", "Seeds", "Mean", "Std", "Min", "Max"]
        show_df(tab.round(4), t1)
        note = R.reference_note(df, dist)
        if note and metric in ("agree_clean", "agree_trig", "js_clean", "js_trig"): t1.caption(note)
        if (tab["Std"].isna()).any(): t1.caption("Std is empty where a method has only one seed.")
        with t1.expander("All available metrics (mean ± std)"):
            allm = R.aggregate(df, dist, avail); allm = allm[allm["method"].isin(pick)]
            show_df(pd.DataFrame({"Method": allm["label"], **{R.metric_label(m): [f"{a:.3f} ± {b:.3f}" if not pd.isna(b) else f"{a:.3f}" for a, b in zip(allm[f"{m}_mean"], allm[f"{m}_std"])] for m in avail}}), t1)
    with t2:
        if "seed" in sd:
            piv = sd.pivot_table(index="seed", columns="method", values=metric, aggfunc="first")[[m for m in pick if m in sd["method"].unique()]]
            piv.columns = [R.method_label(c) for c in piv.columns]
            show_df(piv.reset_index().round(4), t2)
            t2.download_button("Download these rows (CSV)", sd.to_csv(index=False).encode(), file_name=f"{Path(name.split(' › ')[0]).stem}_{dist}.csv")
        else: t2.info("This file has no `seed` column.")
    with t3:
        a, b, c = t3.columns(3)
        x = a.selectbox("X axis", avail, index=avail.index("asr") if "asr" in avail else 0, format_func=R.metric_label, key="tx")
        y = b.selectbox("Y axis", avail, index=avail.index("test_acc") if "test_acc" in avail else 0, format_func=R.metric_label, key="ty")
        z = c.selectbox("Marker size", ["(none)"] + avail, index=(avail.index("time_s") + 1) if "time_s" in avail else 0, key="tz",
                        format_func=lambda m: m if m == "(none)" else R.metric_label(m))
        summ = R.aggregate(df, dist, list({x, y} | ({z} if z != "(none)" else set())))
        summ = summ[summ["method"].isin(pick)]
        pchart(t3, V.tradeoff(summ, x, y, None if z == "(none)" else z))
        t3.caption("Error bars show ±1 std across seeds.")
    with t4:
        t4.caption("The second file is shown separately — the two configurations are never combined.")
        df2, name2 = pick_results("res2", "Second results file")
        if df2 is not None:
            d2 = df2[df2["dist"] == dist]
            if d2.empty: t4.warning(f"The second file has no `{dist}` rows.")
            elif metric not in d2.columns: t4.warning(f"The second file has no `{metric}` column.")
            else:
                l, r = t4.columns(2)
                m1 = [m for m in pick if m in sub["method"].unique()]; m2 = [m for m in pick if m in d2["method"].unique()]
                pchart(l, V.bar_with_seeds(sub, metric, m1, f"{name}")); pchart(r, V.bar_with_seeds(d2, metric, m2, f"{name2}"))


def page_method():
    hero("ℹ️ Methodology and honesty notes", "What this frontend runs, what it only illustrates, and where the numbers come from.")
    st.markdown("""
**Federated learning.** Five simulated hospitals (A–E) each hold a private shard of the dataset. In each FedAvg round the server broadcasts the global weights,
every hospital trains locally, and the server averages the returned updates weighted by hospital size `n_i / N`.

**Withdrawal and the unlearning target.** Deleting a hospital's records does not remove what the global model learned from them. During training the code logs the global weights before each round
and each hospital's update `Δ_i,t`; Hospital A's historical contribution is `Σ_t (n_A/N)·Δ_A,t`.

**Backdoor probe.** To check forgetting without relying on a weak membership attack, a small trigger patch is planted in the probe hospital's data with a fixed target label.
Backdoor attack success rate (ASR) is the share of triggered, non-target test images classified as the target. A model that never saw that hospital should have low ASR.

**Methods exposed here** (each one is an implemented function in the research code):
| Method | What it does |
|---|---|
| Full retraining | FedAvg from scratch on the four remaining hospitals — the reference. |
| Fine-tuning | Continue FedAvg from the original global model on remaining hospitals only. |
| Gradient ascent | Bounded gradient ascent on the withdrawing hospital's own data, then recovery rounds on the rest. |
| FedEraser-style | Replay of logged updates of the remaining hospitals with calibrated directions. **Simplified; not the canonical FedEraser algorithm.** |

**Live vs CSV numbers.** Live execution calls `fedavg()` one round at a time to animate progress; each round is a real FedAvg round, but the random seed is advanced per round and
defaults (rounds, epochs) are smaller, so a live run will not reproduce a CSV row exactly. CSV results are the authoritative multi-seed numbers.

**Visual simulation.** Animation only. No model is trained, no metric is shown, and nothing from that mode is stored as a result.

**Limitations.** These are empirical checks on one backdoor probe, not formal deletion guarantees. The reference model is itself one random retrain. Membership inference was near chance in the project's experiments, so it is not used as evidence here.
""")


# ---------------------------------------------------------------- sidebar & dispatch
with st.sidebar:
    st.markdown("## 🏥 FedErase")
    st.caption("Client-level federated unlearning in healthcare networks")
    st.radio("Navigate", PAGES, key="nav")
    st.divider()
    st.radio("Execution mode", [LIVE_MODE, SIM_MODE], key="mode")
    with st.expander("Paths"):
        st.text_input("Research script (federase_v2.py)", key="research_path", placeholder=str(script or "auto-detected"))
        st.text_input("Results folder", key="results_dir", placeholder="auto: project folder, ./results")
    sb_status = st.empty()
    if st.button("Reset demo"):
        for k in ("live", "sim_trained", "sim_rounds"): ss[k] = None if k == "live" else (False if k == "sim_trained" else 0)
        reset_downstream(); ss.nav = PAGES[0]; st.rerun()

if ss.mode == LIVE_MODE and ss.nav in PAGES[1:5]:
    if script is None:
        FE_MSG = "No research script found (federase_v2.py)."
    else:
        with st.spinner("Importing PyTorch and your research code — the first load can take up to a minute…"):
            FE, FE_MSG = load_research_cached(str(script), script.stat().st_mtime)
    LIVE = FE is not None
sb_status.caption(("✅ " if FE else "ℹ️ ") + FE_MSG)

{PAGES[0]: page_overview, PAGES[1]: page_training, PAGES[2]: page_withdrawal, PAGES[3]: page_unlearning,
 PAGES[4]: page_verification, PAGES[5]: page_results, PAGES[6]: page_method}[ss.nav]()
