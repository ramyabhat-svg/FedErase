"""Bridge to the research code (federase_v2.py / federase_v3.py). The research file is imported UNMODIFIED and its own
functions (load_data, partition, add_trigger, fedavg, finetune, grad_ascent, federaser, acc, asr, ...) do the work.

What this file adds (frontend-side only):
  * round-by-round calls of fedavg(rounds=1) so progress can be shown (each round is a real FedAvg round);
  * the same data setup that run() performs inline (partition -> 80/20 train/audit split -> backdoor planted in one hospital);
  * metric helpers that apply the same formulas as the experiment script.
Live-demo numbers are NOT identical to the CSV results (different RNG stream per round, fewer rounds by default)."""
from __future__ import annotations
import importlib.util, sys, time
from dataclasses import dataclass
from pathlib import Path
import numpy as np

REQUIRED = ["load_data", "partition", "add_trigger", "CNN", "fedavg", "finetune", "grad_ascent", "federaser",
            "acc", "asr", "predict", "flat", "setflat", "TARGET", "K", "DEV"]


def torch_status():
    try:
        import torch
        return True, torch.__version__
    except Exception as e:  # noqa
        return False, f"{type(e).__name__}: {e}"


def find_script(user_path: str = "") -> Path | None:
    here = Path.cwd()
    cands = ([Path(user_path)] if user_path else []) + [here.parent / "federase_v2.py", here.parent / "federase_v3.py",
                                                         here / "federase_v2.py", here / "federase_v3.py"]
    for c in cands:
        if c.is_file(): return c.resolve()
    return None


def load_research(path: str):
    """Returns (module|None, message). Importing is safe: the research file only runs experiments under __main__."""
    ok, msg = torch_status()
    if not ok: return None, f"PyTorch is not installed ({msg}). Install requirements-live.txt for live execution."
    p = Path(path)
    if not p.is_file(): return None, "Research script not found."
    try:
        spec = importlib.util.spec_from_file_location("federase_research", str(p))
        mod = importlib.util.module_from_spec(spec); sys.modules["federase_research"] = mod
        spec.loader.exec_module(mod)
    except Exception as e:  # noqa
        return None, f"Could not import {p.name}: {type(e).__name__}: {e}"
    missing = [n for n in REQUIRED if not hasattr(mod, n)]
    if missing: return None, f"{p.name} is missing expected names: {', '.join(missing)}"
    return mod, f"Loaded {p.name} on device `{mod.DEV}`."


@dataclass
class LiveConfig:
    seed: int = 0
    rounds: int = 10
    local_ep: int = 2
    poison_frac: float = 0.5
    noniid: bool = False
    synthetic: bool = False
    probe: int = 0           # hospital that carries the backdoor probe (Hospital A in all experiments)
    cal_ep: int = 2          # defaults = run_cal2_rec2 configuration
    stride: int = 1
    rec_div: int = 2
    ga_steps: int = 1


def build_setup(fe, cfg: LiveConfig) -> dict:
    """Mirror of the setup block inside the research run(): partition -> per-hospital 80/20 split -> plant backdoor."""
    import torch
    Xtr, ytr, Xte, yte = fe.load_data(cfg.synthetic)
    rng = np.random.RandomState(cfg.seed); torch.manual_seed(cfg.seed)
    init0 = fe.CNN().to(fe.DEV)
    parts = fe.partition(ytr, rng, cfg.noniid)
    clients, audit = {}, {}
    for k, p in enumerate(parts):
        rng.shuffle(p); cut = int(0.8 * len(p))
        clients[k] = (Xtr[p[:cut]], ytr[p[:cut]]); audit[k] = (Xtr[p[cut:]], ytr[p[cut:]])
    xa, ya = clients[cfg.probe][0].copy(), clients[cfg.probe][1].copy()
    pi = rng.choice(len(xa), int(cfg.poison_frac * len(xa)), replace=False)
    xa[pi] = fe.add_trigger(xa[pi]); ya[pi] = fe.TARGET
    clients[cfg.probe] = (xa, ya)
    return dict(clients=clients, audit=audit, Xte=Xte, yte=yte, init_flat=fe.flat(init0).detach().cpu().clone(),
                sizes={k: len(v[0]) for k, v in clients.items()}, n_poisoned=len(pi), Xtrig=fe.add_trigger(Xte[yte != fe.TARGET]))


def new_model(fe, flat_cpu):
    m = fe.CNN().to(fe.DEV); fe.setflat(m, flat_cpu.to(fe.DEV)); return m


def global_round(fe, model, S, cfg, r, hist):
    """One REAL FedAvg round using the research fedavg(); appends its (global_before, updates) log entry to hist."""
    _, h = fe.fedavg(S["clients"], 1, cfg.local_ep, init=model, keep_history=True, seed=cfg.seed + r)
    hist.extend(h)
    return {c: float(u.norm()) for c, u in h[0][1].items()}


def _sm(fe, m, x):
    z = fe.predict(m, x).cpu().numpy().astype(np.float64)
    z -= z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)


def _js(p, q):
    mid = (p + q) / 2
    kl = lambda u, v: (u * np.log((u + 1e-12) / (v + 1e-12))).sum(1)
    return float((0.5 * kl(p, mid) + 0.5 * kl(q, mid)).mean())


def quick_eval(fe, model, S):
    return dict(test_acc=float(fe.acc(model, S["Xte"], S["yte"])), asr=float(fe.asr(model, S["Xte"], S["yte"])))


def ref_probs(fe, model, S):
    return dict(clean=_sm(fe, model, S["Xte"]), trig=_sm(fe, model, S["Xtrig"]))


def full_eval(fe, model, S, wid, ref=None):
    """Same metrics as the CSV columns. Agreement/JS are None when no reference is given (i.e. for the reference itself)."""
    out = quick_eval(fe, model, S)
    out["A_audit_acc"] = float(fe.acc(model, *S["audit"][wid]))
    out.update(agree_clean=None, agree_trig=None, js_clean=None, js_trig=None)
    if ref is not None:
        pc, pt = _sm(fe, model, S["Xte"]), _sm(fe, model, S["Xtrig"])
        out.update(agree_clean=float((pc.argmax(1) == ref["clean"].argmax(1)).mean()), js_clean=_js(pc, ref["clean"]),
                   agree_trig=float((pt.argmax(1) == ref["trig"].argmax(1)).mean()), js_trig=_js(pt, ref["trig"]))
    return out


def contribution_info(fe, hist, S, wid):
    N = float(sum(S["sizes"].values())); w = S["sizes"][wid] / N
    total = sum(w * ups[wid] for _, ups in hist)
    return dict(n=S["sizes"][wid], N=int(N), weight=w, rounds=len(hist), norm=float(total.norm()))


def run_method(fe, name, S, hist, g0_flat, wid, cfg, on_round=None):
    """name in retrain_ref | retrain_indep | finetune | grad_ascent | federaser. Hospital `wid` is excluded from `retained`."""
    retained = {k: v for k, v in S["clients"].items() if k != wid}
    assert wid not in retained
    fr = max(2, cfg.rounds // cfg.rec_div); tick = (lambda r, n: on_round(r, n)) if on_round else (lambda r, n: None)
    t0 = time.time()
    if name in ("retrain_ref", "retrain_indep"):
        sd = cfg.seed + (1000 if name == "retrain_ref" else 2000)
        m = new_model(fe, S["init_flat"])
        for r in range(cfg.rounds):
            fe.fedavg(retained, 1, cfg.local_ep, init=m, seed=sd + r); tick(r + 1, cfg.rounds)
    elif name == "finetune":
        m = new_model(fe, g0_flat)
        for r in range(fr):
            m = fe.finetune(m, retained, 1, cfg.local_ep, cfg.seed + 3000 + r); tick(r + 1, fr)
    elif name == "grad_ascent":
        m = fe.grad_ascent(new_model(fe, g0_flat), S["clients"][wid], retained, cfg.ga_steps, 1, cfg.local_ep, cfg.seed + 4000); tick(1, fr)
        for r in range(1, fr):
            m = fe.finetune(m, retained, 1, cfg.local_ep, cfg.seed + 4000 + r); tick(r + 1, fr)
    elif name == "federaser":
        m = fe.federaser(new_model(fe, g0_flat), hist, retained, cfg.cal_ep, cfg.stride, cfg.seed + 5000); tick(1, 1)
    else:
        raise ValueError(name)
    return m, time.time() - t0
