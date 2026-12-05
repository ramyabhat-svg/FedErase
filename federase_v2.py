"""
FedErase v2: federated unlearning on PneumoniaMNIST with a backdoor test + LiRA-style membership attack.

Setup: pip install torch medmnist scikit-learn numpy pandas
Run  : python federase_v2.py --seeds 3 --rounds 20          (real run)
       python federase_v2.py --synthetic --seeds 1 --rounds 3 (quick smoke test, no download)

What it measures (Hospital A = client 0 is the one that withdraws):
  1. Backdoor ASR      - trigger planted in A's data only. Original should be high, retrain ~0.
  2. Membership attack - offline LiRA (reference models) on A's train vs A's held-out audit set.
                         Reports AUC and TPR@1%FPR. Check original model leaks BEFORE trusting it.
  3. Utility           - global test accuracy.
  4. Cost              - wall-clock time of each method (same hardware, same data).
  5. Noise floor       - retrain-vs-retrain (different seed) parameter distance / ASR / accuracy.
Methods: original, retrain (gold), finetune (equal budget), grad_ascent, federaser (calibrated replay).
"""
import argparse, copy, time
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import roc_auc_score, roc_curve
from scipy.stats import norm

DEV = "cuda" if torch.cuda.is_available() else "cpu"
TARGET = 0          # backdoor target class
K = 5               # number of hospitals; client 0 = Hospital A


# ---------------------------------------------------------------- data
def load_data(synthetic=False):
    if synthetic:
        rng = np.random.RandomState(0)
        def mk(n):
            y = rng.randint(0, 2, n)
            x = rng.rand(n, 1, 28, 28).astype("float32") * 0.5 + y[:, None, None, None] * 0.2
            return x, y
        return (*mk(1500), *mk(400))
    import medmnist
    from medmnist import INFO
    cls = getattr(medmnist, INFO["pneumoniamnist"]["python_class"])
    tr, te = cls(split="train", download=True), cls(split="test", download=True)
    f = lambda d: (d.imgs.astype("float32")[:, None] / 255.0, d.labels.ravel().astype("int64"))
    return (*f(tr), *f(te))


def partition(y, rng, noniid):
    """Return list of K index arrays. Non-IID = Dirichlet label skew."""
    idx = np.arange(len(y))
    if not noniid:
        rng.shuffle(idx)
        return np.array_split(idx, K)
    parts = [[] for _ in range(K)]
    for c in np.unique(y):
        ci = idx[y == c]; rng.shuffle(ci)
        p = rng.dirichlet([0.5] * K)
        cuts = (np.cumsum(p) * len(ci)).astype(int)[:-1]
        for k, s in enumerate(np.split(ci, cuts)):
            parts[k] += s.tolist()
    return [np.array(p) for p in parts]


def add_trigger(x):
    x = x.copy(); x[:, :, -4:-1, -4:-1] = 1.0   # 3x3 white patch, bottom-right
    return x


# ---------------------------------------------------------------- model / training
class CNN(nn.Module):
    def __init__(s):
        super().__init__()
        s.c1, s.c2 = nn.Conv2d(1, 16, 3, padding=1), nn.Conv2d(16, 32, 3, padding=1)
        s.f1, s.f2 = nn.Linear(32 * 7 * 7, 64), nn.Linear(64, 2)
    def forward(s, x):
        x = F.max_pool2d(F.relu(s.c1(x)), 2); x = F.max_pool2d(F.relu(s.c2(x)), 2)
        return s.f2(F.relu(s.f1(x.flatten(1))))


def T(a, dt=torch.float32): return torch.as_tensor(a, dtype=dt, device=DEV)
def flat(m): return torch.cat([p.data.flatten() for p in m.parameters()])
def setflat(m, v):
    i = 0
    for p in m.parameters():
        n = p.numel(); p.data.copy_(v[i:i + n].view_as(p)); i += n


def local_train(model, x, y, epochs, lr=0.01, bs=64, ascent=False):
    m = copy.deepcopy(model).to(DEV); opt = torch.optim.SGD(m.parameters(), lr=lr, momentum=0.9)
    x, y = T(x), T(y, torch.long); n = len(x)
    for _ in range(epochs):
        perm = torch.randperm(n, device=DEV)
        for i in range(0, n, bs):
            b = perm[i:i + bs]; loss = F.cross_entropy(m(x[b]), y[b])
            opt.zero_grad(); (-loss if ascent else loss).backward()
            if ascent: nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
    return m


def fedavg(clients, rounds, local_ep, init=None, keep_history=False, seed=0):
    """clients: dict id -> (x, y). Returns global model (+ history of (global_before, {cid: update}))."""
    torch.manual_seed(seed)
    g = init if init is not None else CNN().to(DEV)
    hist = []
    for _ in range(rounds):
        gv = flat(g); ups = {}
        for cid, (x, y) in clients.items():
            ups[cid] = flat(local_train(g, x, y, local_ep)) - gv
        w = np.array([len(clients[c][0]) for c in clients], float); w /= w.sum()
        avg = sum(wi * ups[c] for wi, c in zip(w, clients))
        if keep_history: hist.append((gv.clone(), {c: u.clone() for c, u in ups.items()}))
        setflat(g, gv + avg)
    return (g, hist) if keep_history else g


# ---------------------------------------------------------------- unlearning methods
def finetune(g, retained, rounds, local_ep, seed):
    return fedavg(retained, rounds, local_ep, init=copy.deepcopy(g), seed=seed)


def grad_ascent(g, A, retained, ga_steps, rounds, local_ep, seed):
    """Hospital A runs bounded gradient ascent on its own data, then a few recovery rounds on retained clients."""
    m = local_train(g, *A, epochs=ga_steps, lr=0.002, ascent=True)
    return fedavg(retained, rounds, local_ep, init=m, seed=seed)


def federaser(g_orig, hist, retained, cal_ep, stride, seed):
    """Simplified FedEraser: replay stored retained-client updates (every `stride` rounds), with each
    stored update's *norm* kept but its *direction* recalibrated by a short retraining from the new model."""
    torch.manual_seed(seed)
    new = CNN().to(DEV); setflat(new, hist[0][0])            # same init as original run
    for t in range(0, len(hist), stride):
        gv_old, ups = hist[t]
        old_ids = [c for c in ups if c in retained]
        w = np.array([len(retained[c][0]) for c in old_ids], float); w /= w.sum()
        old_avg = sum(wi * ups[c] for wi, c in zip(w, old_ids))
        gv = flat(new)
        cal = sum(wi * (flat(local_train(new, *retained[c], cal_ep)) - gv) for wi, c in zip(w, old_ids))
        upd = old_avg.norm() * cal / (cal.norm() + 1e-12)
        setflat(new, gv + upd * stride)                       # stride compensates skipped rounds
    return new


# ---------------------------------------------------------------- evaluation
@torch.no_grad()
def predict(m, x):
    m.eval(); return torch.cat([m(T(x[i:i + 512])) for i in range(0, len(x), 512)])


def acc(m, x, y): return (predict(m, x).argmax(1).cpu().numpy() == y).mean()


def asr(m, xt, yt):
    mask = yt != TARGET
    return (predict(m, add_trigger(xt[mask])).argmax(1).cpu().numpy() == TARGET).mean()


def logit_conf(m, x, y):
    """LiRA statistic: log(p/(1-p)) of the true class, computed stably."""
    lg = predict(m, x); lp = F.log_softmax(lg, 1)
    t = lp.gather(1, T(y, torch.long)[:, None]).squeeze(1)
    other = torch.logsumexp(lp.masked_fill(F.one_hot(T(y, torch.long), 2).bool(), -1e9), 1)
    return (t - other).cpu().numpy()


def build_refs(pool_x, pool_y, n_refs, rounds_epochs, seed):
    """Reference models trained centrally on random halves of RETAINED data only.
    Hospital A's records are never in these, so they are always 'OUT' for refs (offline LiRA)."""
    rng = np.random.RandomState(seed); refs = []
    for _ in range(n_refs):
        s = rng.choice(len(pool_x), len(pool_x) // 2, replace=False)
        torch.manual_seed(int(rng.randint(1e9)))
        refs.append(local_train(CNN().to(DEV), pool_x[s], pool_y[s], rounds_epochs))
    return refs


def lira(model, refs, xm, ym, xn, yn):
    """Score = how much higher the target's confidence is than the OUT distribution of refs (z-score)."""
    def score(x, y):
        out = np.stack([logit_conf(r, x, y) for r in refs])      # (R, n)
        mu, sd = out.mean(0), out.std(0) + 1e-6
        return (logit_conf(model, x, y) - mu) / sd
    sm, sn = score(xm, ym), score(xn, yn)
    lab = np.r_[np.ones(len(sm)), np.zeros(len(sn))]; sc = np.r_[sm, sn]
    fpr, tpr, _ = roc_curve(lab, sc)
    return roc_auc_score(lab, sc), float(np.interp(0.01, fpr, tpr))


# ---------------------------------------------------------------- one experiment
def run(seed, noniid, a, Xtr, ytr, Xte, yte):
    rng = np.random.RandomState(seed); torch.manual_seed(seed)
    parts = partition(ytr, rng, noniid)
    clients, audit = {}, {}
    for k, p in enumerate(parts):
        rng.shuffle(p); cut = int(0.8 * len(p))
        clients[k] = (Xtr[p[:cut]], ytr[p[:cut]]); audit[k] = (Xtr[p[cut:]], ytr[p[cut:]])
    # plant backdoor in Hospital A only
    xa, ya = clients[0][0].copy(), clients[0][1].copy()
    pi = rng.choice(len(xa), int(a.poison_frac * len(xa)), replace=False)
    xa[pi] = add_trigger(xa[pi]); ya[pi] = TARGET
    clients[0] = (xa, ya)
    retained = {k: v for k, v in clients.items() if k != 0}

    # membership sets: A's (clean) training records vs A's held-out audit records
    clean = np.setdiff1d(np.arange(len(xa)), pi)
    xm, ym, (xn, yn) = xa[clean], ya[clean], audit[0]
    pool_x = np.concatenate([v[0] for v in retained.values()]); pool_y = np.concatenate([v[1] for v in retained.values()])
    refs = build_refs(pool_x, pool_y, a.n_refs, a.local_ep * a.rounds // 2, seed)

    rows, models, timing = [], {}, {}
    t = time.time(); g0, hist = fedavg(clients, a.rounds, a.local_ep, keep_history=True, seed=seed)
    timing["original"] = time.time() - t; models["original"] = g0

    t = time.time(); models["retrain"] = fedavg(retained, a.rounds, a.local_ep, seed=seed + 1000)
    timing["retrain"] = time.time() - t
    t = time.time(); models["retrain_seed2"] = fedavg(retained, a.rounds, a.local_ep, seed=seed + 2000)
    timing["retrain_seed2"] = time.time() - t     # noise-floor reference

    fr = max(2, a.rounds // 4)   # equal recovery budget for finetune / grad_ascent / (federaser uses ~rounds/stride calibrations)
    t = time.time(); models["finetune"] = finetune(g0, retained, fr, a.local_ep, seed + 3000); timing["finetune"] = time.time() - t
    t = time.time(); models["grad_ascent"] = grad_ascent(g0, clients[0], retained, a.ga_steps, fr, a.local_ep, seed + 4000)
    timing["grad_ascent"] = time.time() - t
    t = time.time(); models["federaser"] = federaser(g0, hist, retained, 1, a.stride, seed + 5000); timing["federaser"] = time.time() - t

    r2 = flat(models["retrain"])
    floor = (r2 - flat(models["retrain_seed2"])).norm().item()
    for name, m in models.items():
        auc, tpr = lira(m, refs, xm, ym, xn, yn)
        rows.append(dict(seed=seed, dist="noniid" if noniid else "iid", method=name,
                         test_acc=acc(m, Xte, yte), asr=asr(m, Xte, yte),
                         A_train_acc=acc(m, xm, ym), A_audit_acc=acc(m, xn, yn),
                         mia_auc=auc, tpr_at_1fpr=tpr,
                         dist_to_retrain=(flat(m) - r2).norm().item(), noise_floor=floor,
                         time_s=timing[name]))
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5); ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--local_ep", type=int, default=2); ap.add_argument("--poison_frac", type=float, default=0.1)
    ap.add_argument("--n_refs", type=int, default=8); ap.add_argument("--ga_steps", type=int, default=1)
    ap.add_argument("--stride", type=int, default=2); ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--out", default="federase_v2_results.csv")
    a = ap.parse_args()
    Xtr, ytr, Xte, yte = load_data(a.synthetic)
    rows = []
    for noniid in (False, True):
        for s in range(a.seeds):
            print(f"seed {s} noniid={noniid}", flush=True); rows += run(s, noniid, a, Xtr, ytr, Xte, yte)
            pd.DataFrame(rows).to_csv(a.out, index=False)
    df = pd.DataFrame(rows)
    cols = ["test_acc", "asr", "A_audit_acc", "mia_auc", "tpr_at_1fpr", "dist_to_retrain", "time_s"]
    print(df.groupby(["dist", "method"])[cols].agg(["mean", "std"]).round(3).to_string())
    print("\nNoise floor (retrain vs retrain-seed2 param distance):", df.groupby("dist").noise_floor.mean().round(3).to_dict())
    print("\nSanity: original model must show asr >> retrain and mia_auc clearly > 0.5, otherwise forgetting is untestable.")
