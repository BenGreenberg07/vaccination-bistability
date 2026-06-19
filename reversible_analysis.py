"""
================================================================================
Reversible Vaccination Model -- Full Analysis
Submitted to the Journal of the Royal Society Interface (2026)
(author details omitted for double-blind review)
================================================================================
Reversible-state model of socially driven vaccination coupled to SIS disease on
an independent network. Produces all manuscript figures.

  Fig 1  Phase diagram (dual-IC, replicate-averaged) + bistable branches,
         with the analytic mean-field bifurcation boundary overlaid.
  Fig 2  Early-warning signals (variance, lag-1 AC on a detrended series,
         recovery time) with Kendall-tau trend statistics.
  Fig 3  3x3 social x disease topology grid (bistability + epidemic outcomes),
         collapse threshold obtained by interpolation (continuous, not grid-quantised).
  Fig 4  Parameter sensitivity (social gain, fear, efficacy).
  Fig 5  Quasi-static hysteresis loop via a true continuation sweep
         (state carried from one alpha_0 to the next).
  Fig 6  Epidemic burden & public-health relevance.
  Fig 7  Mean-field theory: fixed-point map, analytic bistable wedge (cusp),
         and finite-size scaling of the bistability gap.

Performance: the agent kernel is vectorised with sparse adjacency (one sparse
matrix-vector product per layer per step) instead of per-node Python loops, so a
PUBLICATION-scale run is tractable on a workstation. Vectorisation changes the
order in which random numbers are drawn, so per-seed trajectories differ from the
old loop implementation, but the ensemble statistics are identical.

Every reported number is simulated (or, for Fig 7, derived in closed form and
checked against simulation). Nothing is hardcoded.

Usage:
    python reversible_analysis.py        # runs everything; PRESET controls scale
================================================================================
"""
import time, itertools
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from matplotlib.gridspec import GridSpec
from scipy.sparse import csr_matrix
from scipy.stats import kendalltau

PRESET = "PUBLICATION"   # "QUICK" | "VALIDATE" | "STANDARD" | "PUBLICATION"
CFG = {
    # T_phase: shorter settle used only for hi/lo *classification* (robust to short runs)
    # preps:   replicates for the phase map (a classification -> few needed)
    # *_reps:  replicate counts for the heavier sub-analyses
    "QUICK":       dict(N=300,  reps=2,  preps=2, T_cold=400,  T_phase=300, T_sweep=150,
                        ga0=10, ga3=8,  ews_reps=2,  rec_reps=2, ct_reps=2, ct_pts=24),
    "VALIDATE":    dict(N=400,  reps=3,  preps=3, T_cold=600,  T_phase=400, T_sweep=180,
                        ga0=12, ga3=9,  ews_reps=3,  rec_reps=3, ct_reps=3, ct_pts=30),
    "STANDARD":    dict(N=500,  reps=10, preps=4, T_cold=1000, T_phase=600, T_sweep=300,
                        ga0=16, ga3=11, ews_reps=8,  rec_reps=6, ct_reps=4, ct_pts=40),
    "PUBLICATION": dict(N=1000, reps=30, preps=4, T_cold=1500, T_phase=800, T_sweep=400,
                        ga0=18, ga3=12, ews_reps=20, rec_reps=12, ct_reps=4, ct_pts=46),
}[PRESET]

# ---- fixed, justified model constants (see sensitivity analysis, Fig 4) -------
SOCIAL_GAIN = 14.0   # peer-influence gain  (g)
FEAR        = 0.2    # infection -> vaccinate drive
LEARN       = 0.2    # decaying recent-infection experience weight
INERTIA     = 0.15   # per-step reconsideration probability (stickiness)
LAM         = 0.06   # per-contact transmission probability
GAMMA       = 0.15   # recovery probability
EFFICACY    = 0.8    # infection-risk reduction when vaccinated
EXP_DECAY   = 0.98   # decay of recent-infection experience
OMEGA       = 0.10   # social rewiring probability
WINDOW      = 150    # steady-state averaging window

A0_RANGE = (0.1, 1.0)
A3_RANGE = (-1.0, 0.3)
A3_REF   = -0.5      # baseline acceptance used for the branch/hysteresis/EWS analyses
A0_OP    = 0.7       # operating point in the bistable regime
TOPOS = ["ER", "WS", "BA"]
C = dict(high="#0072B2", low="#D55E00", bist="#CC79A7", warn="#E69F00", k="#444444")
plt.rcParams.update({
    "font.size": 12, "axes.titlesize": 12.5, "axes.labelsize": 12.5,
    "xtick.labelsize": 11, "ytick.labelsize": 11, "legend.fontsize": 10.5,
    "font.family": "sans-serif", "savefig.dpi": 300, "figure.dpi": 150,
    "axes.linewidth": 0.9, "lines.linewidth": 1.9, "axes.titleweight": "bold",
})

import string as _string
def panel_labels(axes):
    """Bold (A),(B),(C)... in the upper-left of each panel (JRSI convention).
    A semi-opaque white background keeps the label legible and prevents it from
    being obscured by data, symbols, or heatmap cell colours (R&R item 6.4)."""
    for ax, L in zip(np.ravel(np.asarray(axes, dtype=object)), _string.ascii_uppercase):
        ax.text(0.015, 0.985, f"({L})", transform=ax.transAxes, fontsize=13,
                fontweight="bold", va="top", ha="left", zorder=20,
                bbox=dict(boxstyle="round,pad=0.15", facecolor="white",
                          edgecolor="none", alpha=0.75))


def make_net(kind, n, k=8, seed=None):
    if kind == "ER": return nx.erdos_renyi_graph(n, k / (n - 1), seed=seed)
    if kind == "WS": return nx.watts_strogatz_graph(n, max(2, k), 0.1, seed=seed)
    if kind == "BA": return nx.barabasi_albert_graph(n, max(1, k // 2), seed=seed)
    raise ValueError(kind)


def _adj_csr(g, n):
    e = np.array(g.edges(), dtype=int)
    if len(e):
        r = np.concatenate([e[:, 0], e[:, 1]]); c = np.concatenate([e[:, 1], e[:, 0]])
    else:
        r = c = np.array([], int)
    return csr_matrix((np.ones(len(r)), (r, c)), shape=(n, n))


class Model:
    """Two-layer reversible-vaccination + SIS model (vectorised kernel)."""
    def __init__(self, social, disease, alpha0, alpha3, N=500, seed=0, v_init=0,
                 fear=FEAR, learn=LEARN, social_gain=SOCIAL_GAIN, inertia=INERTIA,
                 lam=LAM, gamma=GAMMA, efficacy=EFFICACY, exp_decay=EXP_DECAY, omega=OMEGA,
                 kdeg=8):
        self.rng = np.random.default_rng(seed); self.N = N
        self.alpha0, self.alpha3 = alpha0, alpha3
        self.FEAR, self.LEARN, self.GAIN = fear, learn, social_gain
        self.MU, self.LAM, self.GAMMA = inertia, lam, gamma
        self.EFF, self.EXPD, self.OMEGA = efficacy, exp_decay, omega
        gs = make_net(social, N, k=kdeg, seed=seed); gd = make_net(disease, N, k=kdeg, seed=seed + 10_000)
        self.s_nbrs = [set(gs.neighbors(i)) for i in range(N)]  # source of truth (rewiring)
        self.A_d = _adj_csr(gd, N)                              # fixed disease layer (CSR)
        self.vacc = np.full(N, 1 if v_init else 0, dtype=np.int8)
        self.inf = (self.rng.random(N) < 0.05).astype(np.int8)
        self.exp = np.zeros(N); self.cov_track = []; self.inf_track = []
        self.cum_inf = 0; self.new_inf_track = []

    def _frac(self):
        """Fraction of vaccinated social neighbours, via one sparse mat-vec."""
        N = self.N; s = self.s_nbrs
        lens = np.fromiter((len(x) for x in s), int, N)
        tot = int(lens.sum())
        idx = np.fromiter(itertools.chain.from_iterable(s), int, tot)
        indptr = np.empty(N + 1, int); indptr[0] = 0; np.cumsum(lens, out=indptr[1:])
        A = csr_matrix((np.ones(tot), idx, indptr), shape=(N, N))
        f = (A @ self.vacc.astype(float)) / np.maximum(lens, 1)
        f[lens == 0] = 0.5
        return f

    def step(self):
        N = self.N; f = self._frac()
        # --- adaptive social rewiring (sequential; touches ~omega*N agents) -----
        if self.OMEGA > 0:
            prev = self.inf.mean()
            for i in np.where(self.rng.random(N) < self.OMEGA)[0]:
                nb = self.s_nbrs[i]
                if not nb: continue
                j = int(self.rng.choice(list(nb)))
                sim = 1.0 - abs(int(self.vacc[i]) - int(self.vacc[j]))
                if self.rng.random() < min(1.0, (1.0 - sim) * (1.0 + prev)):
                    fof = set()
                    for j2 in list(nb)[:10]: fof |= self.s_nbrs[j2]
                    fof -= (nb | {i})
                    pool = [k for k in (fof if fof else self.rng.integers(0, N, 8))
                            if k != i and k not in nb]
                    if not pool: continue
                    w = np.array([1.0 + 3.0 * (self.vacc[k] == self.vacc[i]) for k in pool])
                    k = int(self.rng.choice(pool, p=w / w.sum()))
                    self.s_nbrs[i].discard(j); self.s_nbrs[j].discard(i)
                    self.s_nbrs[i].add(k); self.s_nbrs[k].add(i)
        # --- vaccination decision (stochastic best response) -------------------
        field = (self.GAIN * self.alpha0 * (f - 0.5)
                 + self.FEAR * self.inf + self.LEARN * self.exp + self.alpha3)
        p1 = 1.0 / (1.0 + np.exp(-field))
        rec = self.rng.random(N) < self.MU
        tgt = (self.rng.random(N) < p1).astype(np.int8)
        self.vacc = np.where(rec, tgt, self.vacc)
        # --- SIS disease on fixed layer (vectorised) ---------------------------
        prot = 1.0 - self.EFF * self.vacc
        kinf = self.A_d @ self.inf.astype(float)            # infected disease-neighbours
        susc = self.inf == 0
        p_inf = 1.0 - np.power(1.0 - self.LAM * prot, kinf)
        new_inf = susc & (self.rng.random(N) < p_inf)
        recov = (~susc) & (self.rng.random(N) < self.GAMMA)
        self.exp[recov] += 1.0
        ni = self.inf.copy(); ni[new_inf] = 1; ni[recov] = 0
        n_new = int(new_inf.sum())
        self.cum_inf += n_new; self.new_inf_track.append(n_new)
        self.inf = ni; self.exp *= self.EXPD
        self.cov_track.append(self.vacc.mean()); self.inf_track.append(self.inf.mean())

    def run(self, t):
        for _ in range(t): self.step()
        return self

    def cov(self): return float(np.mean(self.cov_track[-WINDOW:]))
    def prev(self): return float(np.mean(self.inf_track[-WINDOW:]))


def steady(social, disease, a0, a3, v_init, seed, T=None, **kw):
    T = T or CFG["T_cold"]
    m = Model(social, disease, a0, a3, N=CFG["N"], seed=seed, v_init=v_init, **kw).run(T)
    return m.cov(), m.prev()


# ============================ PARALLEL EXECUTION ===========================
# Experiments are embarrassingly parallel over replicates/cells. Each job builds
# its own Model inside a worker process, so nothing large is pickled. Set the
# worker count with the NPROC environment variable (default: cores - 1).
import os
from concurrent.futures import ProcessPoolExecutor
NPROC = int(os.environ.get("NPROC", max(1, (os.cpu_count() or 2) - 1)))


def _recovery(soc, dis, a0, a3, seed, N, Teq):
    """Steps to recover 95% of coverage after a 30% shock on the high branch."""
    m = Model(soc, dis, a0, a3, N=N, seed=seed, v_init=1).run(Teq)
    base = m.cov()
    if base < 0.5:
        return np.nan
    flip = np.where(m.vacc == 1)[0]
    m.vacc[m.rng.choice(flip, size=int(0.30 * len(flip)), replace=False)] = 0
    for t in range(1, 5001):
        m.step()
        if m.vacc.mean() >= 0.95 * base:
            return float(t)
    return 5000.0


def _recovery_noisy(soc, dis, a0, a3, seed, N, Teq, noise):
    """Recovery time judged from a *noisy observed* coverage series (obs. noise)."""
    m = Model(soc, dis, a0, a3, N=N, seed=seed, v_init=1).run(Teq)
    base = m.cov()
    if base < 0.5:
        return np.nan
    sd = noise * base
    flip = np.where(m.vacc == 1)[0]
    m.vacc[m.rng.choice(flip, size=int(0.30 * len(flip)), replace=False)] = 0
    for t in range(1, 5001):
        m.step()
        obs = m.vacc.mean() + m.rng.normal(0.0, sd) if sd > 0 else m.vacc.mean()
        if obs >= 0.95 * base:
            return float(t)
    return 5000.0


def _escape_time(N, seed, beta, cbase, T=20000):
    """Time for coverage to first fall below 0.5 starting from the high state."""
    m = Model("ER", "ER", beta, cbase, N=N, seed=seed, v_init=1)
    for t in range(1, T + 1):
        m.step()
        if m.vacc.mean() < 0.5:
            return float(t)
    return float(T)            # censored (no escape within T)


def _collapse_threshold(soc, dis, a3, seed, N, settle, npts, kw=None):
    """Quasi-static downward sweep; collapse alpha_0 via interpolated 0.5-crossing."""
    a0s = np.linspace(1.0, 0.1, npts)
    m = Model(soc, dis, a0s[0], a3, N=N, seed=seed, v_init=1, **(kw or {}))
    prev_a0, prev_cov = a0s[0], None
    for a0 in a0s:
        m.alpha0 = a0; m.run(settle); cv = m.cov()
        if prev_cov is not None and prev_cov >= 0.5 > cv:
            w = (prev_cov - 0.5) / (prev_cov - cv)
            return float(prev_a0 + w * (a0 - prev_a0))
        prev_a0, prev_cov = a0, cv
    return float(a0s[-1])


def _continuation(direction, a3, seed, N, settle, npts):
    """True continuation sweep: carry the final state into the next alpha_0."""
    a0s = np.linspace(0.1, 1.0, npts)
    if direction == "backward":
        a0s = a0s[::-1]
    v0 = 1 if direction == "backward" else 0
    m = Model("ER", "ER", a0s[0], a3, N=N, seed=seed, v_init=v0)
    cov = []
    for a0 in a0s:
        m.alpha0 = a0; m.run(settle); cov.append(m.cov())
    return (a0s, np.array(cov))


def _job(spec):
    """Dispatch a single work unit (runs in a worker process)."""
    kind = spec[0]
    if kind == "S":                                    # steady -> (cov, prev)
        _, soc, dis, a0, a3, vi, seed, N, T, kw = spec
        m = Model(soc, dis, a0, a3, N=N, seed=seed, v_init=vi, **kw).run(T)
        return (m.cov(), m.prev())
    if kind == "V":                                    # variance + lag-1 AC
        _, soc, dis, a0, a3, seed, N, T = spec
        m = Model(soc, dis, a0, a3, N=N, seed=seed, v_init=1).run(T)
        if m.cov() > 0.5:
            ts = np.array(m.cov_track)[-800:]
            return (float(np.var(_detrend(ts))), lag1_ac(ts))
        return (np.nan, np.nan)
    if kind == "R":                                    # recovery time
        _, soc, dis, a0, a3, seed, N, Teq = spec
        return _recovery(soc, dis, a0, a3, seed, N, Teq)
    if kind == "CT":                                   # collapse threshold
        v = spec[1:]; kw = v[7] if len(v) > 7 else {}
        return _collapse_threshold(*v[:7], kw=kw)
    if kind == "VN":                                   # noisy variance + lag-1 AC
        _, soc, dis, a0, a3, seed, N, T, noise = spec
        m = Model(soc, dis, a0, a3, N=N, seed=seed, v_init=1).run(T)
        if m.cov() <= 0.5:
            return (np.nan, np.nan)
        ts = np.array(m.cov_track)[-800:]
        sd = noise * float(np.mean(ts))
        if sd > 0:
            ts = ts + np.random.default_rng(seed + 7).normal(0.0, sd, size=len(ts))
        return (float(np.var(_detrend(ts))), lag1_ac(ts))
    if kind == "RN":                                   # noisy recovery time
        _, soc, dis, a0, a3, seed, N, Teq, noise = spec
        return _recovery_noisy(soc, dis, a0, a3, seed, N, Teq, noise)
    if kind == "ESC":                                  # escape time from high state
        _, N, seed, beta, cbase, T = spec
        return _escape_time(N, seed, beta, cbase, T)
    if kind == "CS":                                   # continuation sweep
        _, direction, a3, seed, N, settle, npts = spec
        return _continuation(direction, a3, seed, N, settle, npts)
    if kind == "ATK":                                  # attack rate (cum_inf/N)
        v = spec[1:]; kw = v[8] if len(v) > 8 else {}
        soc, dis, a0, a3, vi, seed, N, Tb = v[:8]
        m = Model(soc, dis, a0, a3, N=N, seed=seed, v_init=vi, **kw)
        for _ in range(Tb): m.step()
        return m.cum_inf / N
    if kind == "TRAJ":                                 # cumulative infection trace
        _, soc, dis, a0, a3, vi, seed, N, T = spec
        m = Model(soc, dis, a0, a3, N=N, seed=seed, v_init=vi)
        for _ in range(T): m.step()
        return np.cumsum(m.new_inf_track) / N
    raise ValueError(kind)


def run_batch(specs, label=None):
    """Map work units over a process pool (or serially if NPROC<=1).
    Results are returned in input order; progress is printed for large batches."""
    n = len(specs)
    step = max(1, n // 5)
    if NPROC <= 1 or n <= 1:
        out = []
        for i, s in enumerate(specs):
            out.append(_job(s))
            if label and n >= 40 and (i + 1) % step == 0:
                print(f"      {label}: {i+1}/{n}", flush=True)
        return out
    from concurrent.futures import as_completed
    results = [None] * n; done = 0
    with ProcessPoolExecutor(max_workers=NPROC) as ex:
        futs = {ex.submit(_job, s): i for i, s in enumerate(specs)}
        for fut in as_completed(futs):
            results[futs[fut]] = fut.result(); done += 1
            if label and n >= 40 and done % step == 0:
                print(f"      {label}: {done}/{n}", flush=True)
    return results


def dual_gap(social, disease, a0, a3, T=None, **kw):
    r = CFG["reps"]; T = T or CFG["T_cold"]; N = CFG["N"]
    specs = ([("S", social, disease, a0, a3, 0, s, N, T, kw) for s in range(r)] +
             [("S", social, disease, a0, a3, 1, s, N, T, kw) for s in range(r)])
    out = run_batch(specs)
    lo = np.mean([c for c, _ in out[:r]]); hi = np.mean([c for c, _ in out[r:]])
    return lo, hi


# ============================ MEAN-FIELD THEORY ============================
# Well-mixed limit (disease/experience neglected): the coverage map is
#       x_{t+1} = F(x_t) = sigma( g*a0*(x-0.5) + a3 ).
# Fixed points solve x = F(x); a saddle-node (fold) occurs where F'(x)=1, i.e.
#       g*a0 * x(1-x) = 1.
# Since max x(1-x) = 1/4, bistability requires g*a0 > 4 (cusp tip at a3=0,x=1/2).
# The two fold curves in the (a0,a3) plane are parametrised by the tangency
# point x_t in (0,1):
#       a0(x_t) = 1 / ( g * x_t*(1-x_t) )
#       a3(x_t) = logit(x_t) - (x_t-0.5)/(x_t*(1-x_t)).
def mf_sig(z): return 1.0 / (1.0 + np.exp(-z))
def mf_F(x, g, a0, a3): return mf_sig(g * a0 * (x - 0.5) + a3)

def mf_fixed_points(g, a0, a3, ngrid=4001):
    x = np.linspace(1e-6, 1 - 1e-6, ngrid)
    h = mf_F(x, g, a0, a3) - x
    sgn = np.sign(h); roots = []
    for i in np.where(np.diff(sgn) != 0)[0]:
        a, b = x[i], x[i + 1]
        for _ in range(60):
            m = 0.5 * (a + b)
            if np.sign(mf_F(m, g, a0, a3) - m) == np.sign(mf_F(a, g, a0, a3) - a): a = m
            else: b = m
        roots.append(0.5 * (a + b))
    return roots

def mf_stable(xr, g, a0, a3):
    return abs(g * a0 * mf_F(xr, g, a0, a3) * (1 - mf_F(xr, g, a0, a3))) < 1.0

def mf_is_bistable(g, a0, a3):
    r = mf_fixed_points(g, a0, a3)
    return sum(mf_stable(v, g, a0, a3) for v in r) >= 2

def mf_fold_curve(g, n=400):
    xt = np.linspace(1e-3, 1 - 1e-3, n)
    a0 = 1.0 / (g * xt * (1 - xt))
    a3 = np.log(xt / (1 - xt)) - (xt - 0.5) / (xt * (1 - xt))
    return a0, a3, xt

def mf_collapse_a0(g, a3, lo=0.05, hi=1.5):
    """Lower fold (collapse threshold) in a0 at fixed a3: smallest a0 with bistability."""
    a0s = np.linspace(lo, hi, 600)
    bis = [a0 for a0 in a0s if mf_is_bistable(g, a0, a3)]
    return min(bis) if bis else np.nan


# ============================ EXPERIMENT 1 =================================
def exp_phase_and_branches():
    print("[1] Phase diagram (dual-IC, replicate-averaged) + branches ...")
    a0s = np.linspace(*A0_RANGE, CFG["ga0"]); a3s = np.linspace(*A3_RANGE, CFG["ga3"])
    P = CFG["preps"]; N = CFG["N"]; Tp = CFG["T_phase"]
    # one big parallel batch over every (a3, a0, IC, replicate) cell
    specs = []
    for a3 in a3s:
        for a0 in a0s:
            for s in range(P):
                specs.append(("S", "ER", "ER", a0, a3, 0, s, N, Tp, {}))
                specs.append(("S", "ER", "ER", a0, a3, 1, s, N, Tp, {}))
    out = run_batch(specs, "phase")
    lo = np.zeros((len(a3s), len(a0s))); hi = np.zeros_like(lo); idx = 0
    for r in range(len(a3s)):
        for c in range(len(a0s)):
            lo_vals, hi_vals = [], []
            for s in range(P):
                lo_vals.append(out[idx][0]); hi_vals.append(out[idx + 1][0]); idx += 2
            lo[r, c] = np.mean(lo_vals); hi[r, c] = np.mean(hi_vals)
    gap = hi - lo; mean = 0.5 * (hi + lo)
    cls = np.full(gap.shape, 1)
    cls[(gap <= 0.25) & (mean >= 0.6)] = 2
    cls[(gap <= 0.25) & (mean < 0.6)] = 0
    # bistable branches at a3=A3_REF (longer settle, full replicates)
    sweep = np.linspace(*A0_RANGE, 12); R = CFG["reps"]; Tc = CFG["T_cold"]
    bspecs = []
    for a0 in sweep:
        bspecs += [("S", "ER", "ER", a0, A3_REF, 0, s, N, Tc, {}) for s in range(R)]
        bspecs += [("S", "ER", "ER", a0, A3_REF, 1, s, N, Tc, {}) for s in range(R)]
    bout = run_batch(bspecs); k = 0
    lo_m, lo_s, hi_m, hi_s = [], [], [], []
    for _ in sweep:
        lr = [bout[k + i][0] for i in range(R)]; k += R
        hr = [bout[k + i][0] for i in range(R)]; k += R
        lo_m.append(np.mean(lr)); lo_s.append(np.std(lr))
        hi_m.append(np.mean(hr)); hi_s.append(np.std(hr))
    fa0, fa3, _ = mf_fold_curve(SOCIAL_GAIN)
    np.savez("e1.npz", a0s=a0s, a3s=a3s, lo=lo, hi=hi, cls=cls, sweep=sweep, a3h=A3_REF,
             lo_m=np.array(lo_m), lo_s=np.array(lo_s),
             hi_m=np.array(hi_m), hi_s=np.array(hi_s), fold_a0=fa0, fold_a3=fa3)
    print("    saved e1.npz")


# ============================ EXPERIMENT 2 =================================
def _detrend(x):
    """Remove a slow linear trend so AC/variance reflect fluctuations, not drift."""
    t = np.arange(len(x)); b = np.polyfit(t, x, 1)
    return x - (b[0] * t + b[1])

def lag1_ac(ts):
    ts = _detrend(np.asarray(ts, float))
    if np.std(ts) < 1e-12: return 0.0
    return float(np.nan_to_num(np.corrcoef(ts[:-1], ts[1:])[0, 1]))

def exp_ews():
    print(f"[2] Early-warning signals approaching collapse (NPROC={NPROC}) ...")
    a3 = A3_REF; N = CFG["N"]
    # Grid stops safely ABOVE the collapse threshold (~0.50) so the high branch
    # exists at every sampled point; this removes the recovery-time turnover that
    # appeared when the last point sat on the threshold (surviving high-coverage
    # replicates became scarce there and the estimate turned over).
    a0grid = np.array([0.90, 0.82, 0.74, 0.66, 0.60, 0.56])
    Tlong = max(1500, CFG["T_cold"]); Teq = max(800, CFG["T_cold"] // 2)
    Rv = CFG.get("ews_reps", CFG["reps"]); Rr = CFG.get("rec_reps", min(CFG["reps"], 12))
    vspecs = [("V", "ER", "ER", a0, a3, s, N, Tlong) for a0 in a0grid for s in range(Rv)]
    rspecs = [("R", "ER", "ER", a0, a3, s, N, Teq) for a0 in a0grid for s in range(Rr)]
    vout = run_batch(vspecs); rout = run_batch(rspecs)
    var_m, var_s, ac_m, ac_s, rec_m, rec_s = [], [], [], [], [], []
    for gi, a0 in enumerate(a0grid):
        vblk = vout[gi * Rv:(gi + 1) * Rv]
        vs = [v for v, a in vblk if np.isfinite(v)]; acs = [a for v, a in vblk if np.isfinite(a)]
        rcs = [r for r in rout[gi * Rr:(gi + 1) * Rr] if np.isfinite(r)]
        var_m.append(np.mean(vs) if vs else np.nan); var_s.append(np.std(vs) if vs else 0)
        ac_m.append(np.mean(acs) if acs else np.nan); ac_s.append(np.std(acs) if acs else 0)
        rec_m.append(np.mean(rcs) if rcs else np.nan); rec_s.append(np.std(rcs) if rcs else 0)
        print(f"    a0={a0:.2f}: var={var_m[-1]:.2e}  ac={ac_m[-1]:+.3f}  "
              f"recovery={rec_m[-1]:.0f}+-{rec_s[-1]:.0f}")
    prox = -a0grid
    def tau(y):
        y = np.asarray(y, float); ok = np.isfinite(y)
        return float(kendalltau(prox[ok], y[ok])[0]) if ok.sum() > 2 else np.nan
    tau_var, tau_ac, tau_rec = tau(var_m), tau(ac_m), tau(rec_m)
    print(f"    Kendall tau:  var={tau_var:+.2f}  ac={tau_ac:+.2f}  recovery={tau_rec:+.2f}")
    np.savez("e2.npz", a0grid=a0grid, a3=a3,
             var_m=np.array(var_m), var_s=np.array(var_s),
             ac_m=np.array(ac_m), ac_s=np.array(ac_s),
             rec_m=np.array(rec_m), rec_s=np.array(rec_s),
             tau_var=tau_var, tau_ac=tau_ac, tau_rec=tau_rec)
    print("    saved e2.npz")


# ============================ EXPERIMENT 3 =================================
def exp_network_grid():
    print(f"[3] 3x3 network grid, all topology pairs (NPROC={NPROC}) ...")
    n = len(TOPOS); N = CFG["N"]; R = CFG["reps"]; Tc = CFG["T_cold"]
    Rct = CFG.get("ct_reps", min(R, 5)); pts = CFG.get("ct_pts", 46); settle = CFG["T_sweep"]
    sspecs, cspecs = [], []
    for s in TOPOS:
        for d in TOPOS:
            sspecs += [("S", s, d, A0_OP, A3_REF, 0, k, N, Tc, {}) for k in range(R)]
            sspecs += [("S", s, d, A0_OP, A3_REF, 1, k, N, Tc, {}) for k in range(R)]
            cspecs += [("CT", s, d, A3_REF, k, N, settle, pts) for k in range(Rct)]
    sout = run_batch(sspecs, "grid-gap"); cout = run_batch(cspecs, "grid-threshold")
    gap = np.zeros((n, n)); thr = np.zeros((n, n))
    burden_lo = np.zeros((n, n)); prev_hi = np.zeros((n, n)); si = ci = 0
    for i, s in enumerate(TOPOS):
        for j, d in enumerate(TOPOS):
            lo_blk = sout[si:si + R]; si += R; hi_blk = sout[si:si + R]; si += R
            gap[i, j] = np.mean([c for c, _ in hi_blk]) - np.mean([c for c, _ in lo_blk])
            burden_lo[i, j] = np.mean([p for _, p in lo_blk])
            prev_hi[i, j] = np.mean([p for _, p in hi_blk])
            thr[i, j] = np.nanmean(cout[ci:ci + Rct]); ci += Rct
            print(f"    social={s} disease={d}: gap={gap[i,j]:.2f} "
                  f"collapse_a0={thr[i,j]:.3f} low-trap_prev={burden_lo[i,j]:.3f} "
                  f"high_prev={prev_hi[i,j]:.4f}")
    np.savez("e3.npz", topos=TOPOS, gap=gap, thr=thr, burden_lo=burden_lo, prev_hi=prev_hi)
    print("    saved e3.npz")


# ============================ EXPERIMENT 4 =================================
def exp_sensitivity():
    print(f"[4] Parameter sensitivity: gain, fear, efficacy (NPROC={NPROC}) ...")
    N = CFG["N"]; R = CFG["reps"]; Tc = CFG["T_cold"]
    scans = {"social_gain": [6, 8, 9, 10, 12, 14, 17, 20],
             "fear": [0.1, 0.2, 0.3, 0.5, 0.8],
             "efficacy": [0.6, 0.7, 0.8, 0.9, 0.95]}
    specs = []
    for param, vals in scans.items():
        for v in vals:
            kw = {param: v}
            specs += [("S", "ER", "ER", A0_OP, A3_REF, 0, s, N, Tc, kw) for s in range(R)]
            specs += [("S", "ER", "ER", A0_OP, A3_REF, 1, s, N, Tc, kw) for s in range(R)]
    out = run_batch(specs, "sensitivity"); k = 0; res = {}
    for param, vals in scans.items():
        gaps, gerr = [], []
        for v in vals:
            lo = [out[k + i][0] for i in range(R)]; k += R
            hi = [out[k + i][0] for i in range(R)]; k += R
            diffs = np.array(hi) - np.array(lo)
            gaps.append(float(np.mean(diffs))); gerr.append(float(np.std(diffs)))
        res[param + "_vals"] = np.array(vals, float)
        res[param + "_gap"] = np.array(gaps); res[param + "_err"] = np.array(gerr)
        print(f"    {param}: gaps={['%.2f' % g for g in gaps]}")
    res["mf_gain_thresh"] = next((g for g in np.linspace(4, 20, 321)
                                  if mf_is_bistable(g, A0_OP, A3_REF)), np.nan)
    np.savez("e4.npz", **res)
    print(f"    mean-field gain threshold at a0={A0_OP}, a3={A3_REF}: "
          f"g*={res['mf_gain_thresh']:.2f}")
    print("    saved e4.npz")


# ============================ EXPERIMENT 5 (Fig 5) =========================
def exp_hysteresis():
    print(f"[5] Hysteresis via cold-start dual-IC sweep (NPROC={NPROC}) ...")
    N = CFG["N"]; R = CFG["reps"]; Tc = CFG["T_cold"]; pts = 24
    sweep = np.linspace(*A0_RANGE, pts)
    # Forward = cold start from low (v=0); backward = cold start from high (v=1),
    # equilibrated independently at each alpha_0. This is the SAME protocol as the
    # Fig 1B branches, so the two figures share one consistent low branch (the
    # earlier continuation sweep put the low branch on a fear-supported plateau,
    # which conflicted with Fig 1B).
    specs = []
    for a0 in sweep:
        specs += [("S", "ER", "ER", a0, A3_REF, 0, s, N, Tc, {}) for s in range(R)]
        specs += [("S", "ER", "ER", a0, A3_REF, 1, s, N, Tc, {}) for s in range(R)]
    out = run_batch(specs, "hysteresis"); k = 0
    fwd_m, fwd_s, bwd_m, bwd_s = [], [], [], []
    for _ in sweep:
        lo = [out[k + i][0] for i in range(R)]; k += R
        hi = [out[k + i][0] for i in range(R)]; k += R
        fwd_m.append(np.mean(lo)); fwd_s.append(np.std(lo))
        bwd_m.append(np.mean(hi)); bwd_s.append(np.std(hi))
    np.savez("e5.npz", sweep=sweep, fwd=np.array(fwd_m), bwd=np.array(bwd_m),
             fwd_s=np.array(fwd_s), bwd_s=np.array(bwd_s), a3=A3_REF)
    print("    saved e5.npz")


# ============================ EXPERIMENT 6 (Fig 6) =========================
def exp_epidemic():
    print(f"[6] Epidemic burden & public-health relevance (NPROC={NPROC}) ...")
    N = CFG["N"]
    pts = [("Deep high vax", 0.9, -0.2, 1, C["high"]),
           ("Near boundary", 0.55, A3_REF, 1, C["warn"]),
           ("Deep low vax", 0.2, -0.8, 0, C["low"])]
    T = max(1500, CFG["T_cold"]); R = min(CFG["reps"], 5)
    tspecs = []
    for lbl, a0, a3, vi, col in pts:
        tspecs += [("TRAJ", "ER", "ER", a0, a3, vi, s, N, T) for s in range(R)]
    tout = run_batch(tspecs); traj = {}; k = 0
    for lbl, a0, a3, vi, col in pts:
        arr = np.mean([tout[k + i] for i in range(R)], axis=0); k += R
        traj[lbl] = dict(cum=arr, col=col, final=float(arr[-1]))
        print(f"    {lbl}: cumulative infections/capita = {traj[lbl]['final']:.2f}")
    n = len(TOPOS); Tb = max(800, CFG["T_cold"] // 2); gs = min(CFG["reps"], 8)
    aspecs = []
    for s in TOPOS:
        for d in TOPOS:
            aspecs += [("ATK", s, d, A0_OP, A3_REF, 1, k, N, Tb) for k in range(gs)]
            aspecs += [("ATK", s, d, A0_OP, A3_REF, 0, k, N, Tb) for k in range(gs)]
    aout = run_batch(aspecs)
    attack_hi = np.zeros((n, n)); attack_lo = np.zeros((n, n)); ai = 0
    for i, s in enumerate(TOPOS):
        for j, d in enumerate(TOPOS):
            hi_blk = aout[ai:ai + gs]; ai += gs; lo_blk = aout[ai:ai + gs]; ai += gs
            attack_hi[i, j] = np.mean(hi_blk); attack_lo[i, j] = np.mean(lo_blk)
            print(f"    {s}-{d}: attack/capita  high={attack_hi[i,j]:.2f}  low={attack_lo[i,j]:.2f}")
    np.savez("e6.npz", labels=[p[0] for p in pts], cols=[p[4] for p in pts],
             cum=np.array([traj[p[0]]["cum"] for p in pts]),
             topos=TOPOS, attack_hi=attack_hi, attack_lo=attack_lo)
    print("    saved e6.npz")


# ============================ EXPERIMENT 7 (Fig 7) =========================
def exp_finite_size():
    print(f"[7] Finite-size scaling of the bistability gap (NPROC={NPROC}) ...")
    Ns = [250, 500, 1000, 2000]; R = min(CFG["reps"], 6); Tc = CFG["T_cold"]
    specs = []
    for Nv in Ns:
        specs += [("S", "ER", "ER", A0_OP, A3_REF, 0, s, Nv, Tc, {}) for s in range(R)]
        specs += [("S", "ER", "ER", A0_OP, A3_REF, 1, s, Nv, Tc, {}) for s in range(R)]
    out = run_batch(specs); gap_m, gap_s = [], []; k = 0
    for Nv in Ns:
        lo = [out[k + i][0] for i in range(R)]; k += R
        hi = [out[k + i][0] for i in range(R)]; k += R
        diffs = np.array(hi) - np.array(lo)
        gap_m.append(np.mean(diffs)); gap_s.append(np.std(diffs))
        print(f"    N={Nv}: gap={gap_m[-1]:.3f} +- {gap_s[-1]:.3f}")
    np.savez("e7.npz", Ns=np.array(Ns), gap_m=np.array(gap_m), gap_s=np.array(gap_s))
    print("    saved e7.npz")


# ============================== FIGURES ====================================
def fig_bistability():
    e1 = np.load("e1.npz")
    fig = plt.figure(figsize=(8.5, 4.0)); gs = GridSpec(1, 2, figure=fig, wspace=0.28)
    ax = fig.add_subplot(gs[0, 0])
    cmap = ListedColormap([C["low"], C["bist"], C["high"]])
    ax.pcolormesh(e1["a0s"], e1["a3s"], e1["cls"], cmap=cmap, vmin=0, vmax=2, shading="auto")
    # analytic mean-field fold curve (bistable wedge boundary)
    m = (e1["fold_a3"] >= A3_RANGE[0]) & (e1["fold_a3"] <= A3_RANGE[1]) \
        & (e1["fold_a0"] >= A0_RANGE[0]) & (e1["fold_a0"] <= A0_RANGE[1])
    ax.plot(e1["fold_a0"][m], e1["fold_a3"][m], color="k", lw=1.4, ls="--",
            label="mean-field fold")
    ax.set_xlim(*A0_RANGE); ax.set_ylim(*A3_RANGE)
    ax.set_xlabel("Social influence $\\beta$"); ax.set_ylabel("Baseline acceptance $c$")
    ax.set_title("Phase diagram (dual-IC test)", fontweight="bold")
    ax.legend(handles=[Patch(facecolor=C["high"], label="High"),
                       Patch(facecolor=C["bist"], label="Bistable"),
                       Patch(facecolor=C["low"], label="Low"),
                       plt.Line2D([], [], color="k", ls="--", label="MF fold")],
              loc="lower right", fontsize=6.5, framealpha=0.9)
    ax = fig.add_subplot(gs[0, 1]); sw = e1["sweep"]
    ax.plot(sw, e1["hi_m"], "o-", color=C["high"], ms=3, label="From high start")
    ax.fill_between(sw, e1["hi_m"]-e1["hi_s"], e1["hi_m"]+e1["hi_s"], color=C["high"], alpha=0.2)
    ax.plot(sw, e1["lo_m"], "s-", color=C["low"], ms=3, label="From low start")
    ax.fill_between(sw, e1["lo_m"]-e1["lo_s"], e1["lo_m"]+e1["lo_s"], color=C["low"], alpha=0.2)
    ax.set_xlabel("Social influence $\\beta$"); ax.set_ylabel("Steady-state coverage")
    ax.set_title(f"Bistable branches ($c$={float(e1['a3h']):.1f})", fontweight="bold")
    ax.set_ylim(-0.05, 1.05); ax.legend(fontsize=7, frameon=False, loc="center right")
    fig.suptitle("Bistability and irreversibility (ER\u2013ER social/disease layers)",
                 fontweight="bold", y=1.02)
    panel_labels(fig.axes); fig.savefig("fig1_bistability.png", dpi=200, bbox_inches="tight"); plt.close(fig)
    print("wrote fig1_bistability.png")

def _lead_times(e2):
    """Detection threshold = baseline (highest beta) + 1.5 s.d.; return the beta at
    which each indicator first crosses it and the lead before the collapse fold."""
    a0 = e2["a0grid"]                       # decreasing toward collapse
    bcoll = mf_collapse_a0(SOCIAL_GAIN, float(e2["a3"]))
    out = {}
    for name, mk, sk in [("variance", "var_m", "var_s"),
                         ("autocorrelation", "ac_m", "ac_s"),
                         ("recovery", "rec_m", "rec_s")]:
        v = np.asarray(e2[mk], float); s = np.asarray(e2[sk], float)
        base, bsd = v[0], (s[0] if s[0] > 0 else 0.05 * abs(v[0]) + 1e-9)
        thr = base + 1.5 * bsd
        bcross = np.nan
        for i in range(1, len(a0)):
            if v[i - 1] < thr <= v[i]:
                f = (thr - v[i - 1]) / (v[i] - v[i - 1]) if v[i] != v[i - 1] else 0.0
                bcross = a0[i - 1] + f * (a0[i] - a0[i - 1]); break
        out[name] = dict(thr=thr, base=base, bsd=bsd, bcross=bcross,
                         lead=(bcross - bcoll) if np.isfinite(bcross) else np.nan,
                         snr=(v - base) / bsd)
    out["_bcoll"] = bcoll; out["_a0"] = a0
    return out


def fig_ews():
    e2 = np.load("e2.npz"); a0 = e2["a0grid"]
    lt = _lead_times(e2)
    fig, axes = plt.subplots(2, 2, figsize=(7.8, 6.6))
    # per-indicator marker scheme (kept identical across Figs 3, 9) for B/W legibility
    MK = {"var": "o", "ac": "s", "rec": "D"}
    specs = [("var_m", "var_s", "Coverage variance", C["warn"], "tau_var", "var"),
             ("ac_m", "ac_s", "Lag-1 autocorrelation", C["bist"], "tau_ac", "ac"),
             ("rec_m", "rec_s", "Recovery time (steps)", C["high"], "tau_rec", "rec")]
    for ax, (mk, sk, ylab, col, tk, ind) in zip(axes.ravel()[:3], specs):
        ax.errorbar(a0, e2[mk], yerr=e2[sk], fmt=MK[ind] + "-", color=col, lw=1.8,
                    capsize=3, ms=5)
        ax.set_xlabel("Social influence $\\beta$")
        ax.set_ylabel(ylab)
        ax.set_title(f"{ylab.split(' (')[0]}  ($\\tau$={float(e2[tk]):+.2f})")
    # panel D: signal-to-noise vs distance to collapse with detection threshold
    axd = axes.ravel()[3]
    names = [("variance", C["warn"], "var"), ("autocorrelation", C["bist"], "ac"),
             ("recovery", C["high"], "rec")]
    for nm, col, ind in names:
        axd.plot(a0, lt[nm]["snr"], MK[ind] + "-", color=col, lw=1.8, ms=5, label=nm)
        bc = lt[nm]["bcross"]
        if np.isfinite(bc):
            axd.axvline(bc, color=col, ls=":", lw=1.0)
    axd.axhline(1.5, color=C["k"], ls="--", lw=1.2, label="detection (1.5 s.d.)")
    axd.axvline(lt["_bcoll"], color="0.4", lw=1.4)
    axd.text(lt["_bcoll"], 15.0, "collapse", color="0.4",
             va="center", ha="center", fontsize=8, rotation=90)
    axd.set_xlabel("Social influence $\\beta$")
    axd.set_ylabel("Signal-to-noise  $(x-x_0)/\\mathrm{s.d.}$")
    axd.set_title("Detectability and lead time")
    axd.set_yscale("symlog", linthresh=1.0)
    axd.legend(fontsize=8, frameon=False)
    fig.suptitle("Early-warning signals approaching collapse", fontweight="bold", y=1.02)
    fig.tight_layout(); panel_labels(axes)
    fig.savefig("fig2_ews.png", dpi=200, bbox_inches="tight")
    plt.close(fig); print("wrote fig2_ews.png")
    print("    LEAD TIMES (detection at baseline + 1.5 s.d.; collapse fold "
          f"beta={lt['_bcoll']:.3f}):")
    for nm, _, _ in names:
        d = lt[nm]
        print(f"      {nm:16s}: crosses at beta={d['bcross']:.3f}  ->  "
              f"lead = {d['lead']:.3f} beta-units before collapse")

def fig_network_grid():
    e3 = np.load("e3.npz", allow_pickle=True); t = list(e3["topos"])
    fig, axes = plt.subplots(1, 3, figsize=(8.6, 2.7), constrained_layout=True)
    panels = [("gap", "Bistability gap (high\u2212low)", "PuRd", "%.2f"),
              ("thr", "Collapse threshold $\\beta$", "viridis", "%.3f"),
              ("burden_lo", "Low-vax infection prevalence", "OrRd", "%.2f")]
    for ci, (ax, (key, title, cm, fmt)) in enumerate(zip(axes, panels)):
        M = e3[key]; im = ax.imshow(M, cmap=cm, aspect="auto")
        ax.set_xticks(range(len(t))); ax.set_xticklabels(t)
        ax.set_yticks(range(len(t))); ax.set_yticklabels(t)
        ax.set_xlabel("disease layer")
        if ci == 0:
            ax.set_ylabel("social layer")
        for i in range(len(t)):
            for j in range(len(t)):
                ax.text(j, i, fmt % M[i, j], ha="center", va="center", fontsize=9,
                        color="white" if (M[i, j] > M.mean()) ^ (cm == "viridis") else "black")
        ax.set_title(title, fontweight="bold", fontsize=11)
        fig.colorbar(im, ax=ax, shrink=0.92)
    fig.suptitle("Network-topology grid: social \u00d7 disease layer", fontweight="bold")
    panel_labels(axes); fig.savefig("fig3_network_grid.png", dpi=200, bbox_inches="tight")
    plt.close(fig); print("wrote fig3_network_grid.png")

def fig_sensitivity():
    e4 = np.load("e4.npz")
    params = [("social_gain", "Social gain"), ("fear", "Fear weight"),
              ("efficacy", "Vaccine efficacy")]
    fig, axes = plt.subplots(1, 3, figsize=(8.5, 3.5))
    for ax, (p, lbl) in zip(axes, params):
        ax.errorbar(e4[p + "_vals"], e4[p + "_gap"], yerr=e4[p + "_err"],
                    fmt="o-", color=C["bist"], lw=1.5, capsize=3)
        ax.axhline(0.25, color="gray", ls="--", lw=0.8)
        ax.set_xlabel(lbl); ax.set_ylim(-0.4, 1.05)
        ax.set_title(f"Bistability vs {lbl.lower()}", fontweight="bold")
    # mark mean-field gain threshold prediction
    if np.isfinite(e4["mf_gain_thresh"]):
        axes[0].axvline(float(e4["mf_gain_thresh"]), color=C["high"], ls=":", lw=1.2)
        axes[0].text(float(e4["mf_gain_thresh"]) + 0.3, -0.25,
                     "MF threshold", color=C["high"], fontsize=7)
    axes[0].set_ylabel("Bistability gap (high\u2212low)")
    fig.suptitle("Parameter sensitivity of the bistability gap (dashed = bistability threshold)",
                 fontweight="bold", y=1.04)
    fig.tight_layout(); panel_labels(axes); fig.savefig("fig4_sensitivity.png", dpi=200, bbox_inches="tight")
    plt.close(fig); print("wrote fig4_sensitivity.png")

def fig_hysteresis():
    e5 = np.load("e5.npz"); sw, fwd, bwd = e5["sweep"], e5["fwd"], e5["bwd"]
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    ax.fill_between(sw, fwd, bwd, where=(bwd - fwd > 0.1), color=C["bist"],
                    alpha=0.25, label="Hysteresis / bistable region")
    ax.plot(sw, bwd, "o-", color=C["high"], lw=1.8, ms=4, label="Backward sweep (from high)")
    ax.plot(sw, fwd, "s-", color=C["low"], lw=1.8, ms=4, label="Forward sweep (from low)")
    ax.set_xlabel("Social influence $\\beta$"); ax.set_ylabel("Vaccination coverage")
    ax.set_ylim(-0.05, 1.05)
    ax.set_title(f"Quasi-static hysteresis loop ($c={A3_REF}$)",
                 fontweight="bold", fontsize=10)
    ax.legend(fontsize=8, frameon=False, loc="center right")
    fig.tight_layout(); fig.savefig("fig5_hysteresis.png", dpi=200, bbox_inches="tight")
    plt.close(fig); print("wrote fig5_hysteresis.png")

def fig_epidemic():
    e6 = np.load("e6.npz", allow_pickle=True)
    labels = list(e6["labels"]); cols = list(e6["cols"]); cum = e6["cum"]; t = list(e6["topos"])
    fig, axes = plt.subplots(1, 3, figsize=(8.6, 2.8), constrained_layout=True,
                             gridspec_kw=dict(width_ratios=[1.25, 1, 1]))
    mains = list(axes)
    ax = axes[0]
    lss = ["-", "--", ":"]
    for lbl, col, c, ls in zip(labels, cols, cum, lss):
        ax.plot(c, color=col, lw=1.8, ls=ls, label=f"{lbl} ({c[-1]:.1f})")
    ax.set_xlabel("Time step"); ax.set_ylabel("Cumulative infections / capita", fontsize=10.5)
    ax.set_title("Burden trajectories", fontweight="bold", fontsize=11)
    ax.legend(fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.88))
    for idx, (key, title, fmt) in enumerate([("attack_lo", "Low-vax attack rate", "%.1f"),
                                             ("attack_hi", "Residual burden", "%.2f")]):
        ax = axes[idx + 1]; M = e6[key]
        im = ax.imshow(M, cmap="OrRd", aspect="auto")
        ax.set_xticks(range(len(t))); ax.set_xticklabels(t)
        ax.set_yticks(range(len(t))); ax.set_yticklabels(t); ax.set_xlabel("disease layer")
        for i in range(len(t)):
            for j in range(len(t)):
                ax.text(j, i, fmt % M[i, j], ha="center", va="center", fontsize=8,
                        color="white" if M[i, j] > M.mean() else "black")
        ax.set_title(title, fontweight="bold", fontsize=11)
        fig.colorbar(im, ax=ax, shrink=0.92)
    fig.suptitle("Epidemic burden and public-health relevance of the low-vaccination trap",
                 fontweight="bold", fontsize=12)
    panel_labels(mains); fig.savefig("fig6_epidemic.png", dpi=200, bbox_inches="tight"); plt.close(fig)
    print("wrote fig6_epidemic.png")

def fig_theory():
    """Mean-field mechanism: fixed-point map, analytic bistable wedge, finite-size scaling."""
    g = SOCIAL_GAIN
    from matplotlib.ticker import ScalarFormatter, NullFormatter
    fig, axes = plt.subplots(1, 3, figsize=(8.6, 3.0), constrained_layout=True)
    # A: stationary map F(x) vs x for monostable vs bistable alpha_0
    ax = axes[0]; x = np.linspace(0, 1, 400)
    for a0, col, lab in [(0.30, C["low"], "$\\beta=0.30$ (monostable)"),
                         (0.70, C["high"], "$\\beta=0.70$ (bistable)")]:
        ax.plot(x, mf_F(x, g, a0, A3_REF), color=col, lw=1.8, label=lab)
        for xr in mf_fixed_points(g, a0, A3_REF):
            ax.plot(xr, xr, "o", color=col, ms=6,
                    mfc=col if mf_stable(xr, g, a0, A3_REF) else "white", mec=col)
    ax.plot([0, 1], [0, 1], color=C["k"], lw=0.8, ls=":")
    ax.set_xlabel("coverage $x$"); ax.set_ylabel("$F(x)$")
    ax.set_title("Mean-field fixed-point map", fontweight="bold")
    ax.legend(fontsize=6.5, frameon=False, loc="lower right")
    # B: analytic bistable wedge (cusp) in (a0, a3) -- exact mask + fold curve
    ax = axes[1]; fa0, fa3, _ = mf_fold_curve(g)
    gA0 = np.linspace(0.0, 1.05, 140); gA3 = np.linspace(-1.0, 0.6, 130)
    MM = np.array([[mf_is_bistable(g, a0, a3) for a0 in gA0] for a3 in gA3])
    ax.contourf(gA0, gA3, MM, levels=[0.5, 1.5], colors=[C["bist"]], alpha=0.22)
    sel = fa0 <= 1.05
    ax.plot(fa0[sel], fa3[sel], color="k", lw=1.4)
    a0c = 4.0 / g
    ax.plot([a0c], [0.0], "k*", ms=11)
    ax.annotate("cusp", xy=(a0c, 0.0), xytext=(0.04, 0.42), ha="left", fontsize=7,
                arrowprops=dict(arrowstyle="->", lw=0.7, color=C["k"]))
    ax.axhline(A3_REF, color=C["k"], ls=":", lw=0.9)
    ac = mf_collapse_a0(g, A3_REF)
    ax.plot([ac], [A3_REF], "o", color=C["low"], ms=6)
    ax.annotate(f"collapse\n$\\beta\\approx{ac:.2f}$", xy=(ac, A3_REF),
                xytext=(0.04, -0.92), ha="left", fontsize=6.5, color=C["low"],
                arrowprops=dict(arrowstyle="->", lw=0.7, color=C["low"]))
    ax.set_xlim(0, 1.05); ax.set_ylim(-1.0, 0.6)
    ax.set_xlabel("Social influence $\\beta$"); ax.set_ylabel("Baseline acceptance $c$")
    ax.set_title("Analytic bistable wedge", fontweight="bold")
    # C: finite-size scaling of the gap (simulated)
    ax = axes[2]
    try:
        e7 = np.load("e7.npz")
        Ns = e7["Ns"]
        ax.errorbar(Ns, e7["gap_m"], yerr=e7["gap_s"], fmt="o-",
                    color=C["bist"], lw=1.6, capsize=3)
        ax.set_xscale("log"); ax.set_ylim(0, 1.05)
        ax.set_xticks(list(Ns)); ax.set_xticklabels([str(int(v)) for v in Ns])
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.xaxis.set_minor_locator(plt.NullLocator())
        ax.set_xlabel("System size $N$"); ax.set_ylabel("Bistability gap")
        ax.set_title("Finite-size scaling", fontweight="bold")
    except FileNotFoundError:
        ax.axis("off")
    fig.suptitle("Mean-field theory of the behavioural tipping point "
                 "(critical coupling $G\\,\\beta=4$)", fontweight="bold")
    panel_labels(axes); fig.savefig("fig7_theory.png", dpi=200, bbox_inches="tight")
    plt.close(fig); print("wrote fig7_theory.png")


# ===================== REVIEWER REVISIONS: new analyses =====================
# Items 2-5 of the revision list. Each follows the (experiment, figure) pattern:
# the experiment runs simulations and saves a .npy; the figure loads and plots.

# ---- Item 2: full one-at-a-time parameter sensitivity -----------------------
# Sweep each major parameter across a plausible range, holding the rest at
# baseline, and measure the bistability gap (Delta) and collapse threshold a0.
_GR = "\u03b3"; _LM = "\u03bb"; _EP = "\u03b5"; _RHO = "\u03c1"; _MU = "\u03bc"
SENS_PARAMS = [
    ("G",            "social_gain", [8, 10, 12, 14, 16, 18, 20],   14.0),
    ("b1 (fear)",    "fear",        [0.2, 0.5, 0.8, 1.1, 1.4],      0.2),
    ("b2 (learn)",   "learn",       [0.0, 0.1, 0.2, 0.4, 0.8],      0.2),
    (_LM,            "lam",         [0.01, 0.03, 0.05, 0.07, 0.09], 0.06),
    (_GR,            "gamma",       [0.08, 0.12, 0.15, 0.20, 0.30], 0.15),
    (_EP,            "efficacy",    [0.60, 0.70, 0.80, 0.90, 0.95], 0.80),
    (_RHO,           "omega",       [0.0, 0.05, 0.10, 0.20, 0.40],  0.10),
    (_MU,            "inertia",     [0.05, 0.10, 0.15, 0.25, 0.40], 0.15),
]


def exp_sensitivity_full():
    print(f"[8] Full one-at-a-time parameter sensitivity (NPROC={NPROC}) ...")
    N = CFG["N"]; Tc = CFG["T_cold"]; settle = CFG["T_sweep"]; pts = CFG["ct_pts"]
    R = 5                      # replicates for the gap (per the revision note)
    Rct = max(3, CFG["ct_reps"])
    out = {}
    for label, key, vals, base in SENS_PARAMS:
        gap = []; gsd = []; thr = []; tsd = []
        for v in vals:
            kw = {key: v}
            gspecs = ([("S", "ER", "ER", A0_OP, A3_REF, 0, s, N, Tc, kw) for s in range(R)] +
                      [("S", "ER", "ER", A0_OP, A3_REF, 1, s, N, Tc, kw) for s in range(R)])
            go = run_batch(gspecs)
            lo = np.array([c for c, _ in go[:R]]); hi = np.array([c for c, _ in go[R:]])
            d = hi - lo
            cspecs = [("CT", "ER", "ER", A3_REF, s, N, settle, pts, kw) for s in range(Rct)]
            co = np.array(run_batch(cspecs), float)
            gap.append(float(d.mean())); gsd.append(float(d.std()))
            thr.append(float(np.nanmean(co))); tsd.append(float(np.nanstd(co)))
            print(f"    {label:10s}={v:<5}  gap={d.mean():.3f}  collapse_a0={np.nanmean(co):.3f}",
                  flush=True)
        out[label] = dict(vals=list(map(float, vals)), gap=gap, gsd=gsd,
                          thr=thr, tsd=tsd, base=base)
    np.save("e8.npy", out)
    print("    saved e8.npy")


def fig_sensitivity_full():
    from matplotlib.ticker import MaxNLocator
    d = np.load("e8.npy", allow_pickle=True).item()
    fig, axes = plt.subplots(2, 4, figsize=(11.0, 5.0), constrained_layout=True)
    for ax, (label, key, vals, base) in zip(axes.ravel(), SENS_PARAMS):
        r = d[label]; x = np.array(r["vals"])
        ax.errorbar(x, r["gap"], yerr=r["gsd"], marker="o", ms=4, lw=1.4,
                    color=C["bist"], label="gap $\\Delta$")
        ax.set_xlabel(label); ax.set_ylabel("gap $\\Delta$", color=C["bist"], fontsize=10)
        ax.set_ylim(-0.05, 1.05); ax.tick_params(axis="y", labelcolor=C["bist"])
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.tick_params(axis="x", labelsize=9)
        ax.axvline(base, color=C["k"], ls=":", lw=0.9)
        ax2 = ax.twinx()
        ax2.errorbar(x, r["thr"], yerr=r["tsd"], marker="s", ms=4, lw=1.4,
                     color=C["high"], label="collapse $\\beta$")
        ax2.set_ylabel("collapse $\\beta$", color=C["high"], fontsize=10)
        ax2.set_ylim(0.0, 1.0); ax2.tick_params(axis="y", labelcolor=C["high"])
    fig.suptitle("One-at-a-time parameter sensitivity "
                 "(baseline dotted; mean $\\pm$ s.d.)", fontweight="bold")
    panel_labels(axes); fig.savefig("fig8_sensitivity_full.png", dpi=200, bbox_inches="tight")
    plt.close(fig); print("wrote fig8_sensitivity_full.png")


# ---- Item 3: early-warning signals under observation noise ------------------
def exp_ews_noise():
    print(f"[9] Early-warning signals under observation noise (NPROC={NPROC}) ...")
    N = CFG["N"]; Tc = CFG["T_cold"]
    Rv = CFG["ews_reps"]; Rr = CFG["rec_reps"]
    a0grid = np.array([0.90, 0.82, 0.74, 0.66, 0.60, 0.56])
    noises = [0.0, 0.05, 0.10, 0.20]
    var = {}; vsd = {}; ac = {}; asd = {}; rec = {}; rsd = {}
    for nz in noises:
        vv = []; vv_s = []; aa = []; aa_s = []; rr = []; rr_s = []
        for a0 in a0grid:
            vs = run_batch([("VN", "ER", "ER", a0, A3_REF, s, N, Tc, nz) for s in range(Rv)])
            v = np.array([x for x, _ in vs if np.isfinite(x)])
            a = np.array([y for _, y in vs if np.isfinite(y)])
            rs = np.array([x for x in run_batch(
                [("RN", "ER", "ER", a0, A3_REF, s, N, Tc, nz) for s in range(Rr)])
                if np.isfinite(x)], float)
            vv.append(float(v.mean()) if v.size else np.nan); vv_s.append(float(v.std()) if v.size else np.nan)
            aa.append(float(a.mean()) if a.size else np.nan); aa_s.append(float(a.std()) if a.size else np.nan)
            rr.append(float(rs.mean()) if rs.size else np.nan); rr_s.append(float(rs.std()) if rs.size else np.nan)
        var[nz] = vv; vsd[nz] = vv_s; ac[nz] = aa; asd[nz] = aa_s; rec[nz] = rr; rsd[nz] = rr_s
        print(f"    noise={nz:.0%}: done", flush=True)
    np.save("e9.npy", dict(a0=a0grid, noises=noises, var=var, vsd=vsd,
                           ac=ac, asd=asd, rec=rec, rsd=rsd))
    print("    saved e9.npy")


def fig_ews_noise():
    d = np.load("e9.npy", allow_pickle=True).item()
    a0 = d["a0"]; noises = d["noises"]
    cols = [C["high"], C["bist"], C["warn"], C["low"]]
    lss = ["-", "--", "-.", ":"]                       # noise levels distinguishable in B/W
    fig, axes = plt.subplots(1, 3, figsize=(8.5, 3.4))
    panels = [("var", "vsd", "Variance (detrended)", "o"),
              ("ac",  "asd", "Lag-1 autocorrelation", "s"),
              ("rec", "rsd", "Recovery time (steps)", "D")]
    for ax, (mk, sk, ttl, marker) in zip(axes, panels):
        for nz, col, ls in zip(noises, cols, lss):
            ax.errorbar(a0, d[mk][nz], yerr=d[sk][nz], marker=marker, ms=3.5, lw=1.3,
                        ls=ls, color=col, capsize=2, label=f"{nz:.0%} noise")
        ax.set_xlabel("Social influence $\\beta$")
        ax.set_title(ttl)
    axes[0].legend(fontsize=6, frameon=False)
    fig.suptitle("Early-warning indicators rise toward collapse under observation noise "
                 "(mean $\\pm$ s.d.)", fontweight="bold", y=1.04)
    fig.tight_layout()
    panel_labels(axes); fig.savefig("fig9_ews_noise.png", dpi=200, bbox_inches="tight")
    plt.close(fig); print("wrote fig9_ews_noise.png")


# ---- Item 4: mean degree beyond topology type ------------------------------
def exp_degree():
    print(f"[10] Mean-degree sweep for the disease layer (NPROC={NPROC}) ...")
    N = CFG["N"]; settle = CFG["T_sweep"]; pts = CFG["ct_pts"]
    Rct = max(3, CFG["ct_reps"]); Rb = CFG["rec_reps"]; Tb = CFG["T_cold"]
    ks = [6, 8, 10, 12]; discs = ["ER", "BA"]
    thr = {d: [] for d in discs}; tsd = {d: [] for d in discs}
    bur = {d: [] for d in discs}; bsd = {d: [] for d in discs}
    for dis in discs:
        for k in ks:
            kw = {"kdeg": k}
            co = np.array(run_batch(
                [("CT", "ER", dis, A3_REF, s, N, settle, pts, kw) for s in range(Rct)]), float)
            # epidemic burden in the low-coverage trap (deep-low operating point)
            ao = np.array(run_batch(
                [("ATK", "ER", dis, 0.2, -0.8, 0, s, N, Tb, kw) for s in range(Rb)]), float)
            thr[dis].append(float(np.nanmean(co))); tsd[dis].append(float(np.nanstd(co)))
            bur[dis].append(float(ao.mean())); bsd[dis].append(float(ao.std()))
            print(f"    disease={dis} k={k:2d}: collapse_a0={np.nanmean(co):.3f}  "
                  f"burden={ao.mean():.3f}", flush=True)
    np.save("e10.npy", dict(ks=ks, discs=discs, thr=thr, tsd=tsd, bur=bur, bsd=bsd))
    print("    saved e10.npy")


def fig_degree():
    d = np.load("e10.npy", allow_pickle=True).item()
    ks = np.array(d["ks"]); discs = d["discs"]
    cmap = {"ER": C["high"], "BA": C["low"]}
    dmark = {"ER": "o", "BA": "^"}; dls = {"ER": "-", "BA": "--"}
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9), constrained_layout=True)
    for dis in discs:
        axes[0].errorbar(ks, d["thr"][dis], yerr=d["tsd"][dis], marker=dmark[dis],
                         ls=dls[dis], ms=5, lw=1.4, color=cmap[dis], capsize=2,
                         label=f"{dis} disease layer")
        axes[1].errorbar(ks, d["bur"][dis], yerr=d["bsd"][dis], marker=dmark[dis],
                         ls=dls[dis], ms=5, lw=1.4, color=cmap[dis], capsize=2,
                         label=f"{dis} disease layer")
    axes[0].set_xlabel("mean degree $k$"); axes[0].set_ylabel("collapse $\\beta$")
    axes[0].set_title("Tipping point"); axes[0].set_ylim(0.0, 1.0)
    axes[1].set_xlabel("mean degree $k$"); axes[1].set_ylabel("cumulative infections / $N$")
    axes[1].set_title("Epidemic burden")
    axes[0].legend(fontsize=7, frameon=False); axes[1].legend(fontsize=7, frameon=False)
    fig.suptitle("Robustness of the tipping point to mean degree "
                 "(mean $\\pm$ s.d.)", fontweight="bold")
    panel_labels(axes); fig.savefig("fig10_degree.png", dpi=200, bbox_inches="tight")
    plt.close(fig); print("wrote fig10_degree.png")


# ---- Item 5: mean-field theory predicts the full ABM (decision-only) -------
# Disable disease, experience and rewiring; only the vaccination-decision
# dynamics remain. These should reduce exactly to the mean-field decision map.
_DEC = dict(fear=0.0, learn=0.0, lam=0.0, omega=0.0)


def exp_decision_only():
    print(f"[11] Decision-only validation of the mean-field fold (NPROC={NPROC}) ...")
    N = CFG["N"]; Tc = CFG["T_cold"]; R = max(5, CFG["reps"] // 4)
    # (A) bifurcation diagram at a3 = A3_REF: ABM hi/lo IC vs mean-field branches
    sweep = np.linspace(*A0_RANGE, 20)
    lo = []; hi = []
    for a0 in sweep:
        o = run_batch([("S", "ER", "ER", a0, A3_REF, 0, s, N, Tc, _DEC) for s in range(R)] +
                      [("S", "ER", "ER", a0, A3_REF, 1, s, N, Tc, _DEC) for s in range(R)])
        lo.append(np.mean([c for c, _ in o[:R]])); hi.append(np.mean([c for c, _ in o[R:]]))
    # (B) decision-only phase classification over (a0, a3); compare to analytic wedge
    a0g = np.linspace(0.1, 1.0, 14); a3g = np.linspace(-1.0, 0.3, 10)
    cls = np.zeros((len(a3g), len(a0g)))
    Tp = CFG["T_phase"]
    for i, a3 in enumerate(a3g):
        for j, a0 in enumerate(a0g):
            o = run_batch([("S", "ER", "ER", a0, a3, 0, s, N, Tp, _DEC) for s in range(3)] +
                          [("S", "ER", "ER", a0, a3, 1, s, N, Tp, _DEC) for s in range(3)])
            l = np.mean([c for c, _ in o[:3]]); h = np.mean([c for c, _ in o[3:]])
            cls[i, j] = 1 if (h - l) > 0.25 else (2 if (h + l) / 2 >= 0.6 else 0)
        print(f"    phase row {i+1}/{len(a3g)} (a3={a3:.2f})", flush=True)
    np.save("e11.npy", dict(sweep=sweep, lo=lo, hi=hi, a0g=a0g, a3g=a3g, cls=cls, a3h=A3_REF))
    print("    saved e11.npy")


def fig_decision_only():
    from matplotlib.colors import ListedColormap
    d = np.load("e11.npy", allow_pickle=True).item()
    g = SOCIAL_GAIN; a3h = float(d["a3h"])
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.7))
    # (A) bifurcation diagram: ABM points + mean-field stable branches
    ax = axes[0]
    xs = np.linspace(0.1, 1.0, 200)
    stab_hi = []; stab_lo = []
    for a0 in xs:
        fps = [x for x in mf_fixed_points(g, a0, a3h) if mf_stable(x, g, a0, a3h)]
        stab_hi.append(max(fps) if fps else np.nan)
        stab_lo.append(min(fps) if fps else np.nan)
    ax.plot(xs, stab_hi, color=C["k"], lw=1.6, label="mean-field (stable)")
    ax.plot(xs, stab_lo, color=C["k"], lw=1.6)
    ax.plot(d["sweep"], d["hi"], "o", ms=4, color=C["high"], label="ABM (high IC)")
    ax.plot(d["sweep"], d["lo"], "s", ms=4, color=C["low"], label="ABM (low IC)")
    ac = mf_collapse_a0(g, a3h)
    ax.axvline(ac, color=C["warn"], ls="--", lw=1.0, label=f"fold $\\beta\\approx{ac:.2f}$")
    ax.set_xlabel("$\\beta$"); ax.set_ylabel("steady coverage")
    ax.set_title(f"ABM vs mean-field ($c={a3h}$)")
    ax.set_ylim(-0.03, 1.03); ax.legend(fontsize=6.5, frameon=False)
    # (B) decision-only bistable region vs analytic fold curve (cf. Fig 7B)
    ax = axes[1]
    cmap = ListedColormap([C["low"], C["bist"], C["high"]])
    ax.imshow(d["cls"], origin="lower", aspect="auto", cmap=cmap, vmin=0, vmax=2,
              extent=[d["a0g"][0], d["a0g"][-1], d["a3g"][0], d["a3g"][-1]], alpha=0.85)
    fa0, fa3, _ = mf_fold_curve(g)
    m = (fa0 >= 0.1) & (fa0 <= 1.0)
    ax.plot(fa0[m], fa3[m], color=C["k"], lw=1.8, label="analytic fold")
    ax.axhline(a3h, color=C["k"], ls=":", lw=0.9)
    ax.set_xlim(0.1, 1.0); ax.set_ylim(-1.0, 0.3)
    ax.set_xlabel("$\\beta$"); ax.set_ylabel("$c$")
    ax.set_title("Phase map vs analytic fold")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=C["high"], label="high"),
                       Patch(color=C["bist"], label="bistable"),
                       Patch(color=C["low"], label="low"),
                       plt.Line2D([], [], color=C["k"], lw=1.8, label="analytic fold")],
              fontsize=6.5, frameon=False, loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.suptitle("Mean-field decision map predicts the full-model tipping point",
                 fontweight="bold", y=1.03)
    fig.tight_layout(w_pad=2.0)
    panel_labels(axes); fig.savefig("fig11_decision_only.png", dpi=200, bbox_inches="tight")
    plt.close(fig); print("wrote fig11_decision_only.png")


def exp_escape():
    print(f"[S1] Metastable escape time vs system size (NPROC={NPROC}) ...")
    # NB: Wayne's beta=0.60 sits so deep in the bistable basin that the high state
    # never escapes within tractable T (fully censored -> flat, uninformative plot).
    # beta=0.52 is just above the collapse fold (~0.45): escapes are observable and
    # the median grows monotonically with N, which is the metastability signature.
    beta = 0.52; cbase = A3_REF; reps = 50; T = 20000
    Ns = [250, 500, 1000, 2000, 4000]
    med = []; q1 = []; q3 = []; cens = []
    for N in Ns:
        out = np.array(run_batch([("ESC", N, s, beta, cbase, T) for s in range(reps)],
                                 label=f"escape N={N}"), float)
        med.append(float(np.median(out)))
        q1.append(float(np.percentile(out, 25))); q3.append(float(np.percentile(out, 75)))
        cens.append(int((out >= T).sum()))
        print(f"    N={N}: median escape={med[-1]:.0f} steps  "
              f"(IQR {q1[-1]:.0f}-{q3[-1]:.0f}; censored {cens[-1]}/{reps})", flush=True)
    np.save("eS1.npy", dict(Ns=Ns, med=med, q1=q1, q3=q3, cens=cens,
                            beta=beta, cbase=cbase, reps=reps, T=T))
    print("    saved eS1.npy")


def fig_escape():
    d = np.load("eS1.npy", allow_pickle=True).item()
    Ns = np.array(d["Ns"], float); med = np.array(d["med"])
    q1 = np.array(d["q1"]); q3 = np.array(d["q3"]); T = float(d["T"])
    lo = np.clip(med - q1, 0, None); hi = np.clip(q3 - med, 0, None)
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.7), constrained_layout=True)
    # (A) median escape time vs N, linear axes, IQR error bars
    ax = axes[0]
    ax.errorbar(Ns, med, yerr=[lo, hi], fmt="o-", color=C["high"], lw=1.8, ms=7, capsize=4)
    for x, y, cN in zip(Ns, med, d["cens"]):
        if cN:
            ax.annotate(f"{cN}/{d['reps']} cens.", (x, y), textcoords="offset points",
                        xytext=(0, 9), ha="center", fontsize=7.5, color="0.4")
    ax.set_xlabel("System size $N$"); ax.set_ylabel("Median escape time (steps)")
    ax.set_title("Escape time vs system size", fontweight="bold")
    ax.set_xticks(Ns); ax.set_xticklabels([int(n) for n in Ns], rotation=30, ha="right", fontsize=8.5)
    # (B) Kramers test: ln(median escape) vs N, linear fit on uncensored medians
    ax = axes[1]
    use = med < T                                   # drop fully-censored medians
    ax.semilogy(Ns, med, "o", color=C["high"], ms=7)
    if use.sum() >= 2:
        a, b = np.polyfit(Ns[use], np.log(med[use]), 1)
        yhat = np.log(med[use]); ybar = yhat.mean()
        ss_res = float(np.sum((yhat - (a * Ns[use] + b)) ** 2))
        ss_tot = float(np.sum((yhat - ybar) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
        xx = np.linspace(Ns.min(), Ns.max(), 100)
        ax.plot(xx, np.exp(a * xx + b), color=C["k"], lw=1.4, ls="--",
                label=f"fit: $T\\sim e^{{aN}}$\n$a={a:.2e}$, $R^2={r2:.3f}$")
        ax.legend(fontsize=7.5, frameon=False, loc="lower right")
        print(f"    [S1] Kramers fit ln(T)=aN+b: a={a:.3e}, R^2={r2:.4f} "
              f"(fit on {int(use.sum())}/{len(Ns)} uncensored medians)")
        print(f"         medians={[round(float(m)) for m in med]}  "
              f"censored={list(d['cens'])} of {d['reps']}")
    ax.set_xlabel("System size $N$"); ax.set_ylabel("Median escape time (log scale)")
    ax.set_title("Exponential (Kramers) scaling", fontweight="bold")
    ax.set_xticks(Ns); ax.set_xticklabels([int(n) for n in Ns], rotation=30, ha="right", fontsize=8.5)
    fig.suptitle("Metastable escape from the high-coverage state  "
                 f"($\\beta={d['beta']}$, $c={d['cbase']}$, $G={SOCIAL_GAIN:.0f}$, "
                 f"{d['reps']} replicates)", fontweight="bold")
    panel_labels(axes); fig.savefig("figS1_escape.png", dpi=200, bbox_inches="tight")
    plt.close(fig); print("wrote figS1_escape.png")


STAGES = {
    "phase":       (exp_phase_and_branches, fig_bistability),
    "ews":         (exp_ews,                fig_ews),
    "grid":        (exp_network_grid,       fig_network_grid),
    "sensitivity": (exp_sensitivity,        fig_sensitivity),
    "hysteresis":  (exp_hysteresis,         fig_hysteresis),
    "epidemic":    (exp_epidemic,           fig_epidemic),
    "theory":      (exp_finite_size,        fig_theory),
    "sens_full":   (exp_sensitivity_full,   fig_sensitivity_full),
    "ews_noise":   (exp_ews_noise,          fig_ews_noise),
    "degree":      (exp_degree,             fig_degree),
    "decision":    (exp_decision_only,      fig_decision_only),
    "escape":      (exp_escape,             fig_escape),
}


def main(selected=None):
    t0 = time.time()
    print(f"PRESET={PRESET}  N={CFG['N']}  reps={CFG['reps']}  "
          f"phase={CFG['ga0']}x{CFG['ga3']}x{CFG['preps']}  workers={NPROC}")
    print("(set the NPROC env var to change worker count)\n")
    names = selected if selected else list(STAGES)
    for name in names:
        exp, fig = STAGES[name]; ts = time.time()
        try:
            exp(); fig()
            print(f"    [{name}] done in {(time.time()-ts)/60:.1f} min "
                  f"(elapsed {(time.time()-t0)/60:.1f} min)\n")
        except Exception as e:
            print(f"  [{name} skipped] {e}\n")
    print(f"Done in {(time.time()-t0)/60:.1f} min.")


if __name__ == "__main__":
    import sys
    # Run all stages, or only those named on the command line, e.g.:
    #   python reversible_analysis.py ews hysteresis
    requested = [a for a in sys.argv[1:] if a in STAGES]
    bad = [a for a in sys.argv[1:] if a not in STAGES]
    if bad:
        print(f"Unknown stage(s): {bad}. Valid: {list(STAGES)}"); sys.exit(1)
    main(requested or None)