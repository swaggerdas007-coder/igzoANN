"""Diode-connected-load ring oscillators -- 3, 7, 11 and 23 stages -- sized on
the ANN Verilog-A model (verilogA/ntft_full_cdv.va).

Inverter ("pD" in src/pseudo_cmos.py): 2T, n-only.
    ML  load    D = VDD, G = VDD, S = OUT     (diode-connected, always saturated)
    MD  driver  D = OUT, G = IN,  S = 0

Sweep: every (W/L) of the load x every (W/L) of the driver, restricted to the
19 geometries that were actually measured (data_cleaned/), so the ANN is never
asked to interpolate in W or L. 19 x 19 = 361 sizings per ring length.

Pre-screen (DC, exact): a ring can only leave its symmetric DC point if the
small-signal gain there exceeds 1 (Barkhausen: |A| >= sec(pi/N) > 1 for a
single-pole stage, and > 1 whatever the number of poles). Sizings with
|dVout/dVin| <= 1 at the trip point are therefore not simulated -- they are
logged as "gain <= 1, cannot oscillate". Every other sizing gets a full
transient for each N.

    python scripts/ring_diode_load.py            # sweep @ 3 V  (~30 min, 4 cores)
    python scripts/ring_diode_load.py --report   # tables + plots from the CSVs

Outputs in outputs/diode_ring/.
"""
import argparse
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from src import logic_sim, va_model                         # noqa: E402

VA = os.path.join(REPO, "verilogA", "ntft_full_cdv.va")
OUT = os.path.join(REPO, "outputs", "diode_ring")
os.makedirs(OUT, exist_ok=True)

NS = (3, 7, 11, 23)
VDD = 3.0
VDDS = (1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0)
# measured (W, L) in um -- the ANN's training geometries
MEAS = [(5, 5), (10, 5), (10, 10)] + [(w, l) for w in (20, 40, 80, 160)
                                      for l in (5, 10, 15, 20)]
MIN_SWING_PCT = 50.0      # "usable" ring: output swings >= half the supply


def use_cdv():
    """Point the engine at the latest .va (same weights as ntft_full.va; the
    cdv file's C*ddt(V) capacitor form is the engine's cap_mode='incremental')."""
    logic_sim._M = va_model.TFTModel(VA)


def _init_worker():
    use_cdv()


# ---------------- DC: VTC of one diode-load inverter ----------------
def dc_metrics(wl, ll, wd, ld, vdd, n=601):
    from src.pseudo_cmos import _i, _nr1d, butterfly_snm
    vin = np.linspace(0.0, vdd, n)

    def fo(o):
        i1, dg1, dd1 = _i(vdd - o, vdd - o, wl * 1e-6, ll * 1e-6)
        i2, _, dd2 = _i(vin, o, wd * 1e-6, ld * 1e-6)
        return i2 - i1, dd2 + dg1 + dd1

    o = _nr1d(fo, np.full(n, -1.0), np.full(n, 1.5 * vdd))
    g = np.gradient(o, vin)
    d = o - vin
    k = np.where(np.diff(np.sign(d)) != 0)[0]
    vm = float(np.interp(0.0, [d[k[0] + 1], d[k[0]]], [vin[k[0] + 1], vin[k[0]]]))
    il = _i(np.array([vdd - o[0], vdd - o[-1]]), np.array([vdd - o[0], vdd - o[-1]]),
            wl * 1e-6, ll * 1e-6)[0]
    return dict(voh_dc=float(o[0]), vol_dc=float(o[-1]), vm=vm,
                gain_vm=float(abs(np.interp(vm, vin, g))),
                gain_max=float(np.abs(g).max()),
                snm=float(butterfly_snm(vin, o)),
                p_static_gate=float(vdd * 0.5 * (abs(il[0]) + abs(il[1]))))


def tpd_estimate(wl, ll, wd, ld, vdd, dc):
    """Crude C*dV/I stage delay, only used to size the transient window."""
    m = logic_sim.model()
    c_in = m.op(np.array([dc["vm"]]), np.array([0.5]), wd * 1e-6, ld * 1e-6)
    c_ld = m.op(np.array([vdd - dc["vm"]]), np.array([vdd - dc["vm"]]),
                wl * 1e-6, ll * 1e-6)
    C = float(c_in["cgd"][0] + c_in["cgs"][0] + c_ld["cgs"][0]) * 1.5
    i_up = float(m.op(np.array([vdd - dc["vm"]]), np.array([vdd - dc["vm"]]),
                      wl * 1e-6, ll * 1e-6, caps=False)["id"][0])
    return C * 0.5 * (dc["voh_dc"] - dc["vol_dc"]) / max(i_up, 1e-12)


# ---------------- transient: one ring ----------------
KEEP = ["freq", "period", "swing", "swing_pct", "vmin", "vmax", "power",
        "i_supply", "e_per_transition", "tpd", "jitter", "n_periods",
        "mode_index", "oob_frac", "steps", "oscillates", "reason"]


STEPS_PER_PERIOD = 400    # backward Euler damps a ring run at ~60 steps/period:
                          # 3-stage 20/20-40/5 swings 20.1% at 57, 24.5% at 145,
                          # 26.7% at 500 (and 26.7% again at dvmax/4).


def _run(s, n, vdd, t_end, dt_max, init="alternating", auto=False):
    """auto=True stretches the window (x5, up to 4 tries) until periods appear;
    only used for pass 1, where dt_max scales with the window."""
    from src.ring import run_ring, run_ring_auto
    if auto:
        return run_ring_auto(s, "pD", n, vdd, t_end=t_end, init=init,
                             max_steps=600000)[0]
    return run_ring(s, "pD", n, vdd, t_end, dt_max=dt_max, init=init,
                    max_steps=600000)[0]


def ring_job(a):
    """Two passes. Pass 1 (window from the C*dV/I estimate) finds out whether it
    oscillates and at what period; pass 2 re-runs 12 periods at
    STEPS_PER_PERIOD, which is what is reported. A latched pass 1 is re-checked
    at 4x finer steps so numerical damping cannot fake a latch."""
    from src.pseudo_cmos import Sizing
    wl, ll, wd, ld, n, vdd, tpd0 = a
    s = Sizing(w1=wl * 1e-6, w4=wd * 1e-6, l=ld * 1e-6, l1=ll * 1e-6)
    t_end = float(np.clip(14.0 * 2 * n * tpd0, 10e-6, 5e-3))
    out = dict(w_load=wl, l_load=ll, w_drv=wd, l_drv=ld, nstage=n, vdd=vdd)
    try:
        r = _run(s, n, vdd, t_end, None, auto=True)
        if not r.get("oscillates"):
            r = _run(s, n, vdd, 2 * t_end, 2 * t_end / 8000.0)
            r["reason"] = "latched (re-checked at 4x finer step)"
        if r.get("oscillates"):
            T = r["period"]
            init = "alternating"
            r2 = _run(s, n, vdd, 12.0 * T, T / STEPS_PER_PERIOD)
            if r2.get("oscillates") and r2.get("mode_index", 1) > 1.5:
                init = "perturb"
                r2 = _run(s, n, vdd, 12.0 * T * r2["mode_index"],
                          T * r2["mode_index"] / STEPS_PER_PERIOD, init="perturb")
            if r2.get("oscillates"):
                r = r2
                r["reason"] = f"pass 2 ({init})"
            else:
                r["reason"] = "pass 1 only (pass 2 lost it)"
    except Exception as e:                                 # pragma: no cover
        r = dict(oscillates=False, reason=f"{type(e).__name__}: {e}")
    out.update({k: r.get(k, np.nan) for k in KEEP})
    out["t_end"] = r.get("t_end", np.nan)
    return out


def check_builder():
    """The load must get l_load and the driver l_drv (pD uses s.l1 / s.l)."""
    from src.logic_sim import Net
    from src.pseudo_cmos import Sizing, add_inverter
    net = Net()
    add_inverter(net, "", Sizing(w1=20e-6, w4=80e-6, l=10e-6, l1=20e-6),
                 "in", "out", kind="pD")
    (_, d1, g1, s1, w1, l1), (_, d2, g2, s2, w2, l2) = net.dev
    vdd, o, i = net._idx["vdd"], net._idx["out"], net._idx["in"]
    assert (d1, g1, s1, w1, l1) == (vdd, vdd, o, 20e-6, 20e-6), net.dev
    assert (d2, g2, s2, w2, l2) == (o, i, 0, 80e-6, 10e-6), net.dev


def sweep():
    use_cdv()
    check_builder()

    rows = []
    for wl, ll in MEAS:
        for wd, ld in MEAS:
            d = dc_metrics(wl, ll, wd, ld, VDD)
            d.update(w_load=wl, l_load=ll, w_drv=wd, l_drv=ld,
                     tpd_est=tpd_estimate(wl, ll, wd, ld, VDD, d))
            rows.append(d)
    dc = pd.DataFrame(rows)
    dc.to_csv(os.path.join(OUT, "dc_screen_3V.csv"), index=False)
    cand = dc[dc.gain_vm > 1.0]
    print(f"DC screen: {len(dc)} sizings, {len(cand)} with |A(VM)| > 1 "
          f"go to transient x {len(NS)} ring lengths")

    jobs = [(r.w_load, r.l_load, r.w_drv, r.l_drv, n, VDD, r.tpd_est)
            for r in cand.itertuples() for n in NS]
    # longest first, for load balance
    jobs.sort(key=lambda j: -j[4] * j[6])
    res = []
    with Pool(os.cpu_count(), initializer=_init_worker) as pool:
        for k, r in enumerate(pool.imap_unordered(ring_job, jobs, chunksize=1)):
            res.append(r)
            if k % 40 == 0:
                print(f"  {k + 1}/{len(jobs)}", flush=True)
                pd.DataFrame(res).to_csv(os.path.join(OUT, "ring_sweep_3V.partial.csv"),
                                         index=False)
    tr = pd.DataFrame(res)
    full = tr.merge(dc, on=["w_load", "l_load", "w_drv", "l_drv"], how="left")
    full.to_csv(os.path.join(OUT, "ring_sweep_3V.csv"), index=False)
    os.remove(os.path.join(OUT, "ring_sweep_3V.partial.csv"))
    print("wrote ring_sweep_3V.csv")



# =====================================================================
#                       selection + follow-up runs
# =====================================================================
def geom(w, l):
    return f"{w:g}/{l:g}"


def tag(r):
    return f"load {geom(r.w_load, r.l_load)} · driver {geom(r.w_drv, r.l_drv)}"


FOM_TIE = 0.03            # FOMs within 3% of the top are a tie


def pick_best(df):
    """The selection rule, applied per ring length:

    1. it must oscillate in its fundamental mode (mode index within 0.2 of 1);
    2. rank on FOM = f * (swing/VDD)^2 -- speed, with lost swing penalised
       quadratically (the swing is both the noise margin and the drive the next
       stage / an output buffer sees);
    3. everything within FOM_TIE of the top FOM is a tie, broken by the LOWEST
       power. A ring scaled up 2x in every width runs at the same f for 2x the
       power, so without this a bigger copy of the same design could win on a
       0.01% frequency difference (it did, under a max-f rule: N = 11
       20/5-80/5 vs 10/5-40/5, 92.55 vs 92.54 kHz, 58% vs 68% swing).

    Why not "max f subject to swing >= X%": the winner then always sits right
    on the threshold (N = 23 picked a 51%-swing ring with loop gain 1.19), and
    the answer flips with X. The FOM answer agrees with f*s^3 and f*s^2/P for
    N = 7, 11 and 23 (scripts/ring_diode_load.py --rules prints the table).
    """
    best = {}
    for n, g in df[df.oscillates == True].groupby("nstage"):   # noqa: E712
        g = g[(g.mode_index - 1).abs() < 0.2].copy()
        g["fom"] = g.freq * (g.swing_pct / 100.0) ** 2
        tied = g[g.fom >= (1 - FOM_TIE) * g.fom.max()]
        r = tied.sort_values("power").iloc[0].copy()
        top = g.sort_values("fom", ascending=False)
        r["n_tied"] = len(tied)
        r["n_osc"] = len(g)
        r["n_usable"] = int((g.swing_pct >= MIN_SWING_PCT).sum())
        r["fallback"] = bool(r.swing_pct < MIN_SWING_PCT)
        r["runner_up"] = next((tag(x) for x in top.itertuples()
                               if (x.w_load, x.l_load, x.w_drv, x.l_drv)
                               != (r.w_load, r.l_load, r.w_drv, r.l_drv)), "")
        best[int(n)] = r
    return best


def rules_table(df):
    """Winner under several alternative rules, to show the choice is robust."""
    o = df[(df.oscillates == True) & ((df.mode_index - 1).abs() < .2)].copy()  # noqa: E712
    s = o.swing_pct / 100
    rules = {"max f, swing>=50%": np.where(s >= .5, o.freq, -1),
             "max f, swing>=60%": np.where(s >= .6, o.freq, -1),
             "f*s": o.freq * s, "f*s^2": o.freq * s ** 2, "f*s^3": o.freq * s ** 3,
             "f*s^2/P": o.freq * s ** 2 / o.power}
    rows = []
    for n, g in o.groupby("nstage"):
        d = {"N": n}
        for k, v in rules.items():
            v = pd.Series(np.asarray(v), index=o.index)[g.index]
            d[k] = tag(g.loc[v.idxmax()]) if v.max() > 0 else "none"
        rows.append(d)
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(OUT, "rule_robustness.csv"), index=False)
    return t


def followup():
    """VDD sweep and a time-step check on the four winners."""
    use_cdv()
    df = pd.read_csv(os.path.join(OUT, "ring_sweep_3V.csv"))
    best = pick_best(df)
    jobs = []
    for n, r in best.items():
        for v in VDDS:
            dc = dc_metrics(r.w_load, r.l_load, r.w_drv, r.l_drv, v)
            jobs.append((r.w_load, r.l_load, r.w_drv, r.l_drv, n, v,
                         tpd_estimate(r.w_load, r.l_load, r.w_drv, r.l_drv, v, dc)))
    with Pool(os.cpu_count(), initializer=_init_worker) as pool:
        res = pool.map(ring_job, jobs, chunksize=1)
    pd.DataFrame(res).to_csv(os.path.join(OUT, "best_vdd_sweep.csv"), index=False)

    # time-step convergence: winners again at 2x STEPS_PER_PERIOD
    global STEPS_PER_PERIOD
    STEPS_PER_PERIOD *= 2
    jobs = [(r.w_load, r.l_load, r.w_drv, r.l_drv, n, VDD,
             r.tpd_est) for n, r in best.items()]
    with Pool(os.cpu_count(), initializer=_init_worker) as pool:
        res = pool.map(ring_job, jobs, chunksize=1)
    STEPS_PER_PERIOD //= 2
    rows = []
    for n, a in zip(best, res):
        b = best[n]
        rows.append(dict(nstage=n, freq_400=b.freq, freq_800=a["freq"],
                         swing_400=b.swing_pct, swing_800=a["swing_pct"],
                         power_400=b.power, power_800=a["power"],
                         dfreq_pct=100 * (a["freq"] / b.freq - 1),
                         dswing_pts=a["swing_pct"] - b.swing_pct))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "timestep_check.csv"), index=False)
    print(pd.DataFrame(rows).to_string())


def winner_waveforms(best):
    from src.pseudo_cmos import Sizing
    from src.ring import run_ring
    use_cdv()
    w = {}
    for n, r in best.items():
        s = Sizing(w1=r.w_load * 1e-6, w4=r.w_drv * 1e-6, l=r.l_drv * 1e-6,
                   l1=r.l_load * 1e-6)
        T = r.period
        res, (t, V, net, outs, _) = run_ring(s, "pD", n, VDD, 12 * T,
                                             dt_max=T / STEPS_PER_PERIOD,
                                             max_steps=600000)
        m = t >= t[-1] - 2.5 * T
        w[n] = (t[m] - t[m][0], V[m][:, [net._idx[o] for o in outs]])
    np.savez(os.path.join(OUT, "best_waveforms.npz"),
             **{f"t{n}": v[0] for n, v in w.items()},
             **{f"v{n}": v[1] for n, v in w.items()})
    return w


# =====================================================================
#                               plots
# =====================================================================
# dataviz reference palette: categorical slots 1-4 in fixed order (validated,
# light surface: all checks pass; the contrast WARN on slots 2-4 is relieved by
# direct labels on every series and the tables in the README). Sequential
# magnitude uses the one-hue blue ramp 100 -> 700.
COL = {3: "#257de0", 7: "#f47230", 11: "#00b894", 23: "#f2a600"}
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
SURF, INK, INK2, GRID, MUTE = "#ffffff", "#191919", "#666666", "#e3e3e0", "#efefef"


def _style(ax, xl="", yl="", title=""):
    ax.set_facecolor(SURF)
    ax.set_xlabel(xl, color=INK2, fontsize=9)
    ax.set_ylabel(yl, color=INK2, fontsize=9)
    if title:
        ax.set_title(title, color=INK, fontsize=10.5, loc="left", pad=8)
    ax.grid(True, color=GRID, lw=.7)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#c9c9c4")
    ax.tick_params(colors=INK2, labelsize=8.5, length=3)


def _plainlog(ax):
    from matplotlib.ticker import FuncFormatter
    fm = FuncFormatter(lambda v, _: f"{v:g}")
    ax.yaxis.set_major_formatter(fm)
    ax.yaxis.set_minor_formatter(FuncFormatter(
        lambda v, _: f"{v:g}" if f"{v:g}"[0] in "2357" else ""))


def _fig(*a, **k):
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    f, ax = plt.subplots(*a, **k)
    f.patch.set_facecolor(SURF)
    return f, ax


def _save(f, name):
    f.savefig(os.path.join(OUT, name), dpi=170, facecolor=SURF, bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(f)
    print("wrote", name)


def fig_maps(df, dc, best):
    """Frequency over the full 19 x 19 sizing grid, one panel per ring length."""
    from matplotlib.colors import BoundaryNorm, ListedColormap, LogNorm
    from matplotlib.patches import Rectangle
    geoms = [geom(w, l) for w, l in MEAS]
    gi = {g: i for i, g in enumerate(geoms)}
    use = df[(df.oscillates == True) & ((df.mode_index - 1).abs() < .2)].copy()  # noqa: E712
    use["fom"] = use.freq * (use.swing_pct / 100) ** 2
    fmin, fmax = use.fom.min(), use.fom.max()
    cmap = ListedColormap(SEQ)
    edges = np.geomspace(fmin * 0.999, fmax * 1.001, len(SEQ) + 1)
    norm = BoundaryNorm(edges, cmap.N)
    f, axs = _fig(2, 2, figsize=(15.5, 15))
    f.subplots_adjust(left=.07, right=.88, top=.91, bottom=.12, hspace=.36, wspace=.26)
    for ax, n in zip(axs.flat, NS):
        A = np.full((19, 19), np.nan)
        state = np.zeros((19, 19), dtype=int)      # 0 no-gain, 1 latched, 3 oscillates
        for r in dc.itertuples():
            state[gi[geom(r.w_load, r.l_load)], gi[geom(r.w_drv, r.l_drv)]] = 0
        for r in df[df.nstage == n].itertuples():
            i, j = gi[geom(r.w_load, r.l_load)], gi[geom(r.w_drv, r.l_drv)]
            if r.oscillates == True and (abs(r.mode_index - 1) < .2):   # noqa: E712
                A[i, j] = r.freq * (r.swing_pct / 100) ** 2
                state[i, j] = 3
            else:
                state[i, j] = 1
        ax.set_facecolor(SURF)
        for i in range(19):
            for j in range(19):
                kw = dict(lw=0)
                if state[i, j] == 3:
                    c = cmap(norm(A[i, j]))
                elif state[i, j] == 2:
                    c = "#d9d9d6"
                elif state[i, j] == 1:
                    c = MUTE
                else:
                    c = SURF
                    kw = dict(lw=0, hatch="////", edgecolor="#dedede")
                ax.add_patch(Rectangle((j, i), .92, .92, facecolor=c, **kw))
        b = best.get(n)
        if b is not None:
            i, j = gi[geom(b.w_load, b.l_load)], gi[geom(b.w_drv, b.l_drv)]
            ax.add_patch(Rectangle((j - .12, i - .12), 1.16, 1.16, fill=False,
                                   lw=2.2, edgecolor=INK))
        ax.set_xlim(-.3, 19.2)
        ax.set_ylim(19.2, -.3)
        ax.set_xticks(np.arange(19) + .46)
        ax.set_xticklabels(geoms, rotation=90, fontsize=7.5, color=INK2)
        ax.set_yticks(np.arange(19) + .46)
        ax.set_yticklabels(geoms, fontsize=7.5, color=INK2)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.tick_params(length=0)
        ax.set_xlabel("driver W/L [um/um]", color=INK2, fontsize=9)
        ax.set_ylabel("diode load W/L [um/um]", color=INK2, fontsize=9)
        nu = int(np.isfinite(A).sum())
        ax.set_title(f"N = {n}  ·  {nu} of 361 sizings oscillate\nbest: "
                     + (f"{tag(b)}  →  {b.freq/1e3:.1f} kHz, {b.swing_pct:.0f}% swing"
                        if b is not None else "none (no sizing oscillates)"),
                     color=INK, fontsize=10.5, loc="left", pad=8)
    sm = __import__("matplotlib.cm", fromlist=["ScalarMappable"]).ScalarMappable(norm=norm, cmap=cmap)
    cb = f.colorbar(sm, cax=f.add_axes([.905, .35, .013, .35]))
    cb.set_label("FOM = f · (swing / VDD)²", color=INK2)
    cb.set_ticks(edges)
    cb.ax.set_yticklabels([f"{e/1e3:.2g} kHz" for e in edges], fontsize=8, color=INK2)
    cb.outline.set_visible(False)
    from matplotlib.patches import Patch
    f.legend(handles=[Patch(facecolor=MUTE, label="latched (no oscillation)"),
                      Patch(facecolor=SURF, hatch="////", edgecolor="#bdbdbd",
                            label="|A(VM)| <= 1 at DC: cannot oscillate, not simulated"),
                      Patch(facecolor=SURF, edgecolor=INK, lw=2, label="best sizing (rule in README)")],
             loc="lower center", ncol=4, frameon=False, fontsize=9,
             bbox_to_anchor=(.47, .02))
    f.suptitle(f"Diode-load ring oscillators at VDD = {VDD:g} V — every measured W/L of load × driver",
               x=.07, ha="left", fontsize=13, color=INK, y=.975)
    _save(f, "sizing_maps.png")


def fig_tradeoff(df, best):
    f, axs = _fig(1, 4, figsize=(17, 4.6), sharey=True)
    o = df[(df.oscillates == True) & ((df.mode_index - 1).abs() < .2)]   # noqa: E712
    for ax, n in zip(axs, NS):
        g = o[o.nstage == n]
        _style(ax, "swing [% of VDD]", "frequency [kHz]" if n == 3 else "", f"N = {n}")
        ax.axvspan(0, MIN_SWING_PCT, color="#f4f4f2", zorder=0)
        b = best.get(n)
        if b is not None:      # iso-FOM curve through the winner: f = FOM / s^2
            ss = np.linspace(max(b.swing_pct * .55, 5), 100, 200)
            ax.plot(ss, b.fom / (ss / 100) ** 2 / 1e3, color=INK2, lw=1,
                    ls=(0, (4, 3)), zorder=1)
        ax.scatter(g.swing_pct, g.freq / 1e3, s=26, color=COL[n], alpha=.55,
                   edgecolor=SURF, lw=.8, zorder=2)
        b = best.get(n)
        if b is not None:
            ax.scatter([b.swing_pct], [b.freq / 1e3], s=120, facecolor=COL[n],
                       edgecolor=INK, lw=1.6, zorder=4)
            ax.annotate(f"best\n{geom(b.w_load, b.l_load)} load\n{geom(b.w_drv, b.l_drv)} driver\n"
                        f"{b.freq/1e3:.1f} kHz, {b.swing_pct:.1f}%",
                        (b.swing_pct, b.freq / 1e3), xytext=(10, -8),
                        textcoords="offset points", fontsize=8, color=INK, va="top",
                        bbox=dict(fc=SURF, ec="none", alpha=.85, pad=1.5), zorder=5)
        ax.set_yscale("log")
        ax.set_ylim(1.5, 600)
        _plainlog(ax)
        ax.set_xlim(0, 100)
        ax.text(MIN_SWING_PCT / 2, .97, "swing\n< 50% VDD", transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=7.5, color=INK2)
        ax.text(.98, .03, f"{len(g)} oscillating sizings", transform=ax.transAxes,
                ha="right", fontsize=8, color=INK2)
    f.suptitle("Speed vs swing for every oscillating sizing (VDD = 3 V)  ·  dashed: "
               "constant FOM = f·(swing/VDD)² through the winner", x=.06, ha="left",
               fontsize=12.5, color=INK, y=1.02)
    _save(f, "speed_vs_swing.png")


def fig_waveforms(w, best):
    f, axs = _fig(4, 1, figsize=(11, 10))
    for ax, n in zip(axs, NS):
        t, V = w[n]
        b = best[n]
        tu = t * 1e6
        for k in range(1, V.shape[1]):
            ax.plot(tu, V[:, k], color=COL[n], lw=.8, alpha=.18, zorder=1)
        ax.plot(tu, V[:, 0], color=COL[n], lw=2.2, zorder=3)
        ax.axhline(VDD, color=INK2, ls=(0, (4, 3)), lw=.9)
        _style(ax, "time [us]" if n == NS[-1] else "", "V",
               f"N = {n}   ·   {tag(b)}   ·   {b.freq/1e3:.1f} kHz   ·   swing {b.swing_pct:.1f}% "
               f"({b.vmin:.2f}–{b.vmax:.2f} V)   ·   {b.tpd*1e9:.0f} ns/stage")
        ax.set_ylim(-.15, VDD + .35)
        ax.set_xlim(0, tu[-1])
        ax.text(tu[-1], VDD, " VDD", color=INK2, fontsize=8, va="center")
        if n == NS[0]:
            ax.text(.005, .72, "stage-1 output (bold) · other stages (faint)",
                    transform=ax.transAxes, fontsize=8, color=INK2)
    f.suptitle("Best sizing per ring length — steady-state waveforms at VDD = 3 V",
               x=.06, ha="left", fontsize=12.5, color=INK, y=1.0)
    f.tight_layout()
    _save(f, "best_waveforms.png")


def _endlabel(ax, x, y, s):
    ax.annotate(s, (x, y), xytext=(5, 0), textcoords="offset points", fontsize=8.5,
                color=INK, va="center")


def _spread_labels(f, ax, ends, gap=16):
    """Direct end-labels 'N=..', nudged apart in display space."""
    f.canvas.draw()
    T, Ti = ax.transData, ax.transData.inverted()
    pts = sorted([(T.transform((x, y))[1], x, y, n) for x, y, n in ends])
    last = -1e9
    for py, x, y, n in pts:
        py = max(py, last + gap)
        last = py
        yy = Ti.transform((T.transform((x, y))[0], py))[1]
        _endlabel(ax, x, yy, f"N={n}")


def fig_vdd(vs):
    f, axs = _fig(1, 4, figsize=(18, 4.6))
    specs = [("freq", 1e-3, "frequency [kHz]", True), ("swing_pct", 1, "swing [% of VDD]", False),
             ("power", 1e6, "ring power [uW]", True), ("e_per_transition", 1e12,
                                                       "energy / transition [pJ]", True)]
    for ax, (k, sc, yl, lg) in zip(axs, specs):
        _style(ax, "VDD [V]", yl)
        ends = []
        for n in NS:
            g = vs[(vs.nstage == n) & (vs.oscillates == True)].sort_values("vdd")   # noqa: E712
            if g.empty:
                continue
            ax.plot(g.vdd, g[k] * sc, "-o", color=COL[n], lw=2, ms=6,
                    markeredgecolor=SURF, markeredgewidth=1.5)
            ends.append((g.vdd.iloc[-1], g[k].iloc[-1] * sc, n))
        if lg:
            ax.set_yscale("log")
            _plainlog(ax)
        if k == "swing_pct":
            ax.axhline(MIN_SWING_PCT, color=INK2, ls=(0, (4, 3)), lw=.9)
            ax.set_ylim(0, 100)
        ax.set_xlim(.8, 5.6)
        _spread_labels(f, ax, ends)
    f.suptitle("Supply sweep of the four best sizings (each N at its own best W/L)",
               x=.05, ha="left", fontsize=12.5, color=INK, y=1.02)
    _save(f, "best_vdd_sweep.png")


def fig_summary(best):
    f, axs = _fig(1, 4, figsize=(17, 3.9))
    specs = [("freq", 1e-3, "frequency [kHz]", "{:.1f}"), ("swing_pct", 1, "swing [% of VDD]", "{:.1f}%"),
             ("power", 1e6, "ring power [uW]", "{:.0f}"),
             ("e_per_transition", 1e12, "energy / transition [pJ]", "{:.1f}")]
    ns = [n for n in NS if n in best]
    for ax, (k, sc, ttl, fm) in zip(axs, specs):
        _style(ax, "", "", ttl)
        vals = [best[n][k] * sc for n in ns]
        ax.bar(range(len(ns)), vals, color=[COL[n] for n in ns], width=.62,
               edgecolor=SURF, lw=2)
        for i, v in enumerate(vals):
            ax.text(i, v, fm.format(v), ha="center", va="bottom", fontsize=8.5, color=INK)
        ax.set_xticks(range(len(ns)))
        ax.set_xticklabels([f"N={n}" for n in ns], color=INK2)
        ax.grid(axis="x", visible=False)
        ax.set_ylim(0, max(vals) * 1.15)
    f.suptitle("Best sizing per ring length at VDD = 3 V — headline numbers",
               x=.05, ha="left", fontsize=12.5, color=INK, y=1.04)
    _save(f, "best_summary.png")


def fig_trends(df):
    """Which knobs matter: best FOM vs load L / driver L, and swing vs ratio."""
    u = df[(df.oscillates == True) & ((df.mode_index - 1).abs() < .2)].copy()  # noqa: E712
    u["fom"] = u.freq * (u.swing_pct / 100) ** 2
    f, axs = _fig(1, 3, figsize=(16, 4.4))
    for ax, key, xl in ((axs[0], "l_load", "diode-load L [um]"),
                        (axs[1], "l_drv", "driver L [um]")):
        _style(ax, xl, "best FOM = f·(swing/VDD)² [kHz]")
        ends = []
        for n in NS:
            g = u[u.nstage == n].groupby(key).fom.max()
            if g.empty:
                continue
            ax.plot(g.index, g.values / 1e3, "-o", color=COL[n], lw=2, ms=6,
                    markeredgecolor=SURF, markeredgewidth=1.5)
            ends.append((g.index[-1], g.values[-1] / 1e3, n))
        ax.set_yscale("log")
        _plainlog(ax)
        ax.set_xticks([5, 10, 15, 20])
        ax.set_xlim(4, 22.5)
        _spread_labels(f, ax, ends)
    ax = axs[2]
    _style(ax, "β = (W/L)driver / (W/L)load", "swing [% of VDD]")
    for n in NS:
        g = u[u.nstage == n]
        beta = (g.w_drv / g.l_drv) / (g.w_load / g.l_load)
        ax.scatter(beta, g.swing_pct, s=18, color=COL[n], alpha=.6, edgecolor=SURF, lw=.6,
                   label=f"N={n}")
    ax.set_xscale("log")
    from matplotlib.ticker import FuncFormatter
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.axhline(MIN_SWING_PCT, color=INK2, ls=(0, (4, 3)), lw=.9)
    ax.legend(frameon=False, fontsize=8.5, labelcolor=INK)
    f.suptitle("Design trends at VDD = 3 V", x=.05, ha="left", fontsize=12.5, color=INK, y=1.02)
    _save(f, "design_trends.png")


def report():
    df = pd.read_csv(os.path.join(OUT, "ring_sweep_3V.csv"))
    dc = pd.read_csv(os.path.join(OUT, "dc_screen_3V.csv"))
    best = pick_best(df)
    rows = []
    for n, b in best.items():
        rows.append(dict(N=n, load_W_um=b.w_load, load_L_um=b.l_load,
                         load_WL=b.w_load / b.l_load, driver_W_um=b.w_drv,
                         driver_L_um=b.l_drv, driver_WL=b.w_drv / b.l_drv,
                         beta=(b.w_drv / b.l_drv) / (b.w_load / b.l_load),
                         freq_kHz=b.freq / 1e3, swing_pct=b.swing_pct, vmin=b.vmin,
                         vmax=b.vmax, tpd_ns=b.tpd * 1e9, power_uW=b.power * 1e6,
                         e_per_transition_pJ=b.e_per_transition * 1e12,
                         gain_vm=b.gain_vm, n_oscillating=b.n_osc, n_usable=b.n_usable,
                         fom_kHz=b.fom / 1e3, n_tied=b.n_tied, runner_up=b.runner_up,
                         below_50pct_swing=b.fallback, oob_frac=b.oob_frac))
    tb = pd.DataFrame(rows)
    tb.to_csv(os.path.join(OUT, "best_sizing.csv"), index=False)
    print(tb.to_string())
    print(rules_table(df).to_string())
    # top 5 per N for the README
    o = df[(df.oscillates == True) & ((df.mode_index - 1).abs() < .2)].copy()  # noqa: E712
    o["fom"] = o.freq * (o.swing_pct / 100) ** 2
    top = (o.sort_values("fom", ascending=False).groupby("nstage").head(8)
           .sort_values(["nstage", "fom"], ascending=[True, False]))
    top[["nstage", "w_load", "l_load", "w_drv", "l_drv", "fom", "freq", "swing_pct",
         "power", "e_per_transition", "gain_vm"]].to_csv(
        os.path.join(OUT, "top8_per_N.csv"), index=False)
    fig_maps(df, dc, best)
    fig_tradeoff(df, best)
    fig_summary(best)
    fig_trends(df)
    vp = os.path.join(OUT, "best_vdd_sweep.csv")
    if os.path.exists(vp):
        fig_vdd(pd.read_csv(vp))
    w = winner_waveforms(best)
    fig_waveforms(w, best)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--followup", action="store_true")
    ap.add_argument("--rules", action="store_true")
    a = ap.parse_args()
    if a.rules:
        print(rules_table(pd.read_csv(os.path.join(OUT, "ring_sweep_3V.csv"))).to_string())
    elif a.followup:
        followup()
    elif a.report:
        report()
    else:
        sweep()
