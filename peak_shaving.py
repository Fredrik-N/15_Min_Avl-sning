"""
peak_shaving.py -- peak shaving against a scenario DSO load with SE4's shape
(task_peak_shaving_se4.md; FlexAbility method, Power Circle 2025).
Builds on the v3 run and se4_value.py; se4_value/ is kept as it is and becomes
an upper bound.

se4_value.py takes the pool's level in the month's 10 highest SE4 hours and
assumes the subscription can be lowered by all of it. It ignores that every
hour that exceeds the new, lower level must also be shaved. The deeper the cut,
the more hours must be covered, and that is what limits the reduction.

We have no load curve for Öresundskraft, so the load here is a SCENARIO LOAD:
SE4's hourly shape scaled to a peak of P_PEAK_MW. It is not Öresundskraft's
real load. SE4 gives the timing and how peaky the top of the month is.

  load_h  = SE4_h * P_PEAK_MW / max over the year of SE4_h      (kW)
  S_m     = max of load_h in month m                             (subscription)
  flex_h  = the pool's flexibility above base in hour h, f = 1 (RQ1's hourly
            series, not a percentile); f * flex_h is delivered
  T       = S_m - dP                                              (new limit)
  dP is FEASIBLE if in every hour of the month with load_h > T
            f * flex_h >= load_h - T
  dP_m    = the largest feasible dP (1 kW steps; bisection, checked against the
            closed form dP = min_h( f*flex_h + S_m - load_h ), floored to 1 kW)
  With rebound: after each shaved run of hours, E_run*(1+ALPHA) must be
  recovered in the following hours (at most MAX_RECOVERY_H of them), each taking
  at most min(T - load_h, P99 of the pool's load in the month - pool_load_h),
  floored at 0. Not recovered in time -> dP is not feasible. Each run is
  evaluated on its own. Hours with no pool load value give no room.
  V_m     = P_SUB * dP_m                                          (SEK, gross)
  E_m     = sum over shaved hours of (load_h - T)                 (kWh)
  C_m(c)  = E_m * c / 1000,  N_m(c) = V_m - C_m(c),  c = 3 300 and 10 000 SEK/MWh

Hours with no pool value in RQ1's series count as flex = 0 (cautious).

Run from the folder where subscription_value.py was run, after that run (and
after se4_value.py, which is read only for the upper-bound dot):

    python peak_shaving.py

Outputs in subscription_value_out/v3/peak_shaving/:
  peak_shaving_table.tex, peak_shaving_monthly.csv, sensitivity_peak_shaving.csv,
  fig_peak_shaving_example.pdf/.png, fig_peak_shaving_value.pdf/.png, header.txt
Exit code 1 if any check FAILED. Deterministic. The config is Fredrik's choice
-- do not tune it to the result.
"""
import copy
import datetime as dt
import os
import sys

import numpy as np
import pandas as pd

import se4_superposition as S
import se4_value as E
import subscription_value as sv

# ======================================================================
# CONFIG (this task; everything else comes from subscription_value.py)
# ======================================================================
P_PEAK_MW = 100.0                # scenario load: SE4's shape scaled to this peak (main case)
P_PEAK_SENS = [50.0, 100.0, 200.0]
F_MAIN = 1.0                     # main case f
F_HALF = 0.5                     # shown beside it (None = main case only)
C_LIST = [3300, 10000]           # SEK per MWh delivered
ALPHA = sv.ALPHA                 # extra energy to cool back down (v3: 0.10)
MAX_RECOVERY_H = sv.MAX_RECOVERY_H   # v3: 6
HEADROOM_PCT = sv.HEADROOM_PCT   # v3: 99 -> P99 of the pool's load in the month
TOP_N_UPPER = E.TOP_N            # the se4_value upper bound (top-N hours)
CONST_FLEX_TEST_KW = 500.0       # check: constant flex X in every hour gives dP = X
EXAMPLE_DAYS = 7                 # length of the window in the example figure
OUT_DIR = os.path.join(sv.OUTPUT_DIR, "peak_shaving")
# ======================================================================

MONTHS = sv.MONTHS
SUMMER = {"Jun", "Jul", "Aug"}
TOL = 1e-6


# ---------------------------------------------------------------- data
class Ctx:
    """Hourly arrays on the pool clock for one scenario load."""
    pass


def make_ctx(se4c, flex_s, pool_load, p_peak_mw):
    c = Ctx()
    idx = se4c.index
    c.index = idx
    se = se4c["se4_MW"].astype(float)
    c.load = (se / se.max() * (p_peak_mw * 1000.0)).to_numpy()          # kW; the maximum is exactly P_PEAK*1000
    f1 = flex_s.reindex(idx)
    c.flex_missing = f1.isna().to_numpy()
    c.flex = f1.fillna(0.0).clip(lower=0).to_numpy()                    # kW above base at f = 1
    pl = pool_load.reindex(idx) if pool_load is not None else pd.Series(np.nan, index=idx)
    c.pool_load = pl.to_numpy(dtype=float)
    c.pmax = ({m: v for m, v in pool_load.groupby(pool_load.index.month).quantile(HEADROOM_PCT / 100).items()}
              if pool_load is not None else {})
    c.month = idx.month.to_numpy()
    c.th = idx.values.astype("datetime64[h]").astype("int64")
    c.pos = {h: i for i, h in enumerate(c.th)}
    c.ids = {m: np.where((c.month == m) & np.isfinite(c.load))[0] for m in range(1, 13)}
    c.p_peak_mw = p_peak_mw
    return c


def runs(c, sp):
    """Split the sorted positions sp into runs of consecutive hours."""
    if len(sp) == 0:
        return []
    cut = np.where(np.diff(c.th[sp]) != 1)[0] + 1
    return np.split(sp, cut)


def shaved(c, m, Sm, dP):
    ids = c.ids[m]
    T = Sm - dP
    sp = ids[c.load[ids] > T + 1e-9]
    return T, sp


def feasible(c, m, Sm, dP, f, rb):
    T, sp = shaved(c, m, Sm, dP)
    if len(sp) == 0:
        return True
    ex = c.load[sp] - T
    if np.any(f * c.flex[sp] < ex - TOL):
        return False
    if not rb:
        return True
    pmax = c.pmax.get(m, np.nan)
    for r in runs(c, sp):
        need = float((c.load[r] - T).sum()) * (1 + ALPHA)
        end = c.th[r[-1]]
        tol = 1e-9 * max(need, 1.0)
        for k in range(1, MAX_RECOVERY_H + 1):
            if need <= tol:
                break
            p = c.pos.get(end + k)
            if p is None or not np.isfinite(c.load[p]) or not np.isfinite(c.pool_load[p]) or not np.isfinite(pmax):
                continue                                           # no data: no room in this hour
            room = max(0.0, min(T - c.load[p], pmax - c.pool_load[p]))
            need -= min(need, room)
        if need > tol:
            return False
    return True


def stats(c, m, Sm, dP):
    """Hours, energy, longest run and the shaved hours for the limit Sm - dP."""
    T, sp = shaved(c, m, Sm, dP)
    rs = runs(c, sp)
    return dict(T=T, n=len(sp), E=float((c.load[sp] - T).sum()) if len(sp) else 0.0,
                run=max((len(r) for r in rs), default=0), hours=[c.index[p] for p in sp], pos=sp)


def solve_month(c, m, f, rebound=True):
    ids = c.ids[m]
    if len(ids) == 0:
        return None
    Sm = float(c.load[ids].max())
    gap = f * c.flex[ids] + Sm - c.load[ids]
    k = int(np.argmin(gap))
    closed = int(np.floor(gap[k] + TOL))
    lo, hi = 0, int(np.floor(f * c.flex[ids].max())) + 1                   # hi is infeasible: the peak hour cannot give more
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if feasible(c, m, Sm, mid, f, False):
            lo = mid
        else:
            hi = mid
    dP = lo
    dP_rb = dP
    if rebound:
        while dP_rb > 0 and not feasible(c, m, Sm, dP_rb, f, True):
            dP_rb -= 1
    return dict(m=m, S=Sm, dP=dP, closed=closed, dP_rb=dP_rb, bind=ids[k], f=f)


def month_row(c, r, f):
    """Everything reported for one month (f, no rebound and with rebound)."""
    m, Sm = r["m"], r["S"]
    st, sr = stats(c, m, Sm, r["dP"]), stats(c, m, Sm, r["dP_rb"])
    b = r["bind"]
    row = dict(month=MONTHS[m - 1], month_no=m, S_m_kW=Sm, T_kW=st["T"], dP_kW=r["dP"], dP_rb_kW=r["dP_rb"],
               hours_shaved=st["n"], longest_run_h=st["run"], energy_kWh=st["E"],
               hours_shaved_rb=sr["n"], longest_run_rb_h=sr["run"], energy_rb_kWh=sr["E"],
               V_SEK=sv.P_SUB * r["dP"], V_rb_SEK=sv.P_SUB * r["dP_rb"],
               binding_date=c.index[b].strftime("%Y-%m-%d"), binding_hour=int(c.index[b].hour),
               binding_flex_kW=float(c.flex[b]), binding_load_kW=float(c.load[b]),
               shaved_hours=" ".join(h.strftime("%m-%d %H") for h in st["hours"]))
    for cc in C_LIST:
        row[f"net_{cc}_SEK"] = row["V_SEK"] - row["energy_kWh"] * cc / 1000
        row[f"net_rb_{cc}_SEK"] = row["V_rb_SEK"] - row["energy_rb_kWh"] * cc / 1000
    return row


def year_totals(d, rb=False):
    s = "_rb" if rb else ""
    out = dict(dP_mean_kW=d["dP_rb_kW" if rb else "dP_kW"].mean(), V_SEK=d[f"V{s}_SEK"].sum(),
               hours_shaved=int(d[f"hours_shaved{s}"].sum()), longest_run_h=int(d[f"longest_run{s}_h"].max()),
               energy_kWh=d[f"energy{s}_kWh"].sum())
    for cc in C_LIST:
        out[f"net_{cc}_SEK"] = d[f"net{s}_{cc}_SEK"].sum()
    return out


def run_case(c, f):
    """12 monthly rows for one scenario load and f."""
    rows, sol = [], {}
    for m in range(1, 13):
        r = solve_month(c, m, f)
        if r is None:
            continue
        sol[m] = r
        rows.append(month_row(c, r, f))
    return pd.DataFrame(rows), sol


# ---------------------------------------------------------------- outputs
def fmt(x, d=0):
    if pd.isna(x):
        return "--"
    s = f"{abs(x):,.{d}f}".replace(",", r"\,")
    return f"$-${s}" if x < 0 and round(abs(x), d) != 0 else s


def tex_table(path, d1, y1, y1rb, dh, yh, yhrb, n_sites):
    nets = [f"net_{cc}_SEK" for cc in C_LIST]
    body = []
    for r in d1.itertuples():
        mo = r.month + ("$^{a}$" if r.month in SUMMER else "")
        cells = [fmt(r.dP_kW), fmt(r.dP_rb_kW), fmt(r.hours_shaved), fmt(r.longest_run_h), fmt(r.energy_kWh),
                 fmt(r.V_SEK)] + [fmt(getattr(r, n)) for n in nets]
        body.append(f"{mo} & " + " & ".join(cells) + r" \\")

    def tot(y, yrb):
        return ([fmt(y["dP_mean_kW"]), fmt(yrb["dP_mean_kW"]), fmt(y["hours_shaved"]), fmt(y["longest_run_h"]),
                 fmt(y["energy_kWh"]), fmt(y["V_SEK"])] + [fmt(y[n]) for n in nets])
    body += [r"\midrule", "Year & " + " & ".join(tot(y1, y1rb)) + r" \\"]
    if dh is not None:
        body.append(rf"$f = {F_HALF:g}$, year & " + " & ".join(tot(yh, yhrb)) + r" \\")
    head = ("Month & $\\Delta P$ & $\\Delta P$ with rebound & Hours shaved & Longest run & Energy & $V$ & "
            f"Net at {C_LIST[0]:,} & Net at {C_LIST[1]:,} \\\\\n".replace(",", r"\,") +
            r" & (kW) & (kW) & & (h) & (kWh) & (SEK) & (SEK) & (SEK) \\")
    days = {"all": "all days", "weekday": "weekdays", "weekend": "weekends"}[sv.DAYS]
    cap = (rf"Peak shaving against a scenario load with SE4's shape scaled to a {P_PEAK_MW:g}\,MW peak (not "
           rf"Öresundskraft's load): the largest cut $\Delta P$ of each month's maximum that the pool can cover in "
           rf"every hour above the new limit, {sv.BLOCK_H}-hour blocks, {days}, {n_sites or 'the'} sites, "
           rf"$f = {F_MAIN:g}$, without rebound except the second column. $V = p_{{\mathrm{{sub}}}}\Delta P$ with "
           rf"$p_{{\mathrm{{sub}}}} = {sv.P_SUB:g}$\,SEK/kW per month; net = $V$ minus the delivered energy at the "
           r"price in the heading (SEK/MWh). Year: sums for hours, kWh and SEK, mean for kW, maximum for the "
           r"longest run.")
    tex = [r"\begin{table}[htbp]", r"\centering", r"\small", r"\setlength{\tabcolsep}{2.5pt}",
           rf"\caption{{{cap}}}", r"\label{tab:peak_shaving}",
           r"\begin{tabular}{l" + "r" * 9 + "}", r"\toprule", head, r"\midrule", *body, r"\bottomrule", r"\end{tabular}",
           r"\par\smallskip\footnotesize $^{a}$ June--August: lower bounds for the solar sites (SE4's highest hours "
           r"fall at midday, when the solar panels lower the net load of the PV sites).",
           r"\end{table}"]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(tex) + "\n")


def fig_example(path_stem, c, d1, sol, pm):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    k = int(d1["V_SEK"].idxmax())
    row = d1.iloc[k]
    m, Sm, dP = int(row["month_no"]), float(row["S_m_kW"]), int(row["dP_kW"])
    T = Sm - dP
    ids = c.ids[m]
    pk = c.index[ids[int(np.argmax(c.load[ids]))]]
    m0, m1 = c.index[ids[0]].normalize(), c.index[ids[-1]].normalize() + pd.Timedelta(days=1)
    start = min(max(pk.normalize() - pd.Timedelta(days=3), m0), m1 - pd.Timedelta(days=EXAMPLE_DAYS))
    end = start + pd.Timedelta(days=EXAMPLE_DAYS)
    w = (c.index >= start) & (c.index < end)
    t, load, flex = c.index[w], c.load[w], c.flex[w]
    req = np.where(load > T, load - T, np.nan)
    lo_y = Sm - max(15 * dP, 0.08 * Sm)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.4, 5.2), sharex=True, gridspec_kw=dict(height_ratios=[3, 1.5]))
    a1.step(t, load / 1000, where="post", color="#1f3a5f", lw=1.2, label="Scenario load (SE4's shape)")
    a1.fill_between(t, T / 1000, load / 1000, where=load > T, step="post", color="#d9534f", alpha=0.85,
                    label="Shaved part")
    a1.axhline(Sm / 1000, color="grey", ls="--", lw=1, label=f"Old level $S_m$ = {Sm / 1000:,.2f} MW")
    a1.axhline(T / 1000, color="#d9534f", ls="--", lw=1, label=f"New limit $T$ = {T / 1000:,.2f} MW")
    a1.set_ylim(lo_y / 1000, (Sm + 0.08 * (Sm - lo_y)) / 1000)
    a1.set_ylabel(f"Load (MW); axis starts at {lo_y / 1000:,.1f} MW")
    a1.set_title(f"{MONTHS[m - 1]}: cut of the month's peak by {dP:,} kW "
                 f"(f = {F_MAIN:g}, scenario load with SE4's shape, peak {P_PEAK_MW:g} MW)", fontsize=9, pad=34)
    a1.legend(frameon=False, fontsize=7.5, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
    a2.bar(t, F_MAIN * flex, width=1 / 24, align="edge", color="#b9cde5", label=r"$f \cdot flex_h$ (pool)")
    a2.plot(t + pd.Timedelta(minutes=30), req, "o", ms=3.5, color="#d9534f", label=r"required: load $-$ $T$")
    a2.set_ylabel("kW")
    a2.legend(frameon=False, fontsize=7.5, loc="upper left", ncol=2)
    a2.set_xlim(start, end)
    for a in (a1, a2):
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
        a.grid(axis="y", lw=0.4, alpha=0.5)
    a2.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%d %b"))
    fig.tight_layout()
    fig.savefig(path_stem + ".pdf")
    fig.savefig(path_stem + ".png", dpi=200)
    plt.close(fig)
    return MONTHS[m - 1]


def fig_value(path_stem, d1, v_all, v_top):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x = np.arange(12)
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    wd = 0.38
    ax.bar(x - wd / 2, v_all, wd, color="#b9cde5", label="All hours (value table)")
    vp = d1.set_index("month_no")["V_SEK"].reindex(range(1, 13))
    ax.bar(x + wd / 2, vp.values, wd, color="#1f3a5f", label=f"Peak shaving ({P_PEAK_MW:g} MW scenario load)")
    ax.plot(x + wd / 2, v_top, "o", ms=4.5, color="#e8a33d", mec="black", mew=0.5, zorder=4,
            label=f"Top-{TOP_N_UPPER} SE4 hours (upper bound)")
    ax.set_xticks(x)
    ax.set_xticklabels(MONTHS)
    ax.set_ylabel("Value of lower subscription (SEK per month)")
    ax.set_xlim(-0.7, 11.7)
    ax.grid(axis="y", lw=0.4, alpha=0.5)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(path_stem + ".pdf")
    fig.savefig(path_stem + ".png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    w = dict(sep=sv.CSV_SEP, decimal=sv.CSV_DEC, index=False, encoding="utf-8-sig")
    pools = sv.Pools(sv.RQ1_SOURCE)
    os.makedirs(OUT_DIR, exist_ok=True)
    n_sites = pools.n_sites(sv.POOL, F_MAIN, sv.BLOCK_H)
    fs = [F_MAIN] + ([F_HALF] if F_HALF is not None else [])

    se4, rep = S.load_se4(sv.SE4_PATH, sv.YEAR)
    se4c = S.se4_on_pool_clock(se4, sv.POOL_TIME).dropna(subset=["se4_MW"])
    try:
        flex1 = pools.series(sv.POOL, F_MAIN, sv.BLOCK_H, "all")
        flex_h = pools.series(sv.POOL, F_HALF, sv.BLOCK_H, "all") if F_HALF is not None else None
    except LookupError as e:
        sys.exit(f"[peak_shaving] {e}")
    flex1 = flex1.copy()
    flex1.index = pd.DatetimeIndex(flex1.index).rename(None)

    # pool load (for the rebound variant): the same site series as v3
    pool_load, load_note = None, ""
    sites_raw = sv.pool_site_list(sv.POOL, F_MAIN, sv.BLOCK_H)
    if sites_raw:
        mat, ld, load_note = sv.site_matrix(sites_raw, F_MAIN, sv.BLOCK_H)
        if ld is not None:
            pool_load = ld.sum(axis=1, min_count=ld.shape[1])
            pool_load.index = pd.DatetimeIndex(pool_load.index).rename(None)
    else:
        load_note = "site list of the RQ1 pool not found (pool_monthly.csv / pool_variants_monthly.csv)"

    # ---- main case and f = 0.5
    c = make_ctx(se4c, flex1, pool_load, P_PEAK_MW)
    res = {f_: run_case(c, f_) for f_ in fs}
    d1, sol1 = res[F_MAIN]
    y1, y1rb = year_totals(d1), year_totals(d1, True)
    dh = res[F_HALF][0] if F_HALF is not None else None
    yh = year_totals(dh) if dh is not None else None
    yhrb = year_totals(dh, True) if dh is not None else None
    tex_table(os.path.join(OUT_DIR, "peak_shaving_table.tex"), d1, y1, y1rb, dh, yh, yhrb, n_sites)

    # ---- monthly csv (f = 1, then the f = 0.5 columns)
    def tidy(d, suffix):
        o = d.drop(columns=["month_no"]).copy()
        for k in o.columns:
            if k.endswith(("_kW", "_kWh", "_SEK")) and k != "month":
                o[k] = o[k].round(2 if k.endswith(("_kW", "_kWh")) else 0)
        return o if not suffix else o.drop(columns=["month"]).add_suffix(suffix)
    out = tidy(d1, "")
    if dh is not None:
        out = pd.concat([out, tidy(dh, f"_f{F_HALF:g}")], axis=1)
    yrow = {"month": "Year"}
    for k, v in y1.items():
        yrow[{"dP_mean_kW": "dP_kW", "V_SEK": "V_SEK", "hours_shaved": "hours_shaved", "longest_run_h": "longest_run_h",
              "energy_kWh": "energy_kWh"}.get(k, k)] = round(v, 2)
    yrow["dP_rb_kW"] = round(y1rb["dP_mean_kW"], 2)
    yrow["V_rb_SEK"] = round(y1rb["V_SEK"], 0)
    yrow["hours_shaved_rb"], yrow["energy_rb_kWh"] = y1rb["hours_shaved"], round(y1rb["energy_kWh"], 2)
    if dh is not None:
        for k, v in yh.items():
            yrow[{"dP_mean_kW": "dP_kW"}.get(k, k) + f"_f{F_HALF:g}"] = round(v, 2)
        yrow[f"dP_rb_kW_f{F_HALF:g}"] = round(yhrb["dP_mean_kW"], 2)
        yrow[f"V_rb_SEK_f{F_HALF:g}"] = round(yhrb["V_SEK"], 0)
    out = pd.concat([out, pd.DataFrame([yrow])], ignore_index=True)
    for k, v in dict(P_PEAK_MW=P_PEAK_MW, F_SHARE=F_MAIN, PERCENTILE_NOT_USED="hourly flex (no percentile)",
                     BLOCK_H=sv.BLOCK_H, POOL=sv.POOL, P_SUB=sv.P_SUB, ALPHA=ALPHA, MAX_RECOVERY_H=MAX_RECOVERY_H,
                     HEADROOM_PCT=HEADROOM_PCT).items():
        out[k] = v
    out.to_csv(os.path.join(OUT_DIR, "peak_shaving_monthly.csv"), **w)

    # ---- sensitivity: P_PEAK x f x rebound
    rows = []
    for pp in P_PEAK_SENS:
        cs = c if np.isclose(pp, P_PEAK_MW) else make_ctx(se4c, flex1, pool_load, pp)
        for f_ in ([0.5, 1.0] if F_HALF is None else sorted({F_HALF, F_MAIN})):
            dd = (res[f_][0] if np.isclose(pp, P_PEAK_MW) and f_ in res else run_case(cs, f_)[0])
            for rb in (False, True):
                y = year_totals(dd, rb)
                rows.append(dict(P_PEAK_MW=pp, F_SHARE=f_, rebound="on" if rb else "off",
                                 dP_mean_kW=round(y["dP_mean_kW"], 2), V_SEK=round(y["V_SEK"]),
                                 hours_shaved=y["hours_shaved"], longest_run_h=y["longest_run_h"],
                                 energy_kWh=round(y["energy_kWh"], 1),
                                 **{f"net_{cc}_SEK": round(y[f"net_{cc}_SEK"]) for cc in C_LIST}))
    sens = pd.DataFrame(rows)
    sens.to_csv(os.path.join(OUT_DIR, "sensitivity_peak_shaving.csv"), **w)

    # ---- value comparison (same functions as se4_value.py)
    t_up = S.top_hours(S.se4_on_pool_clock(se4, sv.POOL_TIME), TOP_N_UPPER, sv.DAYS)
    up = {f_: E.levels(pools, f_, t_up) for f_ in fs}
    v_all, v_top = up[F_MAIN]["V_all_SEK"].values, up[F_MAIN]["V_top_SEK"].values
    ex_month = fig_example(os.path.join(OUT_DIR, "fig_peak_shaving_example"), c, d1, sol1, pool_load)
    fig_value(os.path.join(OUT_DIR, "fig_peak_shaving_value"), d1, v_all, v_top)

    # ---- checks
    ck = []
    mx = float(c.load[np.isfinite(c.load)].max())
    ck.append((f"max(load_h) over {sv.YEAR} = {P_PEAK_MW * 1000:,.0f} kW exactly (found {mx:,.6f})",
               mx == P_PEAK_MW * 1000))
    c0 = copy.copy(c)
    c0.flex = np.zeros_like(c.flex)
    z = [solve_month(c0, m, f_, rebound=False)["dP"] for f_ in fs for m in range(1, 13)]
    ck.append(("flex_h = 0 in every hour: dP = 0 in every month", all(v == 0 for v in z)))
    cx = copy.copy(c)
    cx.flex = np.full_like(c.flex, CONST_FLEX_TEST_KW)
    zx = [solve_month(cx, m, 1.0, rebound=False)["dP"] for m in range(1, 13)]
    ck.append((f"flex_h = {CONST_FLEX_TEST_KW:g} kW in every hour: dP = {CONST_FLEX_TEST_KW:g} in every month "
               f"(found {sorted(set(zx))})", all(v == int(CONST_FLEX_TEST_KW) for v in zx)))
    bad = []
    for f_ in fs:
        for m, r in res[f_][1].items():
            if not (feasible(c, m, r["S"], r["dP"], f_, False) and not feasible(c, m, r["S"], r["dP"] + 1, f_, False)):
                bad.append((f_, MONTHS[m - 1]))
    ck.append((f"dP is feasible and dP + 1 kW is infeasible in every month, f = {fs}" + (f"; failed {bad}" if bad else ""),
               not bad))
    ck.append(("bisection equals the closed form min(f*flex + S - load), floored to 1 kW, in every month",
               all(r["dP"] == r["closed"] for f_ in fs for r in res[f_][1].values())))
    if pool_load is None:
        ck.append((f"rebound variant could not be computed: {load_note}", False))
    ck.append(("dP with rebound <= dP without, every month", bool((d1["dP_rb_kW"] <= d1["dP_kW"]).all())))
    if dh is not None:
        ck.append((f"f = {F_HALF:g} never gives a larger dP than f = {F_MAIN:g} (with and without rebound)",
                   bool((dh["dP_kW"].values <= d1["dP_kW"].values).all()
                        and (dh["dP_rb_kW"].values <= d1["dP_rb_kW"].values).all())))
        if flex_h is not None:
            fh = flex_h.copy()
            fh.index = pd.DatetimeIndex(fh.index).rename(None)
            both = pd.concat([F_HALF * flex1, fh], axis=1, keys=["a", "b"]).dropna()
            dmax = float((both["a"] - both["b"]).abs().max()) if len(both) else np.nan
            ck.append((f"f x flex_h(f = 1) equals RQ1's f = {F_HALF:g} series (max difference {dmax:.3f} kW)",
                       dmax <= 0.002 * (n_sites or 16) + 0.01))
    # hand check: month with the highest V
    k = int(d1["V_SEK"].idxmax())
    hm = d1.iloc[k]
    m_h, Sm_h, dP_h = int(hm["month_no"]), float(hm["S_m_kW"]), int(hm["dP_kW"])
    st = stats(c, m_h, Sm_h, dP_h)
    lines, tot_ex, ok_cov = [], 0.0, True
    for p in st["pos"]:
        exh = c.load[p] - st["T"]
        tot_ex += exh
        ok_cov &= (F_MAIN * c.flex[p] >= exh - TOL)
        lines.append(f"    {c.index[p]:%Y-%m-%d %H}:00  load {c.load[p]:>10,.1f} kW  load - T {exh:>8,.1f} kW  "
                     f"flex {c.flex[p]:>8,.1f} kW")
    shown = lines if len(lines) <= 40 else lines[:40] + [f"    ... ({len(lines) - 40} more hours)"]
    ck.append((f"hand check {MONTHS[m_h - 1]}: {len(lines)} shaved hours, sum(load - T) = {tot_ex:,.1f} kWh equals the "
               f"table's {hm['energy_kWh']:,.1f} kWh, flex covers load - T in every hour", abs(tot_ex - hm["energy_kWh"]) < 0.01
               and bool(ok_cov)))
    try:
        sites = sv._pool_sites(pools)
    except Exception:
        sites = []
    ck.append(("sites named only 'Site X'", all(str(x).startswith("Site ") for x in sites) if sites else True))
    if sv.POOL_N_SITES:
        ck.append((f"the pool holds {sv.POOL_N_SITES} sites (found {n_sites})", n_sites == sv.POOL_N_SITES))
    ck.append((f"POOL_TIME = {sv.POOL_TIME!r}: meter clock confirmed by {sv.CLOCK_CONFIRMED} (all meter data in CET)"
               if sv.CLOCK_CONFIRMED else f"POOL_TIME = {sv.POOL_TIME!r} (clock not confirmed in config)",
               sv.POOL_TIME == "cet" and bool(sv.CLOCK_CONFIRMED)))
    badf = []
    for f in os.listdir(OUT_DIR):
        p = os.path.join(OUT_DIR, f)
        if os.path.isfile(p) and f.endswith((".csv", ".tex", ".txt")):
            if any(x in open(p, encoding="utf-8", errors="ignore").read().lower() for x in sv._BANNED):
                badf.append(f)
    ck.append(("no reference to the area grid series in the outputs" + (f" (found in {badf})" if badf else ""), not badf))

    # ---- header
    nmiss = int(c.flex_missing[np.isfinite(c.load)].sum())
    vt_year = float(np.nansum(v_all))
    top_year = float(np.nansum(v_top))
    hdr = [f"peak_shaving -- scenario load with SE4's shape, peak {P_PEAK_MW:g} MW (not Öresundskraft's load)",
           f"F_SHARE={F_MAIN:g}" + (f", f = {F_HALF:g} beside" if dh is not None else "")
           + f"  BLOCK_H={sv.BLOCK_H}  POOL={sv.POOL}" + (f" ({n_sites} sites)" if n_sites else "")
           + f"  P_SUB={sv.P_SUB:g} SEK/kW per month  POOL_TIME={sv.POOL_TIME}  C={C_LIST} SEK/MWh",
           f"Rebound: ALPHA={ALPHA:g}  MAX_RECOVERY_H={MAX_RECOVERY_H}  headroom = P{HEADROOM_PCT} of the pool's hourly "
           f"load in the month  (as v3); sensitivity P_PEAK_MW = {P_PEAK_SENS}",
           f"Run {dt.datetime.now().strftime('%Y-%m-%d %H:%M')}; same pool, base and clock as the v3 run.",
           f"Hours with a load value but no pool flexibility value (counted as flex = 0): {nmiss}",
           "",
           f"Hand check ({MONTHS[m_h - 1]}, the month with the highest V; f = {F_MAIN:g}): S_m = {Sm_h:,.1f} kW, "
           f"dP = {dP_h:,} kW, T = {st['T']:,.1f} kW; shaved hours:",
           *shown,
           f"    sum = {tot_ex:,.1f} kWh; V = {sv.P_SUB:g} x {dP_h:,} = {sv.P_SUB * dP_h:,.0f} SEK",
           "",
           "Year value (f = 1, gross, SEK)",
           f"  all hours, value_table.tex:                  {vt_year:>12,.0f}",
           f"  top-{TOP_N_UPPER} SE4 hours, se4_value/ (upper bound):  {top_year:>12,.0f}",
           f"  peak shaving, no rebound:                    {y1['V_SEK']:>12,.0f}  "
           f"(dP mean {y1['dP_mean_kW']:,.0f} kW; {y1['hours_shaved']} h; {y1['energy_kWh']:,.0f} kWh; "
           f"net at {C_LIST[0]:,}: {y1['net_%d_SEK' % C_LIST[0]]:,.0f}, at {C_LIST[1]:,}: {y1['net_%d_SEK' % C_LIST[1]]:,.0f})",
           f"  peak shaving, with rebound:                  {y1rb['V_SEK']:>12,.0f}  "
           f"(dP mean {y1rb['dP_mean_kW']:,.0f} kW; {y1rb['hours_shaved']} h; {y1rb['energy_kWh']:,.0f} kWh)",
           *([f"  f = {F_HALF:g}: no rebound {yh['V_SEK']:,.0f}; with rebound {yhrb['V_SEK']:,.0f}"] if dh is not None else []),
           *(["  Note: peak shaving gives MORE than the top-N value here. se4_value/ uses the P10 over the top hours, "
              "while dP is limited by f x flex in the hours that must be shaved (often the single peak hour), so the "
              "top-N value is not a strict upper bound."] if y1["V_SEK"] > top_year else []),
           "",
           "Assumptions",
           f"  - The DSO's load has SE4's hourly shape and a {P_PEAK_MW:g} MW peak (SE4 scaled with the year's maximum, "
           "so the months keep their real differences).",
           "  - The DSO knows its peak hours in advance (perfect foresight): the result is an upper bound for the given load.",
           f"  - The pool's actual {sv.YEAR} flexibility in each hour is available.",
           "  - Payment per delivered MWh only (no payment for availability).",
           "  - Each shaved run is checked for rebound on its own.",
           "",
           "Limitations",
           "  - SE4 is a proxy for the DSO's load.",
           "  - A local load is likely peakier than the SE4 aggregate, which would mean fewer hours to shave; the SE4 "
           "shape is therefore probably on the conservative side, but this is not verified.",
           f"  - One year ({sv.YEAR}).",
           "  - Summer top hours fall at midday: a lower bound for the solar sites.",
           "  - Flex at f = 1 above the night base also contains non-refrigeration load in working hours.",
           "  - Rebound is estimated, not observed.",
           "",
           "Checks:"] + [f"  [{'ok' if ok else 'FAILED'}] {name}" for name, ok in ck]
    with open(os.path.join(OUT_DIR, "header.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(hdr) + "\n")
    print("\n".join(hdr))
    print(f"\n[peak_shaving] example figure month: {ex_month}; outputs in {os.path.abspath(OUT_DIR)}")
    if not all(ok for _, ok in ck):
        sys.exit(1)


if __name__ == "__main__":
    main()
