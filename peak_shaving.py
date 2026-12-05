"""
peak_shaving.py -- peak shaving against a scenario DSO load with SE4's shape
(task_peak_shaving_se4.md; FlexAbility method, Power Circle 2025), with the
update of 5 Dec 18:10: firm flexibility per hour.
Builds on the v3 run and se4_value.py; se4_value/ is kept as it is.

We have no load curve for Öresundskraft, so the load here is a SCENARIO LOAD:
SE4's hourly shape scaled to a peak of P_PEAK_MW. It is not Öresundskraft's
real load. SE4 gives the timing and how peaky the top of the month is.

  load_h  = SE4_h * P_PEAK_MW / max over the year of SE4_h      (kW)
  S_m     = max of load_h in month m                             (subscription)
  flex_h  = the pool's flexibility above base in hour h, f = 1 (RQ1's hourly
            series, not a percentile)
  FLEX_MODE "actual":       the flexibility used in hour h is flex_h itself
                            (hindsight: the first run, an upper bound)
  FLEX_MODE "firm_hourly":  it is firm_flex_h = the FIRM_PCT percentile of the
                            pool's flex over all hours of the same month with
                            the same hour of day and the same day type
                            (working day = Mon-Fri excluding Swedish public
                            holidays; weekend+holiday = the rest). The DSO sets
                            its subscription before the month, so it can only
                            count on a firm level at the time of day the peak comes.
  f * (flex used) is delivered.
  T       = S_m - dP                                              (new limit)
  dP is FEASIBLE if in every hour of the month with load_h > T
            f * flex_used_h >= load_h - T
  dP_m    = the largest feasible dP (1 kW steps; bisection, checked against the
            closed form dP = min_h( f*flex_used_h + S_m - load_h ), floored)
  With rebound: after each shaved run of hours, E_run*(1+ALPHA) must be
  recovered in the following hours (at most MAX_RECOVERY_H of them), each taking
  at most min(T - load_h, P99 of the pool's load in the month - pool_load_h),
  floored at 0. Not recovered in time -> dP is not feasible. Each run is
  evaluated on its own. Hours with no pool load value give no room.
  V_m     = P_SUB * dP_m                                          (SEK, gross)
  E_m     = sum over shaved hours of (load_h - T)                 (kWh)
  C_m(c)  = E_m * c / 1000,  N_m(c) = V_m - C_m(c),  c = 3 300 and 10 000 SEK/MWh
Hours with no pool value in RQ1's series count as flex = 0 in the actual mode
(cautious); in the firm mode the firm value of the hour type is used.

Run from the folder where subscription_value.py was run, after that run (and
after se4_value.py is NOT required: its functions are imported):

    python peak_shaving.py

FLEX_MODE = "firm_hourly" (main case) writes to subscription_value_out/v3/
peak_shaving/firm/; FLEX_MODE = "actual" writes the first run to
peak_shaving/. The other modes are always computed too (sensitivity, value
figure) and never overwrite the other folder.

Outputs: peak_shaving_table.tex, peak_shaving_monthly.csv,
sensitivity_peak_shaving.csv, fig_peak_shaving_example.pdf/.png,
fig_peak_shaving_value.pdf/.png, header.txt; firm mode also
firm_flex_by_hour_type.csv and expected_saving_monthly.csv (optional).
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
FLEX_MODE = "firm_hourly"        # "firm_hourly" (main case) | "actual" (first run, hindsight upper bound)
FIRM_PCT = 10                    # main case; sensitivity FIRM_PCT_SENS
FIRM_PCT_SENS = [50]             # median
# Working days = Monday-Friday excluding Swedish public holidays (computed from the year).
# Midsommarafton, julafton and nyårsafton are NOT public holidays; add them here if they
# should count as days off, e.g. ["2025-06-20", "2025-12-24", "2025-12-31"].
DAYS_OFF_EXTRA = []
MIN_VALUES_FLAG = 5              # flag an hour type resting on fewer values than this
MAIN_WITH_REBOUND = {"firm_hourly": True, "actual": False}   # V, hours, energy and net in the table are for dP with
                                                             # rebound (firm main case) or without (first run)
P_PEAK_MW = 100.0                # scenario load: SE4's shape scaled to this peak (main case)
P_PEAK_SENS = [50.0, 100.0, 200.0]
F_MAIN = 1.0                     # main case f
F_HALF = 0.5                     # shown beside it (None = main case only)
C_LIST = [3300, 10000]           # SEK per MWh delivered
ALPHA = sv.ALPHA                 # extra energy to cool back down (v3: 0.10)
MAX_RECOVERY_H = sv.MAX_RECOVERY_H   # v3: 6
HEADROOM_PCT = sv.HEADROOM_PCT   # v3: 99 -> P99 of the pool's load in the month
TOP_N_UPPER = E.TOP_N            # the se4_value top-N hours
CONST_FLEX_TEST_KW = 500.0       # check: constant flex X in every hour gives dP = X
EXAMPLE_DAYS = 7                 # length of the window in the example figure
EXPECTED_SAVING = True           # optional expected_saving_monthly.csv (firm mode)
OVERRUN_COST_FACTOR = 2.0        # a kW of overrun costs this x P_SUB in that month
SAVING_STEP_KW = 10.0
# ======================================================================

if FLEX_MODE not in ("firm_hourly", "actual"):
    sys.exit(f"[peak_shaving] FLEX_MODE must be 'firm_hourly' or 'actual', not {FLEX_MODE!r}")
OUT_DIR = os.path.join(sv.OUTPUT_DIR, "peak_shaving", "firm") if FLEX_MODE == "firm_hourly" \
    else os.path.join(sv.OUTPUT_DIR, "peak_shaving")

MONTHS = sv.MONTHS
SUMMER = {"Jun", "Jul", "Aug"}
TOL = 1e-6
WORK, OFF = "working_day", "weekend_holiday"


# ---------------------------------------------------------------- calendar
def easter(y):
    a, b, c = y % 19, y // 100, y % 100
    d, e = b // 4, b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    mo = (h + l - 7 * m + 114) // 31
    return dt.date(y, mo, ((h + l - 7 * m + 114) % 31) + 1)


def swedish_public_holidays(y):
    """The 13 public holidays (röda dagar that are not plain Sundays): fixed dates, Easter-based days,
    Midsommardagen (the Saturday 20-26 June) and Alla helgons dag (the Saturday 31 Oct - 6 Nov)."""
    e = easter(y)
    td = dt.timedelta
    mid = next(dt.date(y, 6, d) for d in range(20, 27) if dt.date(y, 6, d).weekday() == 5)
    allh = next((dt.date(y, 10, d) if d <= 31 else dt.date(y, 11, d - 31)) for d in range(31, 38)
                if (dt.date(y, 10, d) if d <= 31 else dt.date(y, 11, d - 31)).weekday() == 5)
    days = {"Nyårsdagen": dt.date(y, 1, 1), "Trettondedag jul": dt.date(y, 1, 6), "Långfredagen": e - td(days=2),
            "Påskdagen": e, "Annandag påsk": e + td(days=1), "Första maj": dt.date(y, 5, 1),
            "Kristi himmelsfärds dag": e + td(days=39), "Sveriges nationaldag": dt.date(y, 6, 6),
            "Pingstdagen": e + td(days=49), "Midsommardagen": mid, "Alla helgons dag": allh,
            "Juldagen": dt.date(y, 12, 25), "Annandag jul": dt.date(y, 12, 26)}
    return days


def day_types(idx, days_off):
    """working_day = Monday-Friday and not a day off; weekend_holiday = the rest."""
    off = set(pd.Timestamp(d).normalize() for d in days_off)
    d = pd.DatetimeIndex(idx).normalize()
    is_off = (idx.dayofweek >= 5) | d.isin(off)
    return np.where(is_off, OFF, WORK)


# ---------------------------------------------------------------- firm flexibility
def hour_type_stats(flex_s, days_off):
    """Per (month, day type, hour of day): n values and P10, P50, max of the pool's actual flex."""
    s = flex_s.dropna()
    df = pd.DataFrame({"v": s.values, "month": s.index.month, "dtype": day_types(s.index, days_off),
                       "hour": s.index.hour})
    g = df.groupby(["month", "dtype", "hour"])["v"]
    return g, df


def firm_flex(idx_all, flex_s, pct, days_off):
    """firm_flex_h for every hour of idx_all: the pct percentile of flex_s over the hours of the same month,
    hour of day and day type. Returns (Series on idx_all, n values per hour, group maximum per hour)."""
    g, _ = hour_type_stats(flex_s, days_off)
    q, n, mx = g.quantile(pct / 100), g.size(), g.max()
    keys = pd.MultiIndex.from_arrays([idx_all.month, day_types(idx_all, days_off), idx_all.hour])
    return (pd.Series(q.reindex(keys).to_numpy(), index=idx_all),
            pd.Series(n.reindex(keys).to_numpy(), index=idx_all),
            pd.Series(mx.reindex(keys).to_numpy(), index=idx_all))


# ---------------------------------------------------------------- data
class Ctx:
    """Hourly arrays on the pool clock for one scenario load and one flexibility rule."""
    pass


def make_ctx(se4c, flex_used, flex_actual, pool_load, p_peak_mw):
    c = Ctx()
    idx = se4c.index
    c.index = idx
    se = se4c["se4_MW"].astype(float)
    c.load = (se / se.max() * (p_peak_mw * 1000.0)).to_numpy()          # kW; the maximum is exactly P_PEAK*1000
    fu = flex_used.reindex(idx)
    c.flex_missing = fu.isna().to_numpy()
    c.flex = fu.fillna(0.0).clip(lower=0).to_numpy()                    # kW used in the check, at f = 1
    c.flex_act = flex_actual.reindex(idx).to_numpy(dtype=float)         # actual flex (NaN where the pool has no value)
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
    """Everything reported for one month (no rebound and with rebound)."""
    m, Sm = r["m"], r["S"]
    st, sr = stats(c, m, Sm, r["dP"]), stats(c, m, Sm, r["dP_rb"])
    b = r["bind"]
    row = dict(month=MONTHS[m - 1], month_no=m, S_m_kW=Sm, T_kW=st["T"], dP_kW=r["dP"], dP_rb_kW=r["dP_rb"],
               hours_shaved=st["n"], longest_run_h=st["run"], energy_kWh=st["E"],
               hours_shaved_rb=sr["n"], longest_run_rb_h=sr["run"], energy_rb_kWh=sr["E"],
               V_SEK=sv.P_SUB * r["dP"], V_rb_SEK=sv.P_SUB * r["dP_rb"],
               binding_date=c.index[b].strftime("%Y-%m-%d"), binding_hour=int(c.index[b].hour),
               binding_flex_kW=float(c.flex[b]), binding_flex_actual_kW=float(c.flex_act[b]),
               binding_load_kW=float(c.load[b]),
               shaved_hours=" ".join(h.strftime("%m-%d %H") for h in st["hours"]),
               shaved_hours_rb=" ".join(h.strftime("%m-%d %H") for h in sr["hours"]))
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


# ---------------------------------------------------------------- expected saving (optional)
def expected_saving(c, f):
    """Per month: the binding hour type (hour of day and day type of the month's peak), the empirical values F of
    f x actual flex in that type, E_saving(dP) = P_SUB*dP - k*P_SUB*mean(max(0, dP - F)) for dP = 0..max(F)."""
    rows = []
    off = DAYS_OFF
    dts_all = day_types(c.index, off)
    k_cost = OVERRUN_COST_FACTOR
    for m in range(1, 13):
        ids = c.ids[m]
        if len(ids) == 0:
            continue
        pk = ids[int(np.argmax(c.load[ids]))]
        hod, dty = c.index[pk].hour, dts_all[pk]
        sel = np.where((c.month == m) & (c.index.hour == hod) & (dts_all == dty))[0]
        F = f * c.flex_act[sel]
        F = F[np.isfinite(F)]
        if len(F) == 0:
            continue

        def es(x):
            return sv.P_SUB * x - k_cost * sv.P_SUB * float(np.maximum(0.0, x - F).mean())
        grid = np.arange(0.0, F.max() + 1e-9, SAVING_STEP_KW)
        vals = np.array([es(x) for x in grid])
        j = int(np.argmax(vals))
        p10, med = float(np.percentile(F, 10)), float(np.percentile(F, 50))
        near = lambda x: float(vals[int(np.argmin(np.abs(grid - x)))])   # value at the grid point nearest x
        rows.append(dict(f=f, month=MONTHS[m - 1], peak_hour_of_day=int(hod), day_type=dty, n_values=len(F),
                         F_min_kW=F.min(), F_P10_kW=p10, F_median_kW=med, F_max_kW=F.max(),
                         dP_opt_kW=grid[j], E_saving_max_SEK=vals[j], E_saving_at_P10_SEK=es(p10),
                         E_saving_at_median_SEK=es(med),
                         E_saving_grid_near_P10_SEK=near(p10), E_saving_grid_near_median_SEK=near(med),
                         opt_minus_median_kW=grid[j] - med,
                         share_of_F_below_opt=float((F < grid[j]).mean())))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- outputs
def fmt(x, d=0):
    if pd.isna(x):
        return "--"
    s = f"{abs(x):,.{d}f}".replace(",", r"\,")
    return f"$-${s}" if x < 0 and round(abs(x), d) != 0 else s


def tex_table(path, d1, dh, rb, n_sites, mode, pct):
    s = "_rb" if rb else ""
    nets = [f"net{s}_{cc}_SEK" for cc in C_LIST]
    body = []
    for r in d1.itertuples():
        mo = r.month + ("$^{a}$" if r.month in SUMMER else "")
        cells = [fmt(r.dP_kW), fmt(r.dP_rb_kW), fmt(getattr(r, f"hours_shaved{s}")),
                 fmt(getattr(r, f"longest_run{s}_h")), fmt(getattr(r, f"energy{s}_kWh")),
                 fmt(getattr(r, f"V{s}_SEK"))] + [fmt(getattr(r, n)) for n in nets]
        body.append(f"{mo} & " + " & ".join(cells) + r" \\")

    def tot(d):
        y, yr = year_totals(d), year_totals(d, True)
        yb = yr if rb else y
        return ([fmt(y["dP_mean_kW"]), fmt(yr["dP_mean_kW"]), fmt(yb["hours_shaved"]), fmt(yb["longest_run_h"]),
                 fmt(yb["energy_kWh"]), fmt(yb["V_SEK"])] + [fmt(yb[f"net_{cc}_SEK"]) for cc in C_LIST])
    body += [r"\midrule", "Year & " + " & ".join(tot(d1)) + r" \\"]
    if dh is not None:
        body.append(rf"$f = {F_HALF:g}$, year & " + " & ".join(tot(dh)) + r" \\")
    head = ("Month & $\\Delta P$ & $\\Delta P$ with rebound & Hours shaved & Longest run & Energy & $V$ & "
            f"Net at {C_LIST[0]:,} & Net at {C_LIST[1]:,} \\\\\n".replace(",", r"\,") +
            r" & (kW) & (kW) & & (h) & (kWh) & (SEK) & (SEK) & (SEK) \\")
    days = {"all": "all days", "weekday": "weekdays", "weekend": "weekends"}[sv.DAYS]
    flex_txt = (rf"firm flexibility per hour: P{pct} of the pool's flexibility over the same hour of day and day "
                r"type (working day / weekend and holiday) in the month" if mode == "firm_hourly"
                else "the pool's actual flexibility in each hour (hindsight, upper bound)")
    basis = ("with rebound" if rb else "without rebound")
    cap = (rf"Peak shaving against a scenario load with SE4's shape scaled to a {P_PEAK_MW:g}\,MW peak (not "
           rf"Öresundskraft's load): the largest cut $\Delta P$ of each month's maximum that the pool can cover in "
           rf"every hour above the new limit, using {flex_txt}; {sv.BLOCK_H}-hour blocks, {days}, "
           rf"{n_sites or 'the'} sites, $f = {F_MAIN:g}$. Hours, energy, $V = p_{{\mathrm{{sub}}}}\Delta P$ and "
           rf"net are for $\Delta P$ {basis}; $p_{{\mathrm{{sub}}}} = {sv.P_SUB:g}$\,SEK/kW per month; net = $V$ "
           r"minus the delivered energy at the price in the heading (SEK/MWh). Year: sums for hours, kWh and SEK, "
           r"mean for kW, maximum for the longest run.")
    tex = [r"\begin{table}[htbp]", r"\centering", r"\small", r"\setlength{\tabcolsep}{2.5pt}",
           rf"\caption{{{cap}}}", r"\label{tab:peak_shaving" + ("_firm" if mode == "firm_hourly" else "") + "}",
           r"\begin{tabular}{l" + "r" * 9 + "}", r"\toprule", head, r"\midrule", *body, r"\bottomrule", r"\end{tabular}",
           r"\par\smallskip\footnotesize $^{a}$ June--August: lower bounds for the solar sites (SE4's highest hours "
           r"fall at midday, when the solar panels lower the net load of the PV sites).",
           r"\end{table}"]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(tex) + "\n")


def fig_example(path_stem, c, d1, rb, mode, pct):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    vcol, pcol = ("V_rb_SEK", "dP_rb_kW") if rb else ("V_SEK", "dP_kW")
    k = int(d1[vcol].idxmax())
    row = d1.iloc[k]
    m, Sm, dP = int(row["month_no"]), float(row["S_m_kW"]), int(row[pcol])
    T = Sm - dP
    ids = c.ids[m]
    pk = c.index[ids[int(np.argmax(c.load[ids]))]]
    m0, m1 = c.index[ids[0]].normalize(), c.index[ids[-1]].normalize() + pd.Timedelta(days=1)
    start = min(max(pk.normalize() - pd.Timedelta(days=3), m0), m1 - pd.Timedelta(days=EXAMPLE_DAYS))
    end = start + pd.Timedelta(days=EXAMPLE_DAYS)
    w = (c.index >= start) & (c.index < end)
    t, load = c.index[w], c.load[w]
    act, used = F_MAIN * np.nan_to_num(c.flex_act[w]), F_MAIN * c.flex[w]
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
                 f"({'with' if rb else 'without'} rebound, f = {F_MAIN:g}, scenario load with SE4's shape, "
                 f"peak {P_PEAK_MW:g} MW)", fontsize=9, pad=34)
    a1.legend(frameon=False, fontsize=7.5, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
    a2.bar(t, act, width=1 / 24, align="edge", color="#b9cde5", label=r"$f \cdot flex_h$ (actual)")
    if mode == "firm_hourly":
        a2.step(list(t) + [t[-1] + pd.Timedelta(hours=1)], list(used) + [used[-1]], where="post", color="#1f3a5f",
                lw=1.3, label=rf"$f \cdot firm\_flex_h$ (P{pct}, same hour and day type)")
    a2.plot(t + pd.Timedelta(minutes=30), req, "o", ms=3.5, color="#d9534f", label=r"required: load $-$ $T$")
    a2.set_ylabel("kW")
    top = max(np.nanmax(act), np.nanmax(used), np.nanmax(np.nan_to_num(req)) if np.isfinite(req).any() else 0.0)
    a2.set_ylim(0, 1.45 * top if top > 0 else 1.0)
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


def fig_value(path_stem, series, rb):
    """series = [(label, values by month 1..12, kind)], kind 'bar' (colour, hatch) in the order given."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x = np.arange(12)
    n = len(series)
    wd = 0.8 / n
    fig, ax = plt.subplots(figsize=(7.6, 3.9))
    for i, (label, vals, colour, hatch) in enumerate(series):
        ax.bar(x - 0.4 + wd * (i + 0.5), vals, wd, color=colour, edgecolor="#555555" if hatch else "none",
               lw=0.5, hatch=hatch, label=label)
    ax.set_xticks(x)
    ax.set_xticklabels(MONTHS)
    ax.set_ylabel("Value of lower subscription (SEK per month)")
    ax.set_xlim(-0.6, 11.6)
    ax.grid(axis="y", lw=0.4, alpha=0.5)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(path_stem + ".pdf")
    fig.savefig(path_stem + ".png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- main
DAYS_OFF = []


def main():
    global DAYS_OFF
    w = dict(sep=sv.CSV_SEP, decimal=sv.CSV_DEC, index=False, encoding="utf-8-sig")
    pools = sv.Pools(sv.RQ1_SOURCE)
    os.makedirs(OUT_DIR, exist_ok=True)
    n_sites = pools.n_sites(sv.POOL, F_MAIN, sv.BLOCK_H)
    fs = [F_MAIN] + ([F_HALF] if F_HALF is not None else [])
    rb = MAIN_WITH_REBOUND[FLEX_MODE]
    pct_main = FIRM_PCT if FLEX_MODE == "firm_hourly" else None

    se4, rep = S.load_se4(sv.SE4_PATH, sv.YEAR)
    se4c = S.se4_on_pool_clock(se4, sv.POOL_TIME).dropna(subset=["se4_MW"])
    try:
        flex1 = pools.series(sv.POOL, F_MAIN, sv.BLOCK_H, "all")
        flex_h = pools.series(sv.POOL, F_HALF, sv.BLOCK_H, "all") if F_HALF is not None else None
    except LookupError as e:
        sys.exit(f"[peak_shaving] {e}")
    flex1 = flex1.copy()
    flex1.index = pd.DatetimeIndex(flex1.index).rename(None)

    # ---- calendar
    hol = swedish_public_holidays(sv.YEAR)
    DAYS_OFF = sorted(set(hol.values()) | {dt.date.fromisoformat(d) for d in DAYS_OFF_EXTRA})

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

    # ---- flexibility rules and cases (memoised)
    idx_all = se4c.index
    firm_cache = {}

    def firm(pct):
        if pct not in firm_cache:
            firm_cache[pct] = firm_flex(idx_all, flex1, pct, DAYS_OFF)
        return firm_cache[pct]

    ctxs, cases = {}, {}

    def ctx(mode, pct, pp):
        key = (mode, pct if mode == "firm_hourly" else None, pp)
        if key not in ctxs:
            used = firm(pct)[0] if mode == "firm_hourly" else flex1
            ctxs[key] = make_ctx(se4c, used, flex1, pool_load, pp)
        return ctxs[key]

    def case(mode, pct, pp, f):
        key = (mode, pct if mode == "firm_hourly" else None, pp, f)
        if key not in cases:
            cases[key] = run_case(ctx(mode, pct, pp), f)
        return cases[key]

    c = ctx(FLEX_MODE, pct_main, P_PEAK_MW)
    res = {f_: case(FLEX_MODE, pct_main, P_PEAK_MW, f_) for f_ in fs}
    d1, sol1 = res[F_MAIN]
    dh = res[F_HALF][0] if F_HALF is not None else None
    y1, y1rb = year_totals(d1), year_totals(d1, True)
    tex_table(os.path.join(OUT_DIR, "peak_shaving_table.tex"), d1, dh, rb, n_sites, FLEX_MODE, pct_main)

    # ---- monthly csv (f = 1, then the f = 0.5 columns)
    def tidy(d, suffix):
        o = d.drop(columns=["month_no"]).copy()
        for k in o.columns:
            if k.endswith(("_kW", "_kWh", "_SEK")):
                o[k] = o[k].round(2 if k.endswith(("_kW", "_kWh")) else 0)
        return o if not suffix else o.drop(columns=["month"]).add_suffix(suffix)
    out = tidy(d1, "")
    if dh is not None:
        out = pd.concat([out, tidy(dh, f"_f{F_HALF:g}")], axis=1)
    yrow = {"month": "Year"}
    for k, v in year_totals(d1).items():
        yrow[{"dP_mean_kW": "dP_kW"}.get(k, k)] = round(v, 2)
    for k, v in year_totals(d1, True).items():
        yrow[{"dP_mean_kW": "dP_rb_kW", "V_SEK": "V_rb_SEK", "hours_shaved": "hours_shaved_rb",
              "longest_run_h": "longest_run_rb_h", "energy_kWh": "energy_rb_kWh"}.get(k, k.replace("net_", "net_rb_"))] = round(v, 2)
    if dh is not None:
        for k, v in year_totals(dh).items():
            yrow[{"dP_mean_kW": "dP_kW"}.get(k, k) + f"_f{F_HALF:g}"] = round(v, 2)
        for k, v in year_totals(dh, True).items():
            yrow[{"dP_mean_kW": "dP_rb_kW", "V_SEK": "V_rb_SEK", "hours_shaved": "hours_shaved_rb",
                  "longest_run_h": "longest_run_rb_h", "energy_kWh": "energy_rb_kWh"}.get(k, k.replace("net_", "net_rb_"))
                 + f"_f{F_HALF:g}"] = round(v, 2)
    out = pd.concat([out, pd.DataFrame([yrow])], ignore_index=True)
    for k, v in dict(FLEX_MODE=FLEX_MODE, FIRM_PCT=pct_main, P_PEAK_MW=P_PEAK_MW, F_SHARE=F_MAIN, BLOCK_H=sv.BLOCK_H,
                     POOL=sv.POOL, P_SUB=sv.P_SUB, ALPHA=ALPHA, MAX_RECOVERY_H=MAX_RECOVERY_H,
                     HEADROOM_PCT=HEADROOM_PCT, TABLE_BASIS="with rebound" if rb else "without rebound").items():
        out[k] = v
    out.to_csv(os.path.join(OUT_DIR, "peak_shaving_monthly.csv"), **w)

    # ---- sensitivity: FLEX_MODE x FIRM_PCT x P_PEAK x f x rebound
    variants = [(FLEX_MODE, pct_main)]
    for v in [("firm_hourly", FIRM_PCT)] + [("firm_hourly", p) for p in FIRM_PCT_SENS] + [("actual", None)]:
        if v not in variants:
            variants.append(v)
    rows = []
    for mode, pct in variants:
        for pp in P_PEAK_SENS:
            for f_ in sorted({F_HALF, F_MAIN} - {None}):
                dd = case(mode, pct, pp, f_)[0]
                for r_ in (False, True):
                    y = year_totals(dd, r_)
                    rows.append(dict(FLEX_MODE=mode, FIRM_PCT=pct, P_PEAK_MW=pp, F_SHARE=f_,
                                     rebound="on" if r_ else "off", dP_mean_kW=round(y["dP_mean_kW"], 2),
                                     V_SEK=round(y["V_SEK"]), hours_shaved=y["hours_shaved"],
                                     longest_run_h=y["longest_run_h"], energy_kWh=round(y["energy_kWh"], 1),
                                     **{f"net_{cc}_SEK": round(y[f"net_{cc}_SEK"]) for cc in C_LIST}))
    sens = pd.DataFrame(rows)
    sens.to_csv(os.path.join(OUT_DIR, "sensitivity_peak_shaving.csv"), **w)

    # ---- value comparison (same functions as se4_value.py)
    t_up = S.top_hours(S.se4_on_pool_clock(se4, sv.POOL_TIME), TOP_N_UPPER, sv.DAYS)
    up = {f_: E.levels(pools, f_, t_up) for f_ in fs}
    v_all, v_top = up[F_MAIN]["V_all_SEK"].values, up[F_MAIN]["V_top_SEK"].values
    vcol = "V_rb_SEK" if rb else "V_SEK"

    def vmonth(mode, pct):
        return case(mode, pct, P_PEAK_MW, F_MAIN)[0].set_index("month_no")[vcol].reindex(range(1, 13)).values
    ex_month = fig_example(os.path.join(OUT_DIR, "fig_peak_shaving_example"), c, d1, rb, FLEX_MODE, pct_main)
    if FLEX_MODE == "firm_hourly":
        ser = [("All hours (value table)", v_all, "#b9cde5", None),
               (f"Firm P{FIRM_PCT} per hour", vmonth("firm_hourly", FIRM_PCT), "#1f3a5f", None),
               ("Firm median per hour", vmonth("firm_hourly", 50), "#5b86b8", None),
               ("Actual flex (hindsight)", vmonth("actual", None), "#f2d9a8", "///")]
    else:
        ser = [("All hours (value table)", v_all, "#b9cde5", None),
               (f"Peak shaving, actual flex ({P_PEAK_MW:g} MW scenario load)", vmonth("actual", None), "#1f3a5f", None),
               (f"Top-{TOP_N_UPPER} SE4 hours (se4_value)", v_top, "#e8a33d", None)]
    fig_value(os.path.join(OUT_DIR, "fig_peak_shaving_value"), ser, rb)

    # ---- firm flexibility tables (firm mode)
    firm_lines, flagged = [], []
    if FLEX_MODE == "firm_hourly":
        g, dfv = hour_type_stats(flex1, DAYS_OFF)
        tab = pd.DataFrame({"n_values": g.size(), "flex_P10_kW": g.quantile(0.10), "flex_P50_kW": g.quantile(0.5),
                            f"flex_P{FIRM_PCT}_kW": g.quantile(FIRM_PCT / 100), "flex_max_kW": g.max()}).reset_index()
        tab = tab.rename(columns={"dtype": "day_type", "hour": "hour_of_day"})
        tab["month"] = tab["month"].map(lambda i: MONTHS[i - 1])
        tab.round(2).to_csv(os.path.join(OUT_DIR, "firm_flex_by_hour_type.csv"), **w)
        for m in range(1, 13):
            parts = []
            for dty in (WORK, OFF):
                n_ = g.size().xs((m, dty), level=("month", "dtype")) if (m, dty) in g.size().index.droplevel(2) else pd.Series(dtype=int)
                parts.append(f"{dty}: {int(n_.min())}-{int(n_.max())} values" if len(n_) else f"{dty}: none")
                low = n_[n_ < MIN_VALUES_FLAG]
                flagged += [(MONTHS[m - 1], dty, int(h), int(v)) for h, v in low.items()]
            firm_lines.append(f"    {MONTHS[m - 1]}: " + "; ".join(parts))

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
    # firm checks
    f10, n10, gmax = firm(10)
    f50 = firm(50)[0]
    okk = f10.notna()
    ck.append(("firm_flex_h <= the maximum actual flex of its hour type (month, hour of day, day type) in every hour",
               bool((firm(FIRM_PCT)[0].dropna() <= firm(FIRM_PCT)[2].dropna() + 1e-9).all())))
    ck.append(("firm P10 <= firm median in every hour", bool((f10[okk] <= f50[okk] + 1e-9).all())))
    for f_ in fs:
        a_, b_ = case("actual", None, P_PEAK_MW, f_)[0], case("firm_hourly", 100, P_PEAK_MW, f_)[0]
        ck_ok = bool((b_["dP_kW"].values >= a_["dP_kW"].values).all() and (b_["dP_rb_kW"].values >= a_["dP_rb_kW"].values).all())
        ck.append((f"FIRM_PCT = 100: firm dP >= actual dP in every month, with and without rebound (f = {f_:g})", ck_ok))
    if flagged:
        ck.append((f"every hour type rests on at least {MIN_VALUES_FLAG} values (flagged: {len(flagged)} cells, "
                   f"first {flagged[:3]}); the number of values per hour type is in the header", False))
    # hand check: the month with the highest V of the main case (its basis)
    pcol = "dP_rb_kW" if rb else "dP_kW"
    k = int(d1[vcol].idxmax())
    hm = d1.iloc[k]
    m_h, Sm_h, dP_h = int(hm["month_no"]), float(hm["S_m_kW"]), int(hm[pcol])
    st = stats(c, m_h, Sm_h, dP_h)
    lines, tot_ex, ok_cov = [], 0.0, True
    for p in st["pos"]:
        exh = c.load[p] - st["T"]
        tot_ex += exh
        ok_cov &= (F_MAIN * c.flex[p] >= exh - TOL)
        lines.append(f"    {c.index[p]:%Y-%m-%d %H}:00  load {c.load[p]:>10,.1f} kW  load - T {exh:>8,.1f} kW  "
                     f"flex used {c.flex[p]:>8,.1f} kW  (actual {np.nan_to_num(c.flex_act[p]):>8,.1f})")
    shown = lines if len(lines) <= 40 else lines[:40] + [f"    ... ({len(lines) - 40} more hours)"]
    e_tab = float(hm["energy_rb_kWh" if rb else "energy_kWh"])
    ck.append((f"hand check {MONTHS[m_h - 1]}: {len(lines)} shaved hours, sum(load - T) = {tot_ex:,.1f} kWh equals the "
               f"table's {e_tab:,.1f} kWh, flex covers load - T in every hour",
               abs(tot_ex - e_tab) < 0.01 and bool(ok_cov)))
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

    # ---- optional: expected saving
    es_lines = []
    if FLEX_MODE == "firm_hourly" and EXPECTED_SAVING:
        es = pd.concat([expected_saving(ctx("actual", None, P_PEAK_MW), f_) for f_ in fs], ignore_index=True)
        es_out = es.copy()
        for k_ in es_out.columns:
            if k_.endswith(("_kW", "_SEK")):
                es_out[k_] = es_out[k_].round(1)
        es_out["share_of_F_below_opt"] = es_out["share_of_F_below_opt"].round(3)
        es_out["overrun_cost_factor"] = OVERRUN_COST_FACTOR
        es_out["P_SUB"] = sv.P_SUB
        es_out.to_csv(os.path.join(OUT_DIR, "expected_saving_monthly.csv"), **w)
        ck.append((f"expected saving: the grid maximum ({SAVING_STEP_KW:g} kW steps) is >= the value at the grid point "
                   "nearest the P10 and the median level, every month (the exact P10/median values are also "
                   "in the csv; they are not on the grid and may lie a little above the grid maximum)",
                   bool(((es["E_saving_max_SEK"] + 1e-6 >= es["E_saving_grid_near_P10_SEK"])
                         & (es["E_saving_max_SEK"] + 1e-6 >= es["E_saving_grid_near_median_SEK"])).all())))
        for f_ in fs:
            e_ = es[es["f"] == f_]
            near = int((e_["opt_minus_median_kW"].abs() <= SAVING_STEP_KW + 1e-9).sum())
            es_lines.append(f"  f = {f_:g}: maximum at the median (within {SAVING_STEP_KW:g} kW) in {near} of {len(e_)} months; "
                            f"opt share of values below it: {e_['share_of_F_below_opt'].min():.2f}-"
                            f"{e_['share_of_F_below_opt'].max():.2f}; year sum of the maximum "
                            f"{e_['E_saving_max_SEK'].sum():,.0f} SEK, at P10 {e_['E_saving_at_P10_SEK'].sum():,.0f}, "
                            f"at the median {e_['E_saving_at_median_SEK'].sum():,.0f}")
    badf = []
    for f in os.listdir(OUT_DIR):
        p = os.path.join(OUT_DIR, f)
        if os.path.isfile(p) and f.endswith((".csv", ".tex", ".txt")):
            if any(x in open(p, encoding="utf-8", errors="ignore").read().lower() for x in sv._BANNED):
                badf.append(f)
    ck.append(("no reference to the area grid series in the outputs" + (f" (found in {badf})" if badf else ""), not badf))

    # ---- header
    nmiss = int(c.flex_missing[np.isfinite(c.load)].sum())
    n_hours_nopool = int(np.isnan(c.flex_act[np.isfinite(c.load)]).sum())
    vt_year, top_year = float(np.nansum(v_all)), float(np.nansum(v_top))
    ann = {}
    for mode, pct in [("actual", None), ("firm_hourly", FIRM_PCT)] + [("firm_hourly", p) for p in FIRM_PCT_SENS]:
        for f_ in fs:
            dd = case(mode, pct, P_PEAK_MW, f_)[0]
            ann[(mode, pct, f_)] = (year_totals(dd), year_totals(dd, True))
    label = lambda mode, pct: "actual flex (hindsight)" if mode == "actual" else f"firm P{pct} per hour"
    comp = []
    for (mode, pct, f_), (a, b) in ann.items():
        comp.append(f"  {label(mode, pct):<28} f = {f_:g}:  V no rebound {a['V_SEK']:>10,.0f} (dP mean {a['dP_mean_kW']:>5,.0f} kW, "
                    f"{a['hours_shaved']:>3} h, {a['energy_kWh']:>8,.0f} kWh);  with rebound {b['V_SEK']:>10,.0f} "
                    f"(dP mean {b['dP_mean_kW']:>5,.0f} kW, {b['hours_shaved']:>3} h)")
    yb = y1rb if rb else y1
    hdr = [f"peak_shaving -- scenario load with SE4's shape, peak {P_PEAK_MW:g} MW (not Öresundskraft's load)",
           f"FLEX_MODE={FLEX_MODE}" + (f"  FIRM_PCT={FIRM_PCT}  (sensitivity {FIRM_PCT_SENS} and actual)" if FLEX_MODE == "firm_hourly" else "")
           + f"  table basis: {'with' if rb else 'without'} rebound",
           f"F_SHARE={F_MAIN:g}" + (f", f = {F_HALF:g} beside" if dh is not None else "")
           + f"  BLOCK_H={sv.BLOCK_H}  POOL={sv.POOL}" + (f" ({n_sites} sites)" if n_sites else "")
           + f"  P_SUB={sv.P_SUB:g} SEK/kW per month  POOL_TIME={sv.POOL_TIME}  C={C_LIST} SEK/MWh",
           f"Rebound: ALPHA={ALPHA:g}  MAX_RECOVERY_H={MAX_RECOVERY_H}  headroom = P{HEADROOM_PCT} of the pool's hourly "
           f"load in the month  (as v3); sensitivity P_PEAK_MW = {P_PEAK_SENS}",
           f"Run {dt.datetime.now().strftime('%Y-%m-%d %H:%M')}; same pool, base and clock as the v3 run.",
           f"Hours with a load value but no flexibility value in the rule used (counted as flex = 0): {nmiss}; "
           f"hours with no ACTUAL pool value: {n_hours_nopool}",
           "",
           f"Hand check ({MONTHS[m_h - 1]}, the month with the highest V; f = {F_MAIN:g}; dP {'with' if rb else 'without'} rebound): "
           f"S_m = {Sm_h:,.1f} kW, dP = {dP_h:,} kW, T = {st['T']:,.1f} kW; shaved hours:",
           *shown,
           f"    sum = {tot_ex:,.1f} kWh; V = {sv.P_SUB:g} x {dP_h:,} = {sv.P_SUB * dP_h:,.0f} SEK",
           "",
           "Year value, f and basis as in the lines (gross SEK; P_PEAK = {:g} MW)".format(P_PEAK_MW),
           f"  all hours, value_table.tex:                  {vt_year:>12,.0f}",
           f"  top-{TOP_N_UPPER} SE4 hours, se4_value/ (P10 over those hours): {top_year:>12,.0f}",
           *comp,
           f"  main case ({label(FLEX_MODE, pct_main)}, {'with' if rb else 'without'} rebound): V {yb['V_SEK']:,.0f}; "
           f"net at {C_LIST[0]:,}: {yb['net_%d_SEK' % C_LIST[0]]:,.0f}, at {C_LIST[1]:,}: {yb['net_%d_SEK' % C_LIST[1]]:,.0f}",
           ""]
    if FLEX_MODE == "firm_hourly":
        hdr += ["Days off 2025 used for the day types (Swedish public holidays"
                + (" + DAYS_OFF_EXTRA" if DAYS_OFF_EXTRA else "") + "); weekends are days off too:",
                "  " + ", ".join(f"{n} {d:%d %b}" for n, d in hol.items()),
                *([f"  extra: {', '.join(DAYS_OFF_EXTRA)}"] if DAYS_OFF_EXTRA else []),
                f"  Midsommarafton, julafton and nyårsafton are not public holidays and count as working days unless "
                f"added in DAYS_OFF_EXTRA.",
                "",
                f"Values behind each firm percentile (hours of the same month, hour of day and day type; "
                f"{MIN_VALUES_FLAG} is the flag limit; full table in firm_flex_by_hour_type.csv):",
                *firm_lines,
                (f"  FLAGGED: {len(flagged)} hour types rest on fewer than {MIN_VALUES_FLAG} values, e.g. {flagged[:4]}"
                 if flagged else f"  No hour type rests on fewer than {MIN_VALUES_FLAG} values."),
                f"  The firm level is estimated from the same month it is used in (a within-month estimate, not a forecast).",
                f"  Hours where the pool has no actual value still get the firm value of their hour type "
                f"(computed from the other hours of the type).",
                ""]
        if es_lines:
            hdr += [f"Expected saving (optional; overrun costs {OVERRUN_COST_FACTOR:g} x P_SUB = "
                    f"{OVERRUN_COST_FACTOR * sv.P_SUB:g} SEK per kW; binding hour type = hour of day and day type of the "
                    f"month's peak; actual flex values of that type; expected_saving_monthly.csv):", *es_lines, ""]
    hdr += ["Assumptions",
            f"  - The DSO's load has SE4's hourly shape and a {P_PEAK_MW:g} MW peak (SE4 scaled with the year's maximum, "
            "so the months keep their real differences).",
            "  - The DSO knows its peak hours in advance (perfect foresight): the result is an upper bound for the given load.",
            ("  - The pool can count on the firm flexibility of the hour type (P%d of the same hour of day and day type in "
             "the month); the actual hour-by-hour flexibility is the hindsight upper bound." % FIRM_PCT
             if FLEX_MODE == "firm_hourly" else
             f"  - The pool's actual {sv.YEAR} flexibility in each hour is available (hindsight upper bound)."),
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
