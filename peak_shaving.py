"""
peak_shaving.py -- peak shaving against a scenario DSO load with SE4's shape
(task_peak_shaving_se4.md; FlexAbility method, Power Circle 2025), with the
updates of 5 Dec 18:10 (firm flexibility per hour) and 5 Dec (endurance limit,
task_peak_shaving_endurance.md). Builds on the v3 run and se4_value.py;
se4_value/ is kept as it is.

We have no load curve for Öresundskraft, so the load here is a SCENARIO LOAD:
SE4's hourly shape scaled to a peak of P_PEAK_MW. It is not Öresundskraft's
real load. SE4 gives the timing and how peaky the top of the month is.

  load_h  = SE4_h * P_PEAK_MW / max over the year of SE4_h      (kW)
  S_m     = max of load_h in month m                             (subscription)
  flex_h  = the pool's flexibility above base in hour h, f = 1 (RQ1's hourly
            series, not a percentile)
  FLEX_MODE "actual":       the flexibility used in hour h is flex_h itself
                            (hindsight: an upper bound)
  FLEX_MODE "firm_hourly":  it is firm_flex_h = the FIRM_PCT percentile of the
                            pool's flex over all hours of the same month with
                            the same hour of day and the same day type
                            (working day = Mon-Fri excluding Swedish public
                            holidays and DAYS_OFF_EXTRA; weekend+holiday = the
                            rest).
  f * (flex used) is delivered.
  T       = S_m - dP                                              (new limit)
  A RUN is a sequence of consecutive shaved hours (load_h > T).
  dP is FEASIBLE if ALL of these hold:
   1. FLEX:      in every shaved hour f * flex_used_h >= load_h - T
   2. REBOUND:   after each run, E_run*(1+ALPHA) is recovered in the following
                 hours (at most MAX_RECOVERY_H of them), each taking at most
                 max(0, min(T - load_h, P99 pool load in the month - pool_load_h));
                 hours with no pool load value give no room. With SHARED_RECOVERY
                 the runs are processed in time order and the recovery energy of
                 each run is added to the load in the hours it uses, so a later
                 run (and a run that starts during an earlier run's recovery)
                 only sees the headroom that is left; hours of a later run give
                 no room. Without it each run is checked on its own.
   3. ENDURANCE: for every run, with F_peak = f * flex_used in the run's hour
                 with the largest required cut (load_h - T):
                    energy shaved in the run  <=  F_peak * E_SEASON_H[month]
                    length of the run         <=  MAX_RUN_H
                 (the pool can cut at full depth for E_SEASON_H hours; a cut
                 of half the depth counts like a full cut for half the time).
  dP_m    = the largest feasible dP. Conditions 2 and 3 are not necessarily
            monotone in dP, so dP is found by scanning down from the largest dP
            that condition 1 allows (bisection / closed form) in 1 kW steps until
            all conditions hold; the result is the exact largest feasible dP, and
            for the main case the script checks that every smaller dP is feasible
            too (monotone) and reports it if not.
  Binding condition per month: the condition(s) whose removal would allow a
            larger dP: "flex" if none, otherwise "rebound", "endurance" or both.
  V_m     = P_SUB * dP_m                                          (SEK, gross)
  E_m     = sum over shaved hours of (load_h - T)                 (kWh)
  C_m(c)  = E_m * c / 1000,  N_m(c) = V_m - C_m(c),  c = 3 300 and 10 000 SEK/MWh
Hours with no pool value in RQ1's series count as flex = 0 in the actual mode
(cautious); in the firm mode the firm value of the hour type is used.

Run from the folder where subscription_value.py was run, after that run:

    python peak_shaving.py

Output folder (the earlier runs are never overwritten):
  firm_hourly + ENDURANCE    peak_shaving/firm_endurance/   (main case)
  firm_hourly, no endurance  peak_shaving/firm_endurance_off/
  actual + ENDURANCE         peak_shaving/actual_endurance/
  actual, no endurance       peak_shaving/   (hindsight run, first run)
The 5 Dec 18:17 run in peak_shaving/firm/ is read (if it exists) for the check
that endurance off reproduces it.

Outputs: peak_shaving_table.tex, peak_shaving_monthly.csv,
sensitivity_peak_shaving.csv, fig_peak_shaving_example.pdf/.png,
fig_peak_shaving_value.pdf/.png, header.txt; firm mode also
firm_flex_by_hour_type.csv (and expected_saving_monthly.csv if EXPECTED_SAVING;
that file ignores endurance). Exit code 1 if any check FAILED. Deterministic.
The config is Fredrik's choice -- do not tune it to the result.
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
FLEX_MODE = "firm_hourly"        # "firm_hourly" (main case) | "actual" (hindsight upper bound)
FIRM_PCT = 10                    # main case; sensitivity FIRM_PCT_SENS
FIRM_PCT_SENS = [50]             # median
# Working days = Monday-Friday excluding Swedish public holidays (computed from the year) and
# DAYS_OFF_EXTRA. Midsommarafton, julafton and nyårsafton are not public holidays but de facto days off.
DAYS_OFF_EXTRA = ["2025-06-20", "2025-12-24", "2025-12-31"]
EXTRA_DAYS_NAMES = {"2025-06-20": "Midsommarafton", "2025-12-24": "Julafton", "2025-12-31": "Nyårsafton"}
MIN_VALUES_FLAG = 5              # flag an hour type resting on fewer values than this
MAIN_WITH_REBOUND = {"firm_hourly": True, "actual": False}   # rebound in the main case (per FLEX_MODE)

# ---- endurance (interviews: Ambidex, Customer B, Skye; shoulder months interpolated = assumption)
ENDURANCE = True                 # main case with the endurance limit; False = endurance off
E_SEASON_H = {11: 2.0, 12: 2.0, 1: 2.0, 2: 2.0, 3: 2.0,        # hours at full cut, Nov-Mar
              4: 1.5, 5: 1.5, 9: 1.5, 10: 1.5,                 # Apr, May, Sep, Oct (interpolated)
              6: 1.0, 7: 1.0, 8: 1.0}                          # Jun-Aug
MAX_RUN_H = 4                    # hard cap on the length of a run (h)
E_SHIFT_SENS = [-0.5, 0.5]       # sensitivity: all E_SEASON_H shifted by this many hours
MAX_RUN_SENS = [3, 6]            # sensitivity: MAX_RUN_H
EXAMPLE_MONTH = 11               # month of the example figure and the hand check
SHARED_RECOVERY = True           # rebound: runs are processed in time order and each run's recovery takes the headroom
                                 # that earlier runs' recovery left (True = main case). False = each run on its own
                                 # (the 5 Dec 18:17 rule; only for the reproduction check and one sensitivity row)

P_PEAK_MW = 100.0                # scenario load: SE4's shape scaled to this peak (main case)
P_PEAK_SENS = [50.0, 200.0]      # sensitivity (main settings)
F_MAIN = 1.0                     # main case f
F_HALF = 0.5                     # shown beside it (None = main case only)
C_LIST = [3300, 10000]           # SEK per MWh delivered
ALPHA = sv.ALPHA                 # extra energy to cool back down (v3: 0.10)
MAX_RECOVERY_H = sv.MAX_RECOVERY_H   # v3: 6
HEADROOM_PCT = sv.HEADROOM_PCT   # v3: 99 -> P99 of the pool's load in the month
TOP_N_UPPER = E.TOP_N            # the se4_value top-N hours
CONST_FLEX_TEST_KW = 500.0       # check: constant flex X in every hour gives dP = X (flex only)
EXAMPLE_DAYS = 7                 # length of the window in the example figure
EXPECTED_SAVING = False          # optional expected_saving_monthly.csv (firm mode; ignores endurance)
OVERRUN_COST_FACTOR = 2.0        # a kW of overrun costs this x P_SUB in that month
SAVING_STEP_KW = 10.0
# ======================================================================

if FLEX_MODE not in ("firm_hourly", "actual"):
    sys.exit(f"[peak_shaving] FLEX_MODE must be 'firm_hourly' or 'actual', not {FLEX_MODE!r}")
_BASE = os.path.join(sv.OUTPUT_DIR, "peak_shaving")
if FLEX_MODE == "firm_hourly":
    OUT_DIR = os.path.join(_BASE, "firm_endurance" if ENDURANCE else "firm_endurance_off")
else:
    OUT_DIR = os.path.join(_BASE, "actual_endurance") if ENDURANCE else _BASE
PREV_FIRM_CSV = os.path.join(_BASE, "firm", "peak_shaving_monthly.csv")    # the 5 Dec 18:17 run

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
    return {"Nyårsdagen": dt.date(y, 1, 1), "Trettondedag jul": dt.date(y, 1, 6), "Långfredagen": e - td(days=2),
            "Påskdagen": e, "Annandag påsk": e + td(days=1), "Första maj": dt.date(y, 5, 1),
            "Kristi himmelsfärds dag": e + td(days=39), "Sveriges nationaldag": dt.date(y, 6, 6),
            "Pingstdagen": e + td(days=49), "Midsommardagen": mid, "Alla helgons dag": allh,
            "Juldagen": dt.date(y, 12, 25), "Annandag jul": dt.date(y, 12, 26)}


def day_types(idx, days_off):
    """working_day = Monday-Friday and not a day off; weekend_holiday = the rest."""
    off = set(pd.Timestamp(d).normalize() for d in days_off)
    d = pd.DatetimeIndex(idx).normalize()
    is_off = (idx.dayofweek >= 5) | d.isin(off)
    return np.where(is_off, OFF, WORK)


# ---------------------------------------------------------------- firm flexibility
def hour_type_stats(flex_s, days_off):
    """Per (month, day type, hour of day): the pool's actual flex values grouped."""
    s = flex_s.dropna()
    df = pd.DataFrame({"v": s.values, "month": s.index.month, "dtype": day_types(s.index, days_off),
                       "hour": s.index.hour})
    return df.groupby(["month", "dtype", "hour"])["v"], df


def firm_flex(idx_all, flex_s, pct, days_off):
    """firm_flex_h for every hour of idx_all: the pct percentile of flex_s over the hours of the same month,
    hour of day and day type. Returns (Series on idx_all, n values per hour, group maximum per hour)."""
    g, _ = hour_type_stats(flex_s, days_off)
    q, n, mx = g.quantile(pct / 100), g.size(), g.max()
    keys = pd.MultiIndex.from_arrays([idx_all.month, day_types(idx_all, days_off), idx_all.hour])
    return (pd.Series(q.reindex(keys).to_numpy(), index=idx_all),
            pd.Series(n.reindex(keys).to_numpy(), index=idx_all),
            pd.Series(mx.reindex(keys).to_numpy(), index=idx_all))


# ---------------------------------------------------------------- endurance parameters
def endur(shift=0.0, max_run=None):
    """Endurance parameters: E = hours at full cut per month, N = longest run (h)."""
    return dict(E={m: max(0.0, h + shift) for m, h in E_SEASON_H.items()}, N=MAX_RUN_H if max_run is None else max_run)


def ekey(en):
    return None if en is None else (tuple(sorted(en["E"].items())), en["N"])


def month_ranges(ms):
    """{11,12,1,2,3} -> 'Nov--Mar'; {4,5,9,10} -> 'Apr, May, Sep, Oct' (LaTeX dashes)."""
    ms = set(ms)
    runs_, seen = [], set()
    for m in range(1, 13):
        if m in ms and m not in seen and ((m - 2) % 12 + 1) not in ms:
            r, k = [m], m
            while (k % 12 + 1) in ms and (k % 12 + 1) != m:
                k = k % 12 + 1
                r.append(k)
            seen |= set(r)
            runs_.append(r)
    if not runs_:
        runs_ = [sorted(ms)]
    parts = [f"{MONTHS[r[0] - 1]}--{MONTHS[r[-1] - 1]}" if len(r) >= 3 else ", ".join(MONTHS[i - 1] for i in r)
             for r in runs_]
    return ", ".join(parts)


def endurance_text(en):
    by = {}
    for m, h in en["E"].items():
        by.setdefault(h, []).append(m)
    groups = [f"{h:g}\\,h ({month_ranges(ms)})" for h, ms in sorted(by.items(), key=lambda kv: -kv[0])]
    s = groups[0] if len(groups) == 1 else ", ".join(groups[:-1]) + " and " + groups[-1]
    return f"an endurance limit of {s} at full cut, at most {en['N']}\\,h per run"


# ---------------------------------------------------------------- data
class Ctx:
    """Hourly arrays on the pool clock for one scenario load and one flexibility rule."""
    pass


def make_ctx(se4c, flex_used, flex_actual, pool_load, p_peak_mw, shared=True):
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
    c.shared = shared
    c.cache = {}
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


# ---------------------------------------------------------------- the three conditions
def rebound_ok(c, m, rs, T):
    """Condition 2: every run's E_run*(1+ALPHA) is recovered within MAX_RECOVERY_H following hours. With c.shared the
    runs are taken in time order and the room used by one run's recovery is not available to the next."""
    pmax = c.pmax.get(m, np.nan)
    used = {}
    for r in rs:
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
            if c.shared:
                room = max(0.0, room - used.get(p, 0.0))
            take = min(need, room)
            need -= take
            if c.shared and take > 0:
                used[p] = used.get(p, 0.0) + take
        if need > tol:
            return False
    return True


def rebound_indep(c, m, Sm, dP, f):
    """Independent check of the shared-recovery rebound rule, written as described: process the runs in time order and
    ADD each run's recovery energy to the load and the pool load of the hours it uses before the next run is checked.
    Returns True if every run recovers (flex is not checked here)."""
    T = Sm - dP
    pmax = c.pmax.get(m, np.nan)
    ld, pl = c.load.copy(), c.pool_load.copy()
    for x in run_table(c, m, Sm, dP, f, None):
        need = x["energy"] * (1 + ALPHA)
        last = c.th[x["pos"][-1]]
        for k in range(1, MAX_RECOVERY_H + 1):
            p = c.pos.get(last + k)
            if need <= 1e-9 * max(1.0, x["energy"]):
                break
            if p is None or not np.isfinite(ld[p]) or not np.isfinite(pl[p]) or not np.isfinite(pmax):
                continue
            take = min(need, max(0.0, min(T - ld[p], pmax - pl[p])))
            ld[p] += take
            pl[p] += take
            need -= take
        if need > 1e-9 * max(1.0, x["energy"]):
            return False
    return True


def endurance_ok(c, m, rs, T, f, en):
    """Condition 3: run energy <= F_peak * E_season(m) and run length <= MAX_RUN_H, for every run."""
    for r in rs:
        if len(r) > en["N"]:
            return False
        ex = c.load[r] - T
        k = int(np.argmax(ex))
        if float(ex.sum()) > f * c.flex[r[k]] * en["E"][m] + TOL:
            return False
    return True


def feasible(c, m, Sm, dP, f, rb, en=None):
    T, sp = shaved(c, m, Sm, dP)
    if len(sp) == 0:
        return True
    if np.any(f * c.flex[sp] < c.load[sp] - T - TOL):               # condition 1
        return False
    if not rb and en is None:
        return True
    rs = runs(c, sp)
    if en is not None and not endurance_ok(c, m, rs, T, f, en):
        return False
    if rb and not rebound_ok(c, m, rs, T):
        return False
    return True


def stats(c, m, Sm, dP):
    """Hours, energy, longest run and the shaved hours for the limit Sm - dP."""
    T, sp = shaved(c, m, Sm, dP)
    rs = runs(c, sp)
    return dict(T=T, n=len(sp), E=float((c.load[sp] - T).sum()) if len(sp) else 0.0,
                run=max((len(r) for r in rs), default=0), hours=[c.index[p] for p in sp], pos=sp, runs=rs)


def run_table(c, m, Sm, dP, f, en_ref):
    """The runs for the limit Sm - dP, built hour by hour (independent of runs()): start, length, energy,
    F_peak (f x flex used in the hour with the largest required cut), limit F_peak x E_season (NaN if en_ref is None)."""
    T = Sm - dP
    out, cur = [], []
    for p in c.ids[m]:
        if c.load[p] > T + 1e-9:
            if cur and c.th[p] == c.th[cur[-1]] + 1:
                cur.append(int(p))
            else:
                if cur:
                    out.append(cur)
                cur = [int(p)]
        elif cur:
            out.append(cur)
            cur = []
    if cur:
        out.append(cur)
    rows = []
    for r in out:
        ex = [c.load[p] - T for p in r]
        k = max(range(len(r)), key=lambda i: ex[i])
        fp = f * c.flex[r[k]]
        lim = fp * en_ref["E"][m] if en_ref is not None else np.nan
        e = float(sum(ex))
        rows.append(dict(start=c.index[r[0]], n=len(r), energy=e, f_peak=fp, limit=lim, pos=r,
                         ratio=(e / lim if lim and lim > 0 else (np.inf if e > 0 and en_ref is not None else np.nan)),
                         len_ratio=(len(r) / en_ref["N"] if en_ref is not None else np.nan)))
    return rows


# ---------------------------------------------------------------- solving a month
def flex_solve(c, m, f):
    """Largest dP allowed by condition 1 alone: closed form, bisection cross-check."""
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
        if feasible(c, m, Sm, mid, f, False, None):
            lo = mid
        else:
            hi = mid
    return dict(S=Sm, dP_flex=lo, closed=closed, bind=ids[k])


def combo(c, m, Sm, f, rb, en, dP_flex):
    """Largest feasible dP for the conditions {1, +2 if rb, +3 if en}: scan down from the dP that is certain to be
    too large (never infeasible-by-nesting) until everything holds. Exact whether or not feasibility is monotone."""
    if not rb and en is None:
        return dP_flex
    key = (m, f, rb, ekey(en))
    if key in c.cache:
        return c.cache[key]
    if en is None or not rb:
        start = dP_flex
    else:
        start = combo(c, m, Sm, f, True, None, dP_flex)
        other = c.cache.get((m, f, False, ekey(en)))
        if other is not None:
            start = min(start, other)
    k = start
    while k > 0 and not feasible(c, m, Sm, k, f, rb, en):
        k -= 1
    c.cache[key] = k
    return k


def solve_month(c, m, f, en, rb_main, full=False):
    """dP for the main combination (rebound rb_main, endurance en) and, if full, all four combinations."""
    fs = flex_solve(c, m, f)
    if fs is None:
        return None
    Sm, d0 = fs["S"], fs["dP_flex"]
    use_en = en is not None
    want = {(False, False), (rb_main, use_en), (rb_main, False)}
    if full:
        want |= {(False, False), (True, False)} | ({(False, True), (True, True)} if use_en else set())
    a = {}
    for rb, e_ in sorted(want):
        a[(rb, e_)] = combo(c, m, Sm, f, rb, en if e_ else None, d0)
    if not use_en:                                   # endurance off: the (.., True) keys equal the (.., False) ones
        for rb in (False, True):
            if (rb, False) in a:
                a[(rb, True)] = a[(rb, False)]
    out = dict(m=m, S=Sm, dP=a, closed=fs["closed"], dP_flex=d0, bind=fs["bind"], f=f)
    if full and use_en:                              # which endurance limit binds: remove each in turn
        out["dP_nocap"] = combo(c, m, Sm, f, rb_main, dict(E=en["E"], N=10 ** 6), d0)
        out["dP_noenergy"] = combo(c, m, Sm, f, rb_main, dict(E={k: 1e9 for k in en["E"]}, N=en["N"]), d0)
    return out


def binding(a, rb, use_en):
    """The condition(s) whose removal would allow a larger dP; 'flex' if none."""
    base = a[(rb, use_en)]
    out = []
    if rb and a.get((False, use_en), base) > base:
        out.append("rebound")
    if use_en and a.get((rb, False), base) > base:
        out.append("endurance")
    if not out and base < a[(False, False)]:
        return "joint"
    return "+".join(out) or "flex"


def safe_dP(c, m, Sm, dP, f, rb, en):
    """Largest k <= dP such that every dP' in 1..k is feasible (equals dP when feasibility is monotone up to dP)."""
    if not rb and en is None:
        return dP
    k = 0
    while k < dP and feasible(c, m, Sm, k + 1, f, rb, en):
        k += 1
    return k


def month_row(c, r, f, rb, en, full=False):
    m, Sm = r["m"], r["S"]
    use_en = en is not None
    a = r["dP"]
    dm, dn = a[(rb, use_en)], a[(rb, False)]
    st, sn = stats(c, m, Sm, dm), stats(c, m, Sm, dn)
    rt = run_table(c, m, Sm, dm, f, en)
    b = r["bind"]
    bnd = binding(a, rb, use_en) if (use_en or rb) and len(a) >= 3 else ""
    el = ""
    if use_en and "dP_nocap" in r and "endurance" in bnd:
        cap_h, en_h = r["dP_nocap"] > dm, r["dP_noenergy"] > dm
        el = "both" if (cap_h and en_h) else "cap" if cap_h else "energy" if en_h else "joint"
    tr, tl, tight_lim = np.nan, np.nan, ""
    if use_en and rt:
        x = max(rt, key=lambda y: max(np.nan_to_num(y["ratio"]), np.nan_to_num(y["len_ratio"])))
        tr, tl = x["ratio"], x["len_ratio"]
        tight_lim = "energy" if tr > tl + 1e-9 else "cap" if tl > tr + 1e-9 else "equal"
    safe = safe_dP(c, m, Sm, dm, f, rb, en) if full else np.nan
    row = dict(month=MONTHS[m - 1], month_no=m, S_m_kW=Sm, T_kW=st["T"], dP_kW=dm, binding=bnd,
               endurance_limit_binding=el,
               hours_shaved=st["n"], longest_run_h=st["run"], energy_kWh=st["E"], V_SEK=sv.P_SUB * dm,
               dP_safe_kW=safe, dP_minus_safe_kW=(dm - safe) if full else np.nan,
               dP_flex_only_kW=a[(False, False)], dP_no_rebound_kW=a.get((False, use_en), np.nan),
               dP_no_endurance_kW=dn, hours_no_endurance=sn["n"], longest_run_no_endurance_h=sn["run"],
               energy_no_endurance_kWh=sn["E"], V_no_endurance_SEK=sv.P_SUB * dn,
               n_runs=len(rt),
               tightest_run_energy_ratio=tr, tightest_run_length_ratio=tl, tighter_limit=tight_lim,
               runs="; ".join(f"{x['start']:%m-%d %H}h x{x['n']} E={x['energy']:.0f} "
                              f"Fpeak*E={x['limit']:.0f}" if use_en else f"{x['start']:%m-%d %H}h x{x['n']} E={x['energy']:.0f}"
                              for x in rt),
               binding_date=c.index[b].strftime("%Y-%m-%d"), binding_hour=int(c.index[b].hour),
               binding_flex_kW=float(c.flex[b]), binding_flex_actual_kW=float(c.flex_act[b]),
               binding_load_kW=float(c.load[b]),
               shaved_hours=" ".join(h.strftime("%m-%d %H") for h in st["hours"]))
    for cc in C_LIST:
        row[f"net_{cc}_SEK"] = row["V_SEK"] - row["energy_kWh"] * cc / 1000
    return row


def year_totals(d):
    out = dict(dP_mean_kW=d["dP_kW"].mean(), V_SEK=d["V_SEK"].sum(), hours_shaved=int(d["hours_shaved"].sum()),
               longest_run_h=int(d["longest_run_h"].max()), energy_kWh=d["energy_kWh"].sum())
    for cc in C_LIST:
        out[f"net_{cc}_SEK"] = d[f"net_{cc}_SEK"].sum()
    return out


def run_case(c, f, en, rb, full=False):
    """12 monthly rows for one scenario load, f, endurance parameters (None = off) and rebound flag."""
    rows, sol = [], {}
    for m in range(1, 13):
        r = solve_month(c, m, f, en, rb, full=full)
        if r is None:
            continue
        sol[m] = r
        rows.append(month_row(c, r, f, rb, en, full=full))
    return pd.DataFrame(rows), sol


def holes(c, m, Sm, k, f, rb, en):
    """dP values in 0..k (1 kW) that are infeasible although k is feasible: 0 means monotone up to k."""
    return [d for d in range(0, k + 1) if not feasible(c, m, Sm, d, f, rb, en)]


def brute_end_only(c, m, f, en, d0):
    """Independent check of the flex+endurance dP: largest dP, scanning down from the flex limit, whose runs
    (built by run_table) satisfy condition 1 and both endurance conditions."""
    Sm = float(c.load[c.ids[m]].max())
    for d in range(d0, -1, -1):
        rt = run_table(c, m, Sm, d, f, en)
        if all(f * c.flex[p] >= c.load[p] - (Sm - d) - TOL for x in rt for p in x["pos"]) and \
                all(x["energy"] <= x["limit"] + TOL and x["n"] <= en["N"] for x in rt):
            return d
    return 0


# ---------------------------------------------------------------- expected saving (optional)
def expected_saving(c, f, days_off):
    """Per month: the binding hour type (hour of day and day type of the month's peak), the empirical values F of
    f x actual flex in that type, E_saving(dP) = P_SUB*dP - k*P_SUB*mean(max(0, dP - F)) for dP = 0..max(F).
    Ignores endurance."""
    rows = []
    dts_all = day_types(c.index, days_off)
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


def tex_table(path, d1, dh, rb, en, n_sites, mode, pct):
    body = []
    for r in d1.itertuples():
        mo = r.month + ("$^{a}$" if r.month in SUMMER else "")
        cells = [fmt(r.dP_kW), r.binding.replace("+", " + ") or "--", fmt(r.hours_shaved), fmt(r.longest_run_h),
                 fmt(r.energy_kWh), fmt(r.V_SEK)] + [fmt(getattr(r, f"net_{cc}_SEK")) for cc in C_LIST]
        body.append(f"{mo} & " + " & ".join(cells) + r" \\")

    def tot(d):
        y = year_totals(d)
        return [fmt(y["dP_mean_kW"]), "--", fmt(y["hours_shaved"]), fmt(y["longest_run_h"]), fmt(y["energy_kWh"]),
                fmt(y["V_SEK"])] + [fmt(y[f"net_{cc}_SEK"]) for cc in C_LIST]
    body += [r"\midrule", "Year & " + " & ".join(tot(d1)) + r" \\"]
    if dh is not None:
        body.append(rf"$f = {F_HALF:g}$, year & " + " & ".join(tot(dh)) + r" \\")
    head = ("Month & $\\Delta P$ & Binding & Hours & Longest & Energy & $V$ & "
            f"Net at {C_LIST[0]:,} & Net at {C_LIST[1]:,} \\\\\n".replace(",", r"\,") +
            r" & (kW) & condition & shaved & run (h) & (kWh) & (SEK) & (SEK) & (SEK) \\")
    days = {"all": "all days", "weekday": "weekdays", "weekend": "weekends"}[sv.DAYS]
    flex_txt = (rf"firm flexibility per hour: P{pct} of the pool's flexibility over the same hour of day and day "
                r"type (working day / weekend and holiday) in the month" if mode == "firm_hourly"
                else "the pool's actual flexibility in each hour (hindsight, upper bound)")
    basis = ("with rebound" if rb else "without rebound") + (f" and {endurance_text(en)}" if en is not None else "")
    cap = (rf"Peak shaving against a scenario load with SE4's shape scaled to a {P_PEAK_MW:g}\,MW peak (not "
           rf"Öresundskraft's load): the largest cut $\Delta P$ of each month's maximum that the pool can cover in "
           rf"every hour above the new limit, using {flex_txt}; {sv.BLOCK_H}-hour blocks, {days}, "
           rf"{n_sites or 'the'} sites, $f = {F_MAIN:g}$. Everything from $\Delta P$ to the right is {basis}. "
           rf"$V = p_{{\mathrm{{sub}}}}\Delta P$ with $p_{{\mathrm{{sub}}}} = {sv.P_SUB:g}$\,SEK/kW per month; "
           r"net = $V$ minus the delivered energy at the price in the heading (SEK/MWh). Binding condition: the "
           r"condition whose removal would allow a larger $\Delta P$ (flex = the firm flexibility in the peak hour). "
           r"Year: sums for hours, kWh and SEK, mean for kW, maximum for the longest run.")
    tex = [r"\begin{table}[htbp]", r"\centering", r"\small", r"\setlength{\tabcolsep}{2.5pt}",
           rf"\caption{{{cap}}}",
           r"\label{tab:peak_shaving" + (("_firm" if mode == "firm_hourly" else "") + ("_endurance" if en is not None else "")) + "}",
           r"\begin{tabular}{lrlrrrrrr}", r"\toprule", head, r"\midrule", *body, r"\bottomrule", r"\end{tabular}",
           r"\par\smallskip\footnotesize $^{a}$ June--August: lower bounds for the solar sites (SE4's highest hours "
           r"fall at midday, when the solar panels lower the net load of the PV sites).",
           r"\end{table}"]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(tex) + "\n")


def fig_example(path_stem, c, d1, m, f, rb, en, mode, pct):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    row = d1[d1["month_no"] == m].iloc[0]
    Sm, dP, dN = float(row["S_m_kW"]), int(row["dP_kW"]), int(row["dP_no_endurance_kW"])
    T, TN = Sm - dP, Sm - dN
    ids = c.ids[m]
    rt = run_table(c, m, Sm, dP, f, en)
    rtn = run_table(c, m, Sm, dN, f, en)
    # the run that binds: the tightest run of the main case (else the longest run without endurance)
    if rt and en is not None:
        bind_run = max(rt, key=lambda x: max(np.nan_to_num(x["ratio"]), np.nan_to_num(x["len_ratio"])))
    elif rtn:
        bind_run = max(rtn, key=lambda x: x["energy"])
    else:
        bind_run = None
    if bind_run is not None:
        centre = bind_run["start"].normalize()
    else:
        centre = c.index[ids[int(np.argmax(c.load[ids]))]].normalize()
    m0, m1 = c.index[ids[0]].normalize(), c.index[ids[-1]].normalize() + pd.Timedelta(days=1)
    start = min(max(centre - pd.Timedelta(days=3), m0), m1 - pd.Timedelta(days=EXAMPLE_DAYS))
    end = start + pd.Timedelta(days=EXAMPLE_DAYS)
    w = (c.index >= start) & (c.index < end)
    t, load = c.index[w], c.load[w]
    act, used = f * np.nan_to_num(c.flex_act[w]), f * c.flex[w]
    req = np.where(load > T, load - T, np.nan)
    lo_y = Sm - max(15 * max(dP, dN), 0.08 * Sm)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.4, 5.6), sharex=True, gridspec_kw=dict(height_ratios=[3, 1.6]))
    a1.step(t, load / 1000, where="post", color="#1f3a5f", lw=1.2, label="Scenario load (SE4's shape)")
    if dN > dP:
        a1.fill_between(t, TN / 1000, load / 1000, where=load > TN, step="post", color="#f1b6b3", alpha=0.9,
                        label="Shaved without endurance limit")
        a1.axhline(TN / 1000, color="#e08a85", ls=":", lw=1.1, label=f"Limit without endurance = {TN / 1000:,.2f} MW")
    a1.fill_between(t, T / 1000, load / 1000, where=load > T, step="post", color="#d9534f", alpha=0.9,
                    label="Shaved (main case)")
    a1.axhline(Sm / 1000, color="grey", ls="--", lw=1, label=f"Old level $S_m$ = {Sm / 1000:,.2f} MW")
    a1.axhline(T / 1000, color="#d9534f", ls="--", lw=1, label=f"New limit $T$ = {T / 1000:,.2f} MW")
    a1.set_ylim(lo_y / 1000, (Sm + 0.08 * (Sm - lo_y)) / 1000)
    a1.set_ylabel(f"Load (MW); axis starts at {lo_y / 1000:,.1f} MW")
    a1.set_title(f"{MONTHS[m - 1]}: cut of the month's peak by {dP:,} kW"
                 + (f" (without endurance limit {dN:,} kW)" if en is not None else "")
                 + f"\n{'with' if rb else 'without'} rebound, f = {f:g}, scenario load with SE4's shape, peak "
                   f"{P_PEAK_MW:g} MW", fontsize=9, pad=48)
    a1.legend(frameon=False, fontsize=7, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
    a2.bar(t, act, width=1 / 24, align="edge", color="#b9cde5", label=r"$f \cdot flex_h$ (actual)")
    if mode == "firm_hourly":
        a2.step(list(t) + [t[-1] + pd.Timedelta(hours=1)], list(used) + [used[-1]], where="post", color="#1f3a5f",
                lw=1.3, label=rf"$f \cdot firm\_flex_h$ (P{pct}, same hour and day type)")
    a2.plot(t + pd.Timedelta(minutes=30), req, "o", ms=3.5, color="#d9534f", label=r"required: load $-$ $T$")
    if bind_run is not None and start <= bind_run["start"] < end:
        a2.axvspan(bind_run["start"], bind_run["start"] + pd.Timedelta(hours=bind_run["n"]), color="#d9534f", alpha=0.12,
                   lw=0)
    a2.set_ylabel("kW")
    top = max(np.nanmax(act), np.nanmax(used), np.nanmax(np.nan_to_num(req)) if np.isfinite(req).any() else 0.0)
    a2.set_ylim(0, 1.5 * top if top > 0 else 1.0)
    a2.legend(frameon=False, fontsize=7.5, loc="upper left", ncol=2)
    a2.set_xlim(start, end)
    for a in (a1, a2):
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
        a.grid(axis="y", lw=0.4, alpha=0.5)
    a2.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%d %b"))
    note = ""
    if bind_run is not None and en is not None:
        note = (f"Binding run (shaded): {bind_run['start']:%d %b %H}:00, {bind_run['n']} h, energy {bind_run['energy']:,.0f} kWh; "
                f"limit $F_{{peak}}$ x $E_{{season}}$ = {bind_run['f_peak']:,.0f} kW x {en['E'][m]:g} h = {bind_run['limit']:,.0f} kWh "
                f"(energy/limit {bind_run['ratio']:.2f}); length {bind_run['n']} of at most {en['N']} h.")
    elif bind_run is not None:
        note = (f"Longest run without endurance limit: {bind_run['start']:%d %b %H}:00, {bind_run['n']} h, "
                f"energy {bind_run['energy']:,.0f} kWh.")
    if note:
        fig.text(0.01, 0.005, note, fontsize=7, ha="left", va="bottom")
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    fig.savefig(path_stem + ".pdf")
    fig.savefig(path_stem + ".png", dpi=200)
    plt.close(fig)


def fig_value(path_stem, series):
    """series = [(label, values by month 1..12, colour, hatch)]."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x = np.arange(12)
    wd = 0.8 / len(series)
    fig, ax = plt.subplots(figsize=(7.6, 3.9))
    for i, (label, vals, colour, hatch) in enumerate(series):
        ax.bar(x - 0.4 + wd * (i + 0.5), vals, wd, color=colour, edgecolor="#555555" if hatch else "none",
               lw=0.5, hatch=hatch, label=label)
    ax.set_xticks(x)
    ax.set_xticklabels(MONTHS)
    ax.set_ylabel("Value of lower subscription (SEK per month)")
    ax.set_xlim(-0.6, 11.6)
    ymax = max(float(np.nanmax(v)) for _, v, _, _ in series)
    ax.set_ylim(0, 1.3 * ymax if ymax > 0 else 1.0)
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
    en_main = endur() if ENDURANCE else None
    use_en = en_main is not None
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
    DAYS_OFF_OLD = sorted(set(hol.values()))                                     # as in the 5 Dec 18:17 run
    DAYS_OFF = sorted(set(hol.values()) | {dt.date.fromisoformat(d) for d in DAYS_OFF_EXTRA})
    doffs = {"new": DAYS_OFF, "old": DAYS_OFF_OLD}

    # pool load (for the rebound condition): the same site series as v3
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
    firm_cache, ctxs, cases = {}, {}, {}

    def firm(pct, dk="new"):
        if (pct, dk) not in firm_cache:
            firm_cache[(pct, dk)] = firm_flex(idx_all, flex1, pct, doffs[dk])
        return firm_cache[(pct, dk)]

    def ctx(mode, pct, pp, dk="new", shared=None):
        shared = SHARED_RECOVERY if shared is None else shared
        key = (mode, pct if mode == "firm_hourly" else None, pp, dk if mode == "firm_hourly" else "new", shared)
        if key not in ctxs:
            used = firm(pct, dk)[0] if mode == "firm_hourly" else flex1
            ctxs[key] = make_ctx(se4c, used, flex1, pool_load, pp, shared)
        return ctxs[key]

    def case(mode, pct, pp, f, en, rb_, full=False, dk="new", shared=None):
        shared = SHARED_RECOVERY if shared is None else shared
        key = (mode, pct if mode == "firm_hourly" else None, pp, f, ekey(en), rb_, full, dk, shared)
        if key not in cases:
            cases[key] = run_case(ctx(mode, pct, pp, dk, shared), f, en, rb_, full=full)
        return cases[key]

    c = ctx(FLEX_MODE, pct_main, P_PEAK_MW)
    res = {f_: case(FLEX_MODE, pct_main, P_PEAK_MW, f_, en_main, rb, full=True) for f_ in fs}
    d1, sol1 = res[F_MAIN]
    dh = res[F_HALF][0] if F_HALF is not None else None
    sol_h = res[F_HALF][1] if F_HALF is not None else None
    y1 = year_totals(d1)
    tex_table(os.path.join(OUT_DIR, "peak_shaving_table.tex"), d1, dh, rb, en_main, n_sites, FLEX_MODE, pct_main)

    # ---- monthly csv (f = 1, then the f = 0.5 columns)
    def tidy(d, suffix):
        o = d.drop(columns=["month_no"]).copy()
        for k in o.columns:
            if k.endswith(("_kW", "_kWh", "_SEK")):
                o[k] = o[k].round(2 if k.endswith(("_kW", "_kWh")) else 0)
        for k in ("tightest_run_energy_ratio", "tightest_run_length_ratio"):
            if k in o:
                o[k] = o[k].round(3)
        return o if not suffix else o.drop(columns=["month"]).add_suffix(suffix)
    out = tidy(d1, "")
    if dh is not None:
        out = pd.concat([out, tidy(dh, f"_f{F_HALF:g}")], axis=1)
    yrow = {"month": "Year"}
    for k, v in year_totals(d1).items():
        yrow[{"dP_mean_kW": "dP_kW"}.get(k, k)] = round(v, 2)
    for k, v in {"dP_flex_only_kW": d1["dP_flex_only_kW"].mean(), "dP_no_rebound_kW": d1["dP_no_rebound_kW"].mean(),
                 "dP_no_endurance_kW": d1["dP_no_endurance_kW"].mean(), "V_no_endurance_SEK": d1["V_no_endurance_SEK"].sum(),
                 "hours_no_endurance": d1["hours_no_endurance"].sum(),
                 "energy_no_endurance_kWh": d1["energy_no_endurance_kWh"].sum()}.items():
        yrow[k] = round(v, 2)
    if dh is not None:
        for k, v in year_totals(dh).items():
            yrow[{"dP_mean_kW": "dP_kW"}.get(k, k) + f"_f{F_HALF:g}"] = round(v, 2)
        for k in ("dP_flex_only_kW", "dP_no_rebound_kW", "dP_no_endurance_kW"):
            yrow[f"{k}_f{F_HALF:g}"] = round(dh[k].mean(), 2)
        yrow[f"V_no_endurance_SEK_f{F_HALF:g}"] = round(dh["V_no_endurance_SEK"].sum(), 2)
    yrow["dP_safe_kW"] = round(d1["dP_safe_kW"].mean(), 2)
    yrow["dP_minus_safe_kW"] = round(d1["dP_minus_safe_kW"].mean(), 2)
    if dh is not None:
        yrow[f"dP_safe_kW_f{F_HALF:g}"] = round(dh["dP_safe_kW"].mean(), 2)
        yrow[f"dP_minus_safe_kW_f{F_HALF:g}"] = round(dh["dP_minus_safe_kW"].mean(), 2)
    out = pd.concat([out, pd.DataFrame([yrow])], ignore_index=True)
    for k, v in dict(FLEX_MODE=FLEX_MODE, FIRM_PCT=pct_main, P_PEAK_MW=P_PEAK_MW, F_SHARE=F_MAIN, BLOCK_H=sv.BLOCK_H,
                     POOL=sv.POOL, P_SUB=sv.P_SUB, ALPHA=ALPHA, MAX_RECOVERY_H=MAX_RECOVERY_H,
                     HEADROOM_PCT=HEADROOM_PCT, REBOUND="on" if rb else "off",
                     SHARED_RECOVERY="on" if SHARED_RECOVERY else "off",
                     ENDURANCE="on" if use_en else "off", MAX_RUN_H=en_main["N"] if use_en else "",
                     E_SEASON_H=("/".join(f"{MONTHS[m - 1]}={en_main['E'][m]:g}" for m in range(1, 13)) if use_en else "")
                     ).items():
        out[k] = v
    out.to_csv(os.path.join(OUT_DIR, "peak_shaving_monthly.csv"), **w)

    # ---- sensitivity (main settings varied one at a time), f = 0.5 and 1
    scen = [dict(name="main", mode=FLEX_MODE, pct=pct_main, pp=P_PEAK_MW, en=en_main, rb=rb)]
    if use_en:
        for s_ in E_SHIFT_SENS:
            scen.append(dict(name=f"E_SEASON_H {s_:+g} h", mode=FLEX_MODE, pct=pct_main, pp=P_PEAK_MW,
                             en=endur(shift=s_), rb=rb))
        for n_ in MAX_RUN_SENS:
            scen.append(dict(name=f"MAX_RUN_H {n_}", mode=FLEX_MODE, pct=pct_main, pp=P_PEAK_MW,
                             en=endur(max_run=n_), rb=rb))
        scen.append(dict(name="endurance off", mode=FLEX_MODE, pct=pct_main, pp=P_PEAK_MW, en=None, rb=rb))
    if rb:
        scen.append(dict(name="rebound off", mode=FLEX_MODE, pct=pct_main, pp=P_PEAK_MW, en=en_main, rb=False))
    if rb:
        scen.append(dict(name="shared recovery off", mode=FLEX_MODE, pct=pct_main, pp=P_PEAK_MW, en=en_main, rb=rb,
                         shared=not SHARED_RECOVERY))
    for pp in P_PEAK_SENS:
        scen.append(dict(name=f"P_PEAK {pp:g} MW", mode=FLEX_MODE, pct=pct_main, pp=pp, en=en_main, rb=rb))
    if FLEX_MODE == "firm_hourly":
        for p_ in FIRM_PCT_SENS:
            scen.append(dict(name=f"firm P{p_}", mode="firm_hourly", pct=p_, pp=P_PEAK_MW, en=en_main, rb=rb))
        scen.append(dict(name="actual flex (hindsight)", mode="actual", pct=None, pp=P_PEAK_MW, en=en_main, rb=rb))
    rows = []
    for s_ in scen:
        for f_ in sorted({F_HALF, F_MAIN} - {None}):
            dd = case(s_["mode"], s_["pct"], s_["pp"], f_, s_["en"], s_["rb"], shared=s_.get("shared"))[0]
            y = year_totals(dd)
            rows.append(dict(scenario=s_["name"], FLEX_MODE=s_["mode"], FIRM_PCT=s_["pct"], P_PEAK_MW=s_["pp"],
                             F_SHARE=f_, rebound="on" if s_["rb"] else "off",
                             shared_recovery="on" if (SHARED_RECOVERY if s_.get("shared") is None else s_["shared"]) else "off",
                             endurance="on" if s_["en"] is not None else "off",
                             E_SEASON_SHIFT_H=(round(s_["en"]["E"][1] - E_SEASON_H[1], 2) if s_["en"] is not None else ""),
                             MAX_RUN_H=s_["en"]["N"] if s_["en"] is not None else "",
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

    def by_month(d, col):
        return d.set_index("month_no")[col].reindex(range(1, 13)).values
    lab = ("firm P%d" % pct_main) if FLEX_MODE == "firm_hourly" else "actual flex"
    reb = "rebound" if rb else "no rebound"
    ser = [("Firm level around the clock (value table)", v_all, "#b9cde5", None),
           (f"Peak shaving, {lab}, {reb}, without endurance limit", by_month(d1, "V_no_endurance_SEK"), "#5b86b8", None)]
    if use_en:
        ser.append((f"Peak shaving, {lab}, {reb}, with endurance limit (main)", by_month(d1, "V_SEK"), "#1f3a5f", None))
    fig_value(os.path.join(OUT_DIR, "fig_peak_shaving_value"), ser)
    m_ex = EXAMPLE_MONTH if EXAMPLE_MONTH in sol1 else int(d1.assign(x=d1["V_no_endurance_SEK"] - d1["V_SEK"])
                                                          .sort_values("x").iloc[-1]["month_no"])
    fig_example(os.path.join(OUT_DIR, "fig_peak_shaving_example"), c, d1, m_ex, F_MAIN, rb, en_main, FLEX_MODE, pct_main)

    # ---- firm flexibility tables (firm mode)
    firm_lines, flagged = [], []
    if FLEX_MODE == "firm_hourly":
        g, dfv = hour_type_stats(flex1, DAYS_OFF)
        tab = pd.DataFrame({"n_values": g.size(), "flex_P10_kW": g.quantile(0.10), "flex_P50_kW": g.quantile(0.5),
                            f"flex_P{FIRM_PCT}_kW": g.quantile(FIRM_PCT / 100), "flex_max_kW": g.max()}).reset_index()
        tab = tab.rename(columns={"dtype": "day_type", "hour": "hour_of_day"})
        tab["month"] = tab["month"].map(lambda i: MONTHS[i - 1])
        tab.round(2).to_csv(os.path.join(OUT_DIR, "firm_flex_by_hour_type.csv"), **w)
        sz = g.size()
        for m in range(1, 13):
            parts = []
            for dty in (WORK, OFF):
                n_ = sz.xs((m, dty), level=("month", "dtype")) if (m, dty) in sz.index.droplevel(2) else pd.Series(dtype=int)
                parts.append(f"{dty}: {int(n_.min())}-{int(n_.max())} values" if len(n_) else f"{dty}: none")
                low = n_[n_ < MIN_VALUES_FLAG]
                flagged += [(MONTHS[m - 1], dty, int(h), int(v)) for h, v in low.items()]
            firm_lines.append(f"    {MONTHS[m - 1]}: " + "; ".join(parts))

    # ---- checks (True = ok, False = FAILED, None = skipped, "note" = reported, not a failure)
    ck = []
    mx = float(c.load[np.isfinite(c.load)].max())
    ck.append((f"max(load_h) over {sv.YEAR} = {P_PEAK_MW * 1000:,.0f} kW exactly (found {mx:,.6f})",
               mx == P_PEAK_MW * 1000))
    c0 = copy.copy(c)
    c0.flex = np.zeros_like(c.flex)
    c0.cache = {}
    z = [solve_month(c0, m, f_, None, False)["dP"][(False, False)] for f_ in fs for m in range(1, 13)]
    ck.append(("flex_h = 0 in every hour: dP = 0 in every month", all(v == 0 for v in z)))
    cx = copy.copy(c)
    cx.flex = np.full_like(c.flex, CONST_FLEX_TEST_KW)
    cx.cache = {}
    zx = [solve_month(cx, m, 1.0, None, False)["dP"][(False, False)] for m in range(1, 13)]
    ck.append((f"flex_h = {CONST_FLEX_TEST_KW:g} kW in every hour (flex only): dP = {CONST_FLEX_TEST_KW:g} in every "
               f"month (found {sorted(set(zx))})", all(v == int(CONST_FLEX_TEST_KW) for v in zx)))
    bad = []
    for f_ in fs:
        for m, r in res[f_][1].items():
            k_ = r["dP"][(rb, use_en)]
            if not (feasible(c, m, r["S"], k_, f_, rb, en_main) and not feasible(c, m, r["S"], k_ + 1, f_, rb, en_main)):
                bad.append((f_, MONTHS[m - 1]))
    ck.append((f"main-case dP is feasible and dP + 1 kW is infeasible in every month, f = {fs}"
               + (f"; failed {bad}" if bad else ""), not bad))
    ck.append(("bisection equals the closed form min(f*flex + S - load), floored to 1 kW (condition 1 alone), every month",
               all(r["dP_flex"] == r["closed"] for f_ in fs for r in res[f_][1].values())))
    if pool_load is None:
        ck.append((f"rebound condition could not be computed: {load_note}", False))
    # nesting: more conditions never give a larger dP
    nest = True
    for f_ in fs:
        for m, r in res[f_][1].items():
            a = r["dP"]
            nest &= a[(True, True)] <= a[(True, False)] <= a[(False, False)] and a[(True, True)] <= a[(False, True)] <= a[(False, False)]
    ck.append(("dP with endurance <= dP without, dP with rebound <= dP without, and dP(all conditions) <= each of the "
               f"others, in every month and for f = {fs}", bool(nest)))
    if dh is not None:
        ck.append((f"f = {F_HALF:g} never gives a larger dP than f = {F_MAIN:g} (main case)",
                   bool((dh["dP_kW"].values <= d1["dP_kW"].values).all())))
        if flex_h is not None:
            fh = flex_h.copy()
            fh.index = pd.DatetimeIndex(fh.index).rename(None)
            both = pd.concat([F_HALF * flex1, fh], axis=1, keys=["a", "b"]).dropna()
            dmax = float((both["a"] - both["b"]).abs().max()) if len(both) else np.nan
            ck.append((f"f x flex_h(f = 1) equals RQ1's f = {F_HALF:g} series (max difference {dmax:.3f} kW)",
                       dmax <= 0.002 * (n_sites or 16) + 0.01))
    # endurance checks
    en_chk = en_main if use_en else endur()
    ok_runs, tight = True, {}
    for f_ in fs:
        dd, sl = res[f_]
        for m, r in sl.items():
            if not use_en:
                continue
            rt = run_table(c, m, r["S"], r["dP"][(rb, True)], f_, en_main)
            for x in rt:
                ok_runs &= (x["energy"] <= x["limit"] + TOL and x["n"] <= en_main["N"])
            if f_ == F_MAIN:
                tight[m] = max(rt, key=lambda x: max(np.nan_to_num(x["ratio"]), np.nan_to_num(x["len_ratio"])), default=None)
    ck.append(("every run of the main case satisfies both endurance conditions (energy <= F_peak x E_season, "
               f"length <= {en_chk['N']} h), every month, f = {fs}" if use_en else
               "endurance is off in this run: no run was checked against the endurance conditions",
               bool(ok_runs) if use_en else None))
    if use_en:
        brute = {f_: [(m, brute_end_only(c, m, f_, en_main, r["dP_flex"]), r["dP"][(False, True)])
                      for m, r in res[f_][1].items()] for f_ in fs}
        mism = [(f_, MONTHS[m - 1], b, a_) for f_, lst in brute.items() for m, b, a_ in lst if b != a_]
        ck.append(("flex + endurance dP (no rebound) equals an independent brute-force scan using hour-by-hour runs, "
                   "every month, f = %s" % fs + (f"; mismatches (f, month, brute, solver) {mism}" if mism else ""),
                   not mism))
        big = dict(E={m: 1e9 for m in range(1, 13)}, N=24)
        cmp_ = []
        for f_ in fs:
            for m, r in res[f_][1].items():
                lhs = combo(c, m, r["S"], f_, True, big, r["dP_flex"])
                cmp_.append(lhs == combo(c, m, r["S"], f_, True, None, r["dP_flex"]))
        ck.append(("E_SEASON_H very large and MAX_RUN_H = 24: dP equals endurance off (with rebound), every month and f",
                   all(cmp_)))
    # monotonicity of feasibility in dP (main case): result vs the largest dP below which every smaller dP is feasible
    hole_info = []
    for f_ in fs:
        dd_ = res[f_][0]
        for r_ in dd_.itertuples():
            if r_.dP_minus_safe_kW > 0:
                hs = holes(c, r_.month_no, res[f_][1][r_.month_no]["S"], int(r_.dP_kW), f_, rb, en_main)
                hole_info.append(dict(f=f_, month=r_.month, dP=int(r_.dP_kW), safe=int(r_.dP_safe_kW), n_inf=len(hs),
                                      first=hs[0], last=hs[-1], dV=sv.P_SUB * (r_.dP_kW - r_.dP_safe_kW)))
    ck.append(("feasibility is monotone in dP (every dP below the result is feasible), main case, every month and f"
               if not hole_info else
               "feasibility is NOT monotone in dP in %d month(s); the result is the exact largest feasible dP, and the "
               "largest dP below which every smaller value is feasible is reported (header, dP_safe_kW in the csv): "
               % len(hole_info) + "; ".join(f"f={h['f']:g} {h['month']} dP {h['dP']} vs safe {h['safe']}" for h in hole_info),
               True if not hole_info else "note"))
    ck.append(("dP_safe <= dP in every month (safe = the largest dP with all smaller values feasible)",
               bool(all((res[f_][0]["dP_safe_kW"] <= res[f_][0]["dP_kW"]).all() for f_ in fs))))
    # shared recovery: nesting, hand-made test and an independent implementation
    if rb:
        sh_off = {f_: case(FLEX_MODE, pct_main, P_PEAK_MW, f_, en_main, rb, shared=False)[0] for f_ in fs}
        ck.append(("SHARED_RECOVERY: dP with shared recovery <= dP with each run on its own (main case), every month and f"
                   if SHARED_RECOVERY else "SHARED_RECOVERY is off in this run: each run is checked on its own", 
                   (bool(all((res[f_][0]["dP_kW"].values <= sh_off[f_]["dP_kW"].values).all() for f_ in fs))
                    if SHARED_RECOVERY else None)))
        T_ = 100.0
        ct = Ctx()
        ct.load = np.array([180.0, 50.0, 180.0, 0.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0])
        ct.pool_load = np.zeros(10)
        ct.pmax = {1: 1e9}
        ct.th = np.arange(10)
        ct.pos = {i_: i_ for i_ in range(10)}
        rs_ = [np.array([0]), np.array([2])]          # two runs of 80 kWh; recovery 88 kWh each; room 50 (h1) and 100 (h3)
        ct.shared = False
        a_off = rebound_ok(ct, 1, rs_, T_)
        ct.shared = True
        a_on = rebound_ok(ct, 1, rs_, T_)
        ct.load[3] = 0.0 - 100.0                       # more room in hour 3: both runs fit even when sharing
        a_more = rebound_ok(ct, 1, rs_, T_)
        ck.append(("shared recovery, hand-made case (two runs of 80 kWh, recovery 88 kWh each, room 50 kWh before and "
                   f"100 kWh after the second run): on its own feasible = {a_off}, shared feasible = {a_on}, with 200 kWh "
                   f"of room after the second run shared feasible = {a_more}", (a_off is True and a_on is False and a_more is True)))
        c_chk = ctx(FLEX_MODE, pct_main, P_PEAK_MW, shared=True)
        bad_ind = []
        for f_ in fs:
            for m, r in res[f_][1].items():
                d0_ = r["dP_flex"]
                kk = d0_
                while kk > 0 and not (rebound_indep(c_chk, m, r["S"], kk, f_) and
                                      all(f_ * c_chk.flex[q] >= c_chk.load[q] - (r["S"] - kk) - TOL
                                          for x in run_table(c_chk, m, r["S"], kk, f_, None) for q in x["pos"])):
                    kk -= 1
                if kk != r["dP"][(True, False)]:
                    bad_ind.append((f_, MONTHS[m - 1], kk, r["dP"][(True, False)]))
        ck.append(("flex + rebound dP (shared recovery) equals an independent implementation that adds each run's recovery "
                   "to the load before the next run is checked, every month and f"
                   + (f"; mismatches (f, month, independent, solver) {bad_ind}" if bad_ind else ""),
                   (not bad_ind) if SHARED_RECOVERY else None))
    # firm checks
    if FLEX_MODE == "firm_hourly":
        f10 = firm(FIRM_PCT)[0]
        f50, gmax = firm(50)[0], firm(FIRM_PCT)[2]
        okk = f10.notna()
        ck.append(("firm_flex_h <= the maximum actual flex of its hour type (month, hour of day, day type) in every hour",
                   bool((f10.dropna() <= gmax.dropna() + 1e-9).all())))
        ck.append(("firm P10 <= firm median in every hour (P10 of firm_flex_h vs the median series)",
                   bool((firm(10)[0][okk] <= f50[okk] + 1e-9).all())))
        for f_ in fs:
            a_ = [solve_month(ctx("actual", None, P_PEAK_MW), m, f_, None, True)["dP"] for m in range(1, 13)]
            b_ = [solve_month(ctx("firm_hourly", 100, P_PEAK_MW), m, f_, None, True)["dP"] for m in range(1, 13)]
            ok_ = all(y[(False, False)] >= x[(False, False)] and y[(True, False)] >= x[(True, False)] for x, y in zip(a_, b_))
            ck.append((f"FIRM_PCT = 100: firm dP >= actual dP in every month, with and without rebound (f = {f_:g})", ok_))
        if flagged:
            ck.append((f"every hour type rests on at least {MIN_VALUES_FLAG} values (flagged: {len(flagged)} cells, "
                       f"first {flagged[:3]}); the number of values per hour type is in the header", False))
    # endurance off reproduces the 5 Dec 18:17 run
    old_note = []
    if FLEX_MODE == "firm_hourly" and os.path.isfile(PREV_FIRM_CSV):
        try:
            o = pd.read_csv(PREV_FIRM_CSV, sep=sv.CSV_SEP, decimal=sv.CSV_DEC, encoding="utf-8-sig")
            same_cfg = (str(o["FLEX_MODE"].iloc[0]) == "firm_hourly" and float(o["FIRM_PCT"].iloc[0]) == FIRM_PCT
                        and float(o["P_PEAK_MW"].iloc[0]) == P_PEAK_MW and float(o["F_SHARE"].iloc[0]) == F_MAIN)
            if not same_cfg:
                ck.append(("endurance off reproduces the 5 Dec 18:17 run: not checked, that run has another config "
                           "(FLEX_MODE, FIRM_PCT, P_PEAK_MW or F_SHARE)", None))
            else:
                o = o[o["month"].isin(MONTHS)].set_index("month")
                diffs_old, diffs_new = [], []
                for f_ in fs:
                    sfx = "" if f_ == F_MAIN else f"_f{f_:g}"
                    for dk, store in (("old", diffs_old), ("new", diffs_new)):
                        cc_ = ctx("firm_hourly", FIRM_PCT, P_PEAK_MW, dk, shared=False)
                        for m in range(1, 13):
                            r = solve_month(cc_, m, f_, None, True)
                            if r is None:
                                continue
                            for col, key in (("dP_kW", (False, False)), ("dP_rb_kW", (True, False))):
                                v_old = float(o.loc[MONTHS[m - 1], col + sfx])
                                if abs(v_old - r["dP"][key]) > 0.5:
                                    store.append((f_, MONTHS[m - 1], col, v_old, r["dP"][key]))
                ck.append(("endurance off and SHARED_RECOVERY off, with the 18:17 run's days off (public holidays only), "
                           "reproduces its dP and dP with rebound exactly, every month and f" + (f"; differences {diffs_old[:4]}" if diffs_old else ""),
                           not diffs_old))
                if diffs_new:
                    mths = sorted({(x[0], x[1]) for x in diffs_new}, key=lambda t_: (t_[0], MONTHS.index(t_[1])))
                    old_note.append("Effect of the three extra days off (endurance off, shared recovery off, vs the 18:17 run): differs in: "
                                    + "; ".join(f"f={a_:g} {b_}" for a_, b_ in mths)
                                    + "  (first differences: " + "; ".join(f"f={a_:g} {b_} {c_} {o_:.0f} -> {n_:.0f} kW"
                                                                          for a_, b_, c_, o_, n_ in diffs_new[:6]) + ")")
                else:
                    old_note.append("Effect of the three extra days off (endurance off, shared recovery off, vs the 18:17 run): "
                                    "none, same dP and dP with rebound in every month, for both f.")
        except Exception as ex_:                                   # noqa: BLE001
            ck.append((f"endurance off reproduces the 5 Dec 18:17 run: not checked, could not read {PREV_FIRM_CSV}: {ex_}", None))
    else:
        ck.append((f"endurance off reproduces the 5 Dec 18:17 run: not checked, {PREV_FIRM_CSV} not found "
                   "(or not firm mode)", None))
    ck.append(("the three extra days off are among the days off used: " + ", ".join(DAYS_OFF_EXTRA),
               all(dt.date.fromisoformat(d) in set(DAYS_OFF) for d in DAYS_OFF_EXTRA)))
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
        es = pd.concat([expected_saving(ctx("actual", None, P_PEAK_MW), f_, DAYS_OFF) for f_ in fs], ignore_index=True)
        es_out = es.copy()
        for k_ in es_out.columns:
            if k_.endswith(("_kW", "_SEK")):
                es_out[k_] = es_out[k_].round(1)
        es_out["share_of_F_below_opt"] = es_out["share_of_F_below_opt"].round(3)
        es_out["overrun_cost_factor"] = OVERRUN_COST_FACTOR
        es_out["P_SUB"] = sv.P_SUB
        es_out.to_csv(os.path.join(OUT_DIR, "expected_saving_monthly.csv"), **w)
        ck.append((f"expected saving: the grid maximum ({SAVING_STEP_KW:g} kW steps) is >= the value at the grid point "
                   "nearest the P10 and the median level, every month",
                   bool(((es["E_saving_max_SEK"] + 1e-6 >= es["E_saving_grid_near_P10_SEK"])
                         & (es["E_saving_max_SEK"] + 1e-6 >= es["E_saving_grid_near_median_SEK"])).all())))
        for f_ in fs:
            e_ = es[es["f"] == f_]
            near = int((e_["opt_minus_median_kW"].abs() <= SAVING_STEP_KW + 1e-9).sum())
            es_lines.append(f"  f = {f_:g}: maximum at the median (within {SAVING_STEP_KW:g} kW) in {near} of {len(e_)} months")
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
    label = lambda mode, pct: "actual flex (hindsight)" if mode == "actual" else f"firm P{pct} per hour"
    yb = y1

    # hand check: the example month (f = 1, main case)
    rm = sol1[m_ex]
    Sm_h, dP_h = rm["S"], rm["dP"][(rb, use_en)]
    dN_h = rm["dP"][(rb, False)]
    st_h = stats(c, m_ex, Sm_h, dP_h)
    rt_h = run_table(c, m_ex, Sm_h, dP_h, F_MAIN, en_chk)
    rtn_h = run_table(c, m_ex, Sm_h, dN_h, F_MAIN, en_chk)
    hand = [f"Hand check {MONTHS[m_ex - 1]} (f = {F_MAIN:g}, {label(FLEX_MODE, pct_main)}, rebound {'on' if rb else 'off'}):",
            f"  E_season({MONTHS[m_ex - 1]}) = {en_chk['E'][m_ex]:g} h at full cut, MAX_RUN_H = {en_chk['N']}; "
            f"S_m = {Sm_h:,.1f} kW"]

    def run_lines(rt, T, ttl):
        out_ = [ttl]
        for x in rt:
            hrs = [c.index[p] for p in x["pos"]]
            lim_txt = (f"limit F_peak x E_season = {x['f_peak']:,.1f} kW x {en_chk['E'][m_ex]:g} h = {x['limit']:,.1f} kWh "
                       f"(energy/limit {x['ratio']:.3f}; length {x['n']}/{en_chk['N']} h)")
            ok_txt = "ok" if (x["energy"] <= x["limit"] + TOL and x["n"] <= en_chk["N"]) else "VIOLATES"
            out_.append(f"    run {hrs[0]:%m-%d %H}:00 - {hrs[-1]:%H}:00, {x['n']} h, energy {x['energy']:,.1f} kWh; "
                        f"{lim_txt}  [{ok_txt}]")
        if not rt:
            out_.append("    no shaved hours")
        return out_
    hand += run_lines(rt_h, st_h["T"], f"  main case: dP = {dP_h:,} kW, T = {st_h['T']:,.1f} kW, V = {sv.P_SUB * dP_h:,.0f} SEK; runs:")
    if use_en:
        stn = stats(c, m_ex, Sm_h, dN_h)
        hand += run_lines(rtn_h, stn["T"], f"  without endurance (same rebound setting): dP = {dN_h:,} kW, T = {stn['T']:,.1f} kW, "
                                           f"V = {sv.P_SUB * dN_h:,.0f} SEK; the same rule applied to its runs:")
    hand.append("  shaved hours of the main case:")
    tot_ex, ok_cov = 0.0, True
    lines = []
    for p in st_h["pos"]:
        exh = c.load[p] - st_h["T"]
        tot_ex += exh
        ok_cov &= (F_MAIN * c.flex[p] >= exh - TOL)
        lines.append(f"    {c.index[p]:%Y-%m-%d %H}:00  load {c.load[p]:>10,.1f} kW  load - T {exh:>8,.1f} kW  "
                     f"flex used {c.flex[p]:>8,.1f} kW  (actual {np.nan_to_num(c.flex_act[p]):>8,.1f})")
    hand += lines if len(lines) <= 40 else lines[:40] + [f"    ... ({len(lines) - 40} more hours)"]
    e_tab = float(d1[d1["month_no"] == m_ex].iloc[0]["energy_kWh"])
    hand.append(f"    sum = {tot_ex:,.1f} kWh; V = {sv.P_SUB:g} x {dP_h:,} = {sv.P_SUB * dP_h:,.0f} SEK")
    ck.append((f"hand check {MONTHS[m_ex - 1]}: {len(lines)} shaved hours, sum(load - T) = {tot_ex:,.1f} kWh equals the "
               f"table's {e_tab:,.1f} kWh, flex covers load - T in every hour, runs add up to the same energy",
               abs(tot_ex - e_tab) < 0.01 and bool(ok_cov) and abs(sum(x["energy"] for x in rt_h) - e_tab) < 0.01))

    # binding conditions and tightest runs per month
    bind_lines = []
    for f_, (dd, sl) in res.items():
        bind_lines.append(f"  f = {f_:g}: " + ", ".join(f"{r.month} {r.binding or '--'}" for r in dd.itertuples()))
        cnt = dd["binding"].value_counts().to_dict()
        bind_lines.append("    count: " + ", ".join(f"{k} {v}" for k, v in sorted(cnt.items())))
    tight_lines = []
    if use_en:
        for m in range(1, 13):
            x = tight.get(m)
            if x is None:
                tight_lines.append(f"    {MONTHS[m - 1]}: no shaved hours")
                continue
            tl_ = ("energy" if x["ratio"] > x["len_ratio"] + 1e-9 else "cap" if x["len_ratio"] > x["ratio"] + 1e-9 else "equal")
            tight_lines.append(f"    {MONTHS[m - 1]}: {x['start']:%m-%d %H}:00, {x['n']} h, energy {x['energy']:,.1f} / limit "
                               f"{x['limit']:,.1f} kWh = {x['ratio']:.3f}; length {x['n']}/{en_main['N']} h = {x['len_ratio']:.3f}; "
                               f"tighter limit: {tl_ if tl_ != 'cap' else str(en_main['N']) + ' h cap'}")
    # which endurance limit binds dP (remove each in turn), main case
    el_lines = []
    for f_ in fs:
        dd_ = res[f_][0]
        sub = dd_[dd_["endurance_limit_binding"] != ""]
        if use_en:
            cnt_ = sub["endurance_limit_binding"].value_counts().to_dict()
            el_lines.append(f"  f = {f_:g}: months where endurance binds: {len(sub)} of {len(dd_)}; limit that binds dP: "
                            + (", ".join(f"{k} {v}" for k, v in sorted(cnt_.items())) if len(sub) else "--")
                            + ("  (" + ", ".join(f"{r_.month} {r_.endurance_limit_binding}" for r_ in sub.itertuples()) + ")"
                               if len(sub) else ""))
            tl_cnt = dd_["tighter_limit"].value_counts().to_dict()
            el_lines.append(f"       tightest run of the month: tighter limit " + ", ".join(f"{k} {v}" for k, v in sorted(tl_cnt.items()) if k))
    if use_en:
        sub1 = res[F_MAIN][0]
        sub1 = sub1[sub1["endurance_limit_binding"] != ""]
        n_cap = int(sub1["endurance_limit_binding"].isin(["cap", "both"]).sum())
        el_lines.append(f"  The {en_main['N']} h cap limits dP in {n_cap} of the {len(sub1)} endurance-bound months (f = {F_MAIN:g}). "
                        + ("Where the cap binds at low energy use, the cap and not the interview-based energy limit is doing the "
                           "work: see the MAX_RUN_H rows in the sensitivities." if n_cap else
                           "The interview-based energy limit is what binds; the cap does not."))
    # non-monotone feasibility (result vs the largest dP with all smaller values feasible)
    mono_lines = []
    if hole_info:
        mono_lines += ["Non-monotone feasibility: the result is the largest feasible dP, but some smaller dP are infeasible. "
                       "'safe' = the largest dP below which every smaller value is feasible (dP_safe_kW in the csv).",
                       "A large gap means the result sits on a knife edge: a level set a little below the result can fail."]
        for h in hole_info:
            mono_lines.append(f"  f = {h['f']:g} {h['month']}: dP {h['dP']:,} kW, safe {h['safe']:,} kW, gap {h['dP'] - h['safe']:,} kW "
                              f"({100 * (h['dP'] - h['safe']) / max(h['dP'], 1):.0f} % of dP, {h['dV']:,.0f} SEK of V); "
                              f"{h['n_inf']} infeasible values below dP, between {h['first']:,} and {h['last']:,} kW")
        mono_lines.append("")
    else:
        mono_lines += ["Feasibility is monotone in dP in every month of the main case: dP equals the safe dP.", ""]
    # shared recovery: effect and overlap
    shared_lines = []
    if rb:
        chg = []
        for f_ in fs:
            a_, b_ = res[f_][0], sh_off[f_]
            for ra, rb_ in zip(a_.itertuples(), b_.itertuples()):
                if ra.dP_kW != rb_.dP_kW:
                    chg.append(f"f={f_:g} {ra.month} {rb_.dP_kW:.0f} -> {ra.dP_kW:.0f} kW")
        if SHARED_RECOVERY:
            shared_lines.append("Shared recovery (SHARED_RECOVERY on) vs each run on its own, main case: "
                                + ("dP changes in " + "; ".join(chg) if chg else "no month changes (same dP in every month, both f)"))
        else:
            shared_lines.append("SHARED_RECOVERY off: each run is checked on its own; with shared recovery on the main case "
                                "would change in: " + ("; ".join(chg) if chg else "no month"))
    ov_n, ov_tot = 0, 0
    for m, r in sol1.items():
        rs = stats(c, m, r["S"], r["dP"][(rb, use_en)])["runs"]
        ov_tot += len(rs)
        for a_, b_ in zip(rs[:-1], rs[1:]):
            if c.th[b_[0]] - c.th[a_[-1]] <= MAX_RECOVERY_H:
                ov_n += 1
    sc_lines = []
    for r in sens[sens["F_SHARE"] == F_MAIN].itertuples():
        sc_lines.append(f"  {r.scenario:<26} f = {F_MAIN:g}: dP mean {r.dP_mean_kW:>7,.1f} kW, V {r.V_SEK:>10,.0f} SEK, "
                        f"{r.hours_shaved:>4} h, longest run {r.longest_run_h} h, energy {r.energy_kWh:>9,.0f} kWh")
    if dh is not None:
        for r in sens[sens["F_SHARE"] == F_HALF].itertuples():
            sc_lines.append(f"  {r.scenario:<26} f = {F_HALF:g}: dP mean {r.dP_mean_kW:>7,.1f} kW, V {r.V_SEK:>10,.0f} SEK, "
                            f"{r.hours_shaved:>4} h, longest run {r.longest_run_h} h, energy {r.energy_kWh:>9,.0f} kWh")
    hdr = [f"peak_shaving -- scenario load with SE4's shape, peak {P_PEAK_MW:g} MW (not Öresundskraft's load)",
           f"FLEX_MODE={FLEX_MODE}" + (f"  FIRM_PCT={FIRM_PCT}  (sensitivity {FIRM_PCT_SENS} and actual)" if FLEX_MODE == "firm_hourly" else "")
           + f"  rebound {'on' if rb else 'off'}  endurance {'on' if use_en else 'off'}",
           f"F_SHARE={F_MAIN:g}" + (f", f = {F_HALF:g} beside" if dh is not None else "")
           + f"  BLOCK_H={sv.BLOCK_H}  POOL={sv.POOL}" + (f" ({n_sites} sites)" if n_sites else "")
           + f"  P_SUB={sv.P_SUB:g} SEK/kW per month  POOL_TIME={sv.POOL_TIME}  C={C_LIST} SEK/MWh",
           f"Rebound: ALPHA={ALPHA:g}  MAX_RECOVERY_H={MAX_RECOVERY_H}  headroom = P{HEADROOM_PCT} of the pool's hourly "
           f"load in the month  (as v3); sensitivity P_PEAK_MW = {P_PEAK_SENS}",
           (f"Endurance: E_SEASON_H (h at full cut) " + ", ".join(f"{MONTHS[m - 1]} {en_main['E'][m]:g}" for m in range(1, 13))
            + f";  MAX_RUN_H = {en_main['N']};  sensitivity E_SEASON_H shifted {E_SHIFT_SENS} h, MAX_RUN_H {MAX_RUN_SENS}")
           if use_en else "Endurance: off",
           f"Run {dt.datetime.now().strftime('%Y-%m-%d %H:%M')}; same pool, base and clock as the v3 run.",
           f"Hours with a load value but no flexibility value in the rule used (counted as flex = 0): {nmiss}; "
           f"hours with no ACTUAL pool value: {n_hours_nopool}",
           "",
           *hand, "",
           "Binding condition per month (the condition whose removal would allow a larger dP; flex = firm flexibility in the peak hour):",
           *bind_lines, ""]
    if use_en:
        hdr += ["Tightest run per month, f = %g (the run with the highest of energy / limit and length / MAX_RUN_H; every run satisfies both conditions):" % F_MAIN,
                *tight_lines, ""]
    hdr += [f"Year value (gross SEK; P_PEAK = {P_PEAK_MW:g} MW), f = {F_MAIN:g}",
            f"  all hours, value_table.tex:                  {vt_year:>12,.0f}",
            f"  top-{TOP_N_UPPER} SE4 hours, se4_value/ (P10 over those hours): {top_year:>12,.0f}",
            f"  main case ({label(FLEX_MODE, pct_main)}, rebound {'on' if rb else 'off'}, endurance {'on' if use_en else 'off'}): "
            f"V {yb['V_SEK']:,.0f}; net at {C_LIST[0]:,}: {yb['net_%d_SEK' % C_LIST[0]]:,.0f}, "
            f"at {C_LIST[1]:,}: {yb['net_%d_SEK' % C_LIST[1]]:,.0f}",
            "", "Sensitivities (year totals; sensitivity_peak_shaving.csv):", *sc_lines, ""]
    hdr += old_note + ([""] if old_note else [])
    hdr += [f"Rebound windows: {ov_n} of the {ov_tot} runs of the main case (f = {F_MAIN:g}) are followed by another run "
            f"within {MAX_RECOVERY_H} h, so their recovery windows share hours. "
            + ("With SHARED_RECOVERY the runs are processed in time order and each run's recovery energy is added to the "
               "load of the hours it uses before the next run is checked." if SHARED_RECOVERY else
               "SHARED_RECOVERY is off: each run is checked on its own and shared hours are counted twice."), *shared_lines, ""]
    hdr += mono_lines
    if use_en:
        hdr += ["Which endurance limit binds (remove the energy limit or the cap in turn; main case):", *el_lines, ""]
    if FLEX_MODE == "firm_hourly":
        extra_txt = ", ".join(f"{EXTRA_DAYS_NAMES.get(d, 'extra')} {dt.date.fromisoformat(d):%d %b}" for d in DAYS_OFF_EXTRA)
        hdr += [f"Days off {sv.YEAR} used for the day types (weekends are days off too), {len(DAYS_OFF)} dates:",
                "  Swedish public holidays: " + ", ".join(f"{n} {d:%d %b}" for n, d in hol.items()),
                f"  De facto days off added (DAYS_OFF_EXTRA): {extra_txt if extra_txt else 'none'}",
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
            hdr += ["Expected saving (optional; ignores endurance):", *es_lines, ""]
    hdr += ["Assumptions",
            f"  - The DSO's load has SE4's hourly shape and a {P_PEAK_MW:g} MW peak (SE4 scaled with the year's maximum, "
            "so the months keep their real differences).",
            "  - The DSO knows its peak hours in advance (perfect foresight): the result is an upper bound for the given load.",
            ("  - The pool can count on the firm flexibility of the hour type (P%d of the same hour of day and day type in "
             "the month); the actual hour-by-hour flexibility is the hindsight upper bound." % FIRM_PCT
             if FLEX_MODE == "firm_hourly" else
             f"  - The pool's actual {sv.YEAR} flexibility in each hour is available (hindsight upper bound)."),
            "  - Payment per delivered MWh only (no payment for availability).",
            "  - Endurance is treated as an energy budget per run (depth x duration): a run may shave at most "
            "F_peak x E_season kWh, with F_peak the firm flexibility in the run's hour with the largest required cut, so "
            "cutting 50 % for 4 h counts like cutting 100 % for 2 h; plus a hard cap of MAX_RUN_H hours per run. E_season "
            "comes from interviews (winter about 2 h and summer about 0.5-1 h, Ambidex; 2-3 h technically and at most 1 h on a "
            "warm summer afternoon, Customer B; two-hour tests without effect on the goods, Skye). The shoulder months "
            "(Apr, May, Sep, Oct: 1.5 h) are interpolated: this is an assumption.",
            ("  - Rebound uses shared recovery: runs are processed in time order, each run's recovery energy (1 + ALPHA) is "
             "added to the load of the hours it uses (earliest hours first, within MAX_RECOVERY_H), and a later run, including "
             "one that starts during an earlier run's recovery, only sees the headroom that is left; the hours of a later "
             "run give no room. Endurance is evaluated per run." if SHARED_RECOVERY else
             "  - SHARED_RECOVERY is off: each run is checked for rebound on its own, so recovery headroom shared by two "
             "close runs is counted twice (optimistic)."),
            "",
            "Limitations",
            "  - SE4 is a proxy for the DSO's load.",
            "  - A local load is likely peakier than the SE4 aggregate, which would mean fewer hours to shave; the SE4 "
            "shape is therefore probably on the conservative side, but this is not verified.",
            f"  - One year ({sv.YEAR}).",
            "  - The endurance values come from interviews, not measurements, and apply to the refrigeration load; at f = 1 "
            "the flexibility in working hours also contains other load, whose endurance is not known.",
            "  - Summer top hours fall at midday: a lower bound for the solar sites.",
            "  - Rebound is estimated, not observed.",
            "",
            "Checks (ok = passed, FAILED = the run exits with 1, skipped / note = reported, not a failure):"]
    sym = {True: "ok", False: "FAILED", None: "skipped", "note": "note"}
    hdr += [f"  [{sym[ok]}] {name}" for name, ok in ck]
    with open(os.path.join(OUT_DIR, "header.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(hdr) + "\n")
    print("\n".join(hdr))
    print(f"\n[peak_shaving] example figure month: {MONTHS[m_ex - 1]}; outputs in {os.path.abspath(OUT_DIR)}")
    if any(ok is False for _, ok in ck):
        sys.exit(1)


if __name__ == "__main__":
    main()
