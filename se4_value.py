"""
se4_value.py -- value of the pool in the high-load SE4 hours
(task_se4_value_table.md; builds on the v3 run, subscription_value.py).

The value table today (value_table.tex) lowers the subscription by the pool's
firm level over ALL hours of the month. The subscription is set by the month's
highest hour, which is most likely an hour when the regional load is high. This
script computes what the pool can deliver IN those hours, and what that is
worth. SE4 is used only for timing (which hours count); it is never scaled to MW.
Gross value only: no payment to suppliers is subtracted (see the break-even
table of subscription_value.py), and nothing here says how often the pool is
activated.

For each month m (f = 1, PERCENTILE, BLOCK_H, POOL, DAYS and P_SUB read from
subscription_value.py, so the run is the same pool and the same config):

  H_m      the month's TOP_N highest SE4 hours (CET, as in v3)
  flex_h   the pool's flexibility above base in hour h
  L_all    PERCENTILE of flex_h over all hours of the month   (= value_table.tex)
  L_top    PERCENTILE of flex_h over h in H_m                  (main case)
  L_min    min of flex_h over h in H_m  (strict: delivered in EVERY high-load hour)
  V_x      = P_SUB * L_x                                       (SEK)
  ratio    = L_top / L_all

Everything scales linearly with f: the monthly table is at f = 1, f = 0.5 is
given as year sums only (computed from the RQ1 f = 0.5 series, not by halving).

Run from the folder where subscription_value.py was run (the same relative
paths), after that run:

    python se4_value.py

Needs offerable_flex_out/pool_hourly.csv (and reducible_power.csv for the
site-name check), the SE4 file (EXJOBB_SE4 or subscription_value.SE4_PATH), and
subscription_value_out/v3/value_table.tex and rebound_events_<config>.csv from
the v3 run (both only for checks / the rebound column).

Outputs in subscription_value_out/v3/se4_value/:
  se4_value_table.tex       month rows + year row (+ f = 0.5 year sums)
  se4_value_monthly.csv     the same columns + date and hour of each month's
                            highest SE4 hour + share of call-offs that collide
  fig_se4_value.pdf/.png    V_all (light) and V_top (dark) per month, V_min as a dot
  sensitivity_se4_value.csv year totals of V_top and V_min for TOP_N = 5, 10, 20
  header.txt                config, hand check, assumptions, limitations, checks
Exit code 1 if any check FAILED. Deterministic. The config is Fredrik's choice
-- do not tune it to the result.
"""
import datetime as dt
import os
import re
import sys

import numpy as np
import pandas as pd

import se4_superposition as S
import subscription_value as sv

# ======================================================================
# CONFIG (this task; everything else comes from subscription_value.py)
# ======================================================================
VALUE_HOURS = "top_se4"          # this task
TOP_N = 10                       # highest SE4 hours per month (main case)
TOP_N_SENS = [5, 10, 20]         # sensitivity
F_MAIN = 1.0                     # monthly table at f = 1
F_HALF = 0.5                     # year sums only (None = leave out)
OUT_DIR = os.path.join(sv.OUTPUT_DIR, "se4_value")
# The v3 files used for the checks and the rebound column are those of the last
# subscription_value.py run; its D, ALPHA, TOP_N and L_MODE name the rebound file.
# ======================================================================

MONTHS = sv.MONTHS
SUMMER = {"Jun", "Jul", "Aug"}


# ---------------------------------------------------------------- computation
def keep_index(tops):
    return pd.DatetimeIndex(sorted(set().union(*[set(v) for v in tops.values()]))) if tops else pd.DatetimeIndex([])


def level_min(s, tops):
    """Lowest value of the series s (clipped at 0) over each month's top hours."""
    x = s.reindex(keep_index(tops)).dropna()
    return x.groupby(x.index.month).min().clip(lower=0)


def levels(pools, f, tops):
    """12-row frame: L_all, L_top, L_min (kW) and the number of top hours used."""
    a = sv.monthly_level(pools, sv.POOL, f, sv.BLOCK_H, sv.PERCENTILE, sv.DAYS)
    b = sv.monthly_level(pools, sv.POOL, f, sv.BLOCK_H, sv.PERCENTILE, sv.DAYS, "top_se4_hours", tops)
    s = pools.series(sv.POOL, f, sv.BLOCK_H, sv.DAYS)
    out = pd.DataFrame({"month": range(1, 13)})
    out["L_all_kW"] = a["L_kW"].values
    out["L_top_kW"] = b["L_kW"].values
    out["n_top_with_pool"] = b["n_hours"].values
    out["L_min_kW"] = out["month"].map(level_min(s, tops))
    for k in ("all", "top", "min"):
        out[f"V_{k}_SEK"] = sv.P_SUB * out[f"L_{k}_kW"]
    out["ratio"] = out["L_top_kW"] / out["L_all_kW"].where(out["L_all_kW"] > 0)
    return out


def year_row(d):
    """kW: mean; SEK: sum; ratio: mean L_top / mean L_all."""
    r = {"month": "Year"}
    for k in ("all", "top", "min"):
        r[f"L_{k}_kW"] = d[f"L_{k}_kW"].mean()
        r[f"V_{k}_SEK"] = d[f"V_{k}_SEK"].sum(min_count=1)
    r["ratio"] = r["L_top_kW"] / r["L_all_kW"] if r["L_all_kW"] else np.nan
    return r


def top1(se4c):
    """Date and hour of each month's highest SE4 hour (pool clock)."""
    t1 = S.top_hours(se4c, 1, sv.DAYS)
    return {m: (idx[0].strftime("%Y-%m-%d"), int(idx[0].hour)) for m, idx in t1.items() if len(idx)}


def rebound_share(cfg_tag):
    """Share of each month's call-offs that collide, from the v3 rebound file
    (not changed, not used for the value). Returns (Series by month_no, file name, note)."""
    name = f"rebound_events_{cfg_tag}_D{sv.D}_a{sv.ALPHA:g}.csv"
    p = os.path.join(sv.OUTPUT_DIR, name)
    if not os.path.exists(p):
        return pd.Series(dtype=float), name, "file not found (run subscription_value.py first)"
    e = pd.read_csv(p, sep=sv.CSV_SEP, decimal=sv.CSV_DEC, encoding="utf-8-sig")
    e = e[e["collides"].isin(["yes", "no"])]
    return e.groupby("month_no")["collides"].apply(lambda x: float((x == "yes").mean())), name, ""


# ---------------------------------------------------------------- outputs
def fmt(x, d=0):
    return sv.fmt(x, d)


def tex_table(path, d, yr, half, n_sites, top_n, pct_num):
    body = []
    for r in d.itertuples():
        mo = MONTHS[r.month - 1]
        mark = "$^{a}$" if mo in SUMMER else ""
        body.append(f"{mo}{mark} & {fmt(r.L_all_kW)} & {fmt(r.V_all_SEK)} & {fmt(r.L_top_kW)} & {fmt(r.V_top_SEK)} & "
                    f"{fmt(r.L_min_kW)} & {fmt(r.V_min_SEK)} & {fmt(r.ratio, 2)} \\\\")
    body += [r"\midrule",
             f"Year & {fmt(yr['L_all_kW'])} & {fmt(yr['V_all_SEK'])} & {fmt(yr['L_top_kW'])} & {fmt(yr['V_top_SEK'])} & "
             f"{fmt(yr['L_min_kW'])} & {fmt(yr['V_min_SEK'])} & {fmt(yr['ratio'], 2)} \\\\"]
    if half is not None:
        body.append(rf"$f = {F_HALF:g}$, year sums & -- & {fmt(half['V_all_SEK'])} & -- & {fmt(half['V_top_SEK'])} "
                    rf"& -- & {fmt(half['V_min_SEK'])} & -- \\")
    head = ("Month & $L_{\\mathrm{all}}$ & $V_{\\mathrm{all}}$ & $L_{\\mathrm{top}}$ & $V_{\\mathrm{top}}$ & "
            "$L_{\\mathrm{min}}$ & $V_{\\mathrm{min}}$ & $L_{\\mathrm{top}}/L_{\\mathrm{all}}$ \\\\\n"
            " & (kW) & (SEK) & (kW) & (SEK) & (kW) & (SEK) & \\\\")
    days = {"all": "all days", "weekday": "weekdays", "weekend": "weekends"}[sv.DAYS]
    cap = (rf"Value of lowering the subscription by the pool's firm level in the month's {top_n} highest SE4 hours "
           rf"($L_{{\mathrm{{top}}}}$, P{pct_num} over those hours) beside the all-hours level "
           rf"($L_{{\mathrm{{all}}}}$) and the lowest level in those hours ($L_{{\mathrm{{min}}}}$); "
           rf"{sv.BLOCK_H}-hour blocks, {days}, {n_sites or 'the'} sites, $f = {F_MAIN:g}$; "
           rf"$V = p_{{\mathrm{{sub}}}} L$ with $p_{{\mathrm{{sub}}}} = {sv.P_SUB:g}$\,SEK/kW per month, gross value. "
           r"Year: sums for SEK, mean for kW. SE4 (eSett open data, 2025) is used for timing only.")
    tex = [r"\begin{table}[htbp]", r"\centering", r"\small", r"\setlength{\tabcolsep}{3pt}",
           rf"\caption{{{cap}}}", r"\label{tab:se4_value}",
           r"\begin{tabular}{l" + "r" * 7 + "}", r"\toprule", head, r"\midrule", *body, r"\bottomrule", r"\end{tabular}",
           r"\par\smallskip\footnotesize $^{a}$ June--August: SE4's highest hours fall at midday, when the solar "
           r"panels lower the net load of the PV sites; the pool's flexibility in these hours is a lower bound.",
           r"\end{table}"]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(tex) + "\n")


def figure(path_stem, d, top_n, pct_num):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x = np.arange(12)
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    w = 0.38
    ax.bar(x - w / 2, d["V_all_SEK"], w, color="#b9cde5", edgecolor="none", label="All hours ($V_{all}$)")
    ax.bar(x + w / 2, d["V_top_SEK"], w, color="#1f3a5f", edgecolor="none",
           label=f"Top-{top_n} SE4 hours, P{pct_num} ($V_{{top}}$)")
    ax.plot(x + w / 2, d["V_min_SEK"], "o", ms=4.5, color="#e8a33d", mec="black", mew=0.5, zorder=4,
            label="Lowest in those hours ($V_{min}$)")
    ax.set_xticks(x)
    ax.set_xticklabels(MONTHS)
    ax.set_ylabel(f"Value of lower subscription (SEK per month)")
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


# ---------------------------------------------------------------- checks
def parse_value_table(path):
    """Rows 'Mon & L & V & ...' of v3's value_table.tex -> {month: [numbers]}."""
    out = {}
    if not os.path.exists(path):
        return out
    for line in open(path, encoding="utf-8"):
        m = re.match(r"\s*(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s*&(.*?)(\\\\|$)", line)
        if m:
            cells = [c.replace(r"\,", "").strip() for c in m.group(2).split("&")]
            try:
                out[m.group(1)] = [float(c) for c in cells if c not in ("", "--")]
            except ValueError:
                pass
    return out


def main():
    top_n = TOP_N
    w = dict(sep=sv.CSV_SEP, decimal=sv.CSV_DEC, index=False, encoding="utf-8-sig")
    pools = sv.Pools(sv.RQ1_SOURCE)
    os.makedirs(OUT_DIR, exist_ok=True)
    pct_num = int(round(sv.pct_value(sv.PERCENTILE) * 100))
    n_sites = pools.n_sites(sv.POOL, F_MAIN, sv.BLOCK_H)

    se4, rep = S.load_se4(sv.SE4_PATH, sv.YEAR)
    se4c = S.se4_on_pool_clock(se4, sv.POOL_TIME)
    tops = {n: S.top_hours(se4c, n, sv.DAYS) for n in sorted(set(TOP_N_SENS) | {top_n})}
    wrong_month = sum(int((idx.month != m).sum()) for m, idx in tops[top_n].items())

    try:
        d1 = levels(pools, F_MAIN, tops[top_n])
        dh = levels(pools, F_HALF, tops[top_n]) if F_HALF is not None else None
    except LookupError as e:
        sys.exit(f"[se4_value] {e}")
    yr = year_row(d1)
    half = year_row(dh) if dh is not None else None

    # ---- monthly csv
    t1 = top1(se4c)
    cfg_tag = sv.tag(F_MAIN, sv.PERCENTILE, sv.BLOCK_H, sv.DAYS, sv.POOL, sv.P_SUB, sv.L_MODE, sv.TOP_N)
    reb, reb_file, reb_note = rebound_share(cfg_tag)
    m = d1.copy()
    m.insert(0, "month_name", [MONTHS[i - 1] for i in m["month"]])
    m["top_hours"] = [len(tops[top_n].get(i, [])) for i in m["month"]]
    m["top1_date"] = [t1.get(i, ("", ""))[0] for i in m["month"]]
    m["top1_hour"] = [t1.get(i, ("", ""))[1] for i in m["month"]]
    m["rebound_share_collide"] = m["month"].map(reb)
    out = m.drop(columns="month").rename(columns={"month_name": "month"})
    for c in ("L_all_kW", "L_top_kW", "L_min_kW"):
        out[c] = out[c].round(2)
    for c in ("V_all_SEK", "V_top_SEK", "V_min_SEK"):
        out[c] = out[c].round(0)
    out["ratio"] = out["ratio"].round(3)
    out["rebound_share_collide"] = out["rebound_share_collide"].round(3)
    yrow = {k: (round(v, 2) if k.startswith("L_") else round(v, 0) if k.startswith("V_") else round(v, 3))
            for k, v in yr.items() if k != "month"}
    yrow.update(month="Year", n_top_with_pool=int(m["n_top_with_pool"].sum()), top_hours=int(m["top_hours"].sum()))
    out = pd.concat([out, pd.DataFrame([yrow])], ignore_index=True)
    for k, v in dict(VALUE_HOURS=VALUE_HOURS, TOP_N=top_n, F_SHARE=F_MAIN, PERCENTILE=sv.PERCENTILE,
                     BLOCK_H=sv.BLOCK_H, DAYS=sv.DAYS, POOL=sv.POOL, P_SUB=sv.P_SUB,
                     REBOUND_FILE=reb_file if len(reb) else "").items():
        out[k] = v
    out.to_csv(os.path.join(OUT_DIR, "se4_value_monthly.csv"), **w)

    tex_table(os.path.join(OUT_DIR, "se4_value_table.tex"), d1, yr, half, n_sites, top_n, pct_num)
    figure(os.path.join(OUT_DIR, "fig_se4_value"), d1, top_n, pct_num)

    # ---- sensitivity: year totals for TOP_N = 5, 10, 20 (f = 1)
    rows = []
    for n in TOP_N_SENS:
        dn = levels(pools, F_MAIN, tops[n])
        y = year_row(dn)
        rows.append(dict(TOP_N=n, V_all_year_SEK=round(y["V_all_SEK"]), V_top_year_SEK=round(y["V_top_SEK"]),
                         V_min_year_SEK=round(y["V_min_SEK"]), L_top_mean_kW=round(y["L_top_kW"], 2),
                         L_min_mean_kW=round(y["L_min_kW"], 2), months_with_level=int(dn["L_top_kW"].notna().sum()),
                         F_SHARE=F_MAIN, PERCENTILE=sv.PERCENTILE, BLOCK_H=sv.BLOCK_H, POOL=sv.POOL, P_SUB=sv.P_SUB))
    pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, "sensitivity_se4_value.csv"), **w)

    # ---- checks
    ck = []
    # 1. L_all equals value_table.tex of the v3 run
    vt = parse_value_table(os.path.join(sv.OUTPUT_DIR, "value_table.tex"))
    if sv.L_MODE != "all_hours" or not np.isclose(sv.F_SHARE, F_MAIN):
        ck.append((f"L_all equals value_table.tex: not checked, the v3 run has L_MODE={sv.L_MODE}, "
                   f"F_SHARE={sv.F_SHARE:g} (rerun subscription_value.py with all_hours and f = {F_MAIN:g})", False))
    elif not vt:
        ck.append((f"L_all equals value_table.tex: not checked, {os.path.join(sv.OUTPUT_DIR, 'value_table.tex')} "
                   f"not found or not readable", False))
    else:
        bad = [mo for i, mo in enumerate(MONTHS)
               if mo not in vt or len(vt[mo]) < 2
               or abs(vt[mo][0] - round(d1["L_all_kW"].iloc[i])) > 0.5
               or abs(vt[mo][1] - round(d1["V_all_SEK"].iloc[i])) > 0.5]
        ck.append((f"L_all and V_all match value_table.tex in all 12 months (as printed, f = {F_MAIN:g})"
                   + (f"; differ in {bad}" if bad else ""), not bad))
    # 2. TOP_N = every hour of the month gives L_all
    full = S.top_hours(se4c, 24 * 31, sv.DAYS)
    Lf = sv.monthly_level(pools, sv.POOL, F_MAIN, sv.BLOCK_H, sv.PERCENTILE, sv.DAYS, "top_se4_hours", full)["L_kW"]
    la = d1["L_all_kW"]
    diff = float((Lf - la).abs().max())
    s_ = pools.series(sv.POOL, F_MAIN, sv.BLOCK_H, sv.DAYS)
    no_se4 = int((~s_.index.isin(se4c.dropna(subset=["se4_MW"]).index)).sum())
    ck.append((f"TOP_N = all hours of the month: L_top equals L_all (max difference {diff:.6f} kW; "
               f"{no_se4} pool hours without an SE4 value)", diff < 1e-9))
    # 3. L_min <= L_top
    ck.append(("L_min <= L_top in every month", bool((d1["L_min_kW"].dropna() <= d1["L_top_kW"].dropna() + 1e-9).all())))
    # 4. top hours inside their month
    ck.append((f"each month's top hours fall inside that month, {sv.POOL_TIME} clock ({wrong_month} wrong)",
               wrong_month == 0))
    # 5. hand check V_top = P_SUB * L_top
    k = int(d1["L_top_kW"].first_valid_index())
    mo = MONTHS[k]
    l_, v_ = float(d1["L_top_kW"].iloc[k]), float(d1["V_top_SEK"].iloc[k])
    shown = float(out["V_top_SEK"].iloc[k])
    hand = f"{mo}: L_top = {l_:.2f} kW, {sv.P_SUB:g} x {l_:.2f} = {sv.P_SUB * l_:,.0f} SEK; table/CSV shows {shown:,.0f} SEK"
    ck.append((f"V_top = {sv.P_SUB:g} x L_top by hand ({hand})", abs(sv.P_SUB * l_ - shown) <= 0.5))
    ck.append(("annual V = sum of monthly V (all, top, min)",
               all(np.isclose(yr[f"V_{x}_SEK"], d1[f"V_{x}_SEK"].sum()) for x in ("all", "top", "min"))))
    # 6. site names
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
    if reb_note:
        ck.append((f"rebound column: {reb_file}: {reb_note}", False))
    else:
        ck.append((f"rebound column read from {reb_file} (D = {sv.D}, ALPHA = {sv.ALPHA:g}); the value is not changed by it",
                   True))
    bad = []
    for f in os.listdir(OUT_DIR):
        p = os.path.join(OUT_DIR, f)
        if os.path.isfile(p) and f.endswith((".csv", ".tex", ".txt")):
            txt = open(p, encoding="utf-8", errors="ignore").read().lower()
            if any(x in txt for x in sv._BANNED):
                bad.append(f)
    ck.append(("no reference to the area grid series in the outputs" + (f" (found in {bad})" if bad else ""), not bad))

    # ---- header
    sx = pd.DataFrame(rows)
    hdr = [f"se4_value -- VALUE_HOURS={VALUE_HOURS}  TOP_N={top_n}  (sensitivity {TOP_N_SENS})",
           f"F_SHARE={F_MAIN:g} (monthly table)" + (f", f = {F_HALF:g} as year sums" if half is not None else "")
           + f"  PERCENTILE={sv.PERCENTILE}  BLOCK_H={sv.BLOCK_H}  DAYS={sv.DAYS}  POOL={sv.POOL}"
           + (f" ({n_sites} sites)" if n_sites else "") + f"  P_SUB={sv.P_SUB:g} SEK/kW per month"
           + f"  POOL_TIME={sv.POOL_TIME}",
           f"Run {dt.datetime.now().strftime('%Y-%m-%d %H:%M')}; same pool, base and clock as the v3 run "
           f"(subscription_value.py, {sv.OUTPUT_DIR}).",
           "",
           "Hand check",
           f"  {hand}",
           "",
           "Result (f = 1, gross value, SEK per year)",
           f"  V_all {yr['V_all_SEK']:,.0f}   V_top {yr['V_top_SEK']:,.0f}   V_min {yr['V_min_SEK']:,.0f}   "
           f"(mean L_top / mean L_all = {yr['ratio']:.2f})",
           *([f"  f = {F_HALF:g}: V_all {half['V_all_SEK']:,.0f}   V_top {half['V_top_SEK']:,.0f}   "
              f"V_min {half['V_min_SEK']:,.0f}"] if half is not None else []),
           "  TOP_N sensitivity (f = 1): " + "; ".join(
               f"N={r.TOP_N}: V_top {r.V_top_year_SEK:,.0f}, V_min {r.V_min_year_SEK:,.0f}" for r in sx.itertuples()),
           "",
           "Assumptions",
           f"  - The month's subscription peak falls in one of its {top_n} highest SE4 hours.",
           "  - The subscription is lowered by the pool's level in those hours (L_top: PERCENTILE over the hours; "
           "L_min: the lowest of them, i.e. delivery in every high-load hour).",
           "  - Gross value only: no payment to suppliers is subtracted (that is the break-even table), and the number "
           "of activations is not estimated.",
           "  - SE4 is used only for timing: which hours count. It is never scaled to MW.",
           "",
           "Limitations",
           "  - SE4 is a proxy for Öresundskraft's peak hours; their own peak hours may differ.",
           f"  - One year ({sv.YEAR}).",
           "  - The summer top hours fall around midday, when the solar panels lower the net load of the PV sites; "
           "the flexibility of the solar sites in those hours is a lower bound (June-August marked in the table).",
           f"  - With TOP_N = {top_n}, L_top rests on {top_n} values per month (L_min on the lowest of them).",
           "  - Rebound is estimated, not observed; the collision share in the CSV is shown beside the value and does "
           "not change it.",
           "",
           "Checks:"] + [f"  [{'ok' if ok else 'FAILED'}] {name}" for name, ok in ck]
    with open(os.path.join(OUT_DIR, "header.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(hdr) + "\n")
    print("\n".join(hdr))
    print(f"\n[se4_value] outputs in {os.path.abspath(OUT_DIR)}")
    if not all(ok for _, ok in ck):
        sys.exit(1)


if __name__ == "__main__":
    main()
