"""
# 22 — Airport upwelling index vs ERA5 and CCMP v3.1: agreement, homogeneity, trends

The airport index of notebook 18 (raw METAR, alongshore axis of each station)
is compared with the same index from two gridded 10 m wind products at the
station: ERA5 (reanalysis, 0.25°, 6-hourly; it does not assimilate the
airport 10 m winds over land, so it is a quasi-independent reference) and
CCMP v3.1 (ERA5 background + satellite winds, 0.25°, 6-hourly, ocean).

Method (parameters fixed before running)
  Points            for each station and product two grid cells: "coast" =
                    the ocean cell (ERA5 land–sea mask < 0.5, nearest ERA5
                    cell for CCMP) closest to the station; "offshore" = the
                    ocean cell closest to the point OFFSHORE_KM km from the
                    coast cell along the offshore normal of the station's
                    alongshore axis (from the coast cell, not the station, so
                    inland airports such as Essaouira still get a distinct
                    offshore cell).
  Product index     tau = rho_a Cd |U| U with the constants of notebook 18,
                    projected on the station's alongshore axis, UI = tau_a /
                    (rho_w f) in m2 s-1 (SI, as notebook 18) with f at the
                    station latitude; u, v in m s-1. Daily value
                    = mean of the 6-hourly times whose 3-hour slot is in the
                    station's slot set (daytime-only stations: no 00 UTC).
  Agreement         2003–2024, days with an airport value: Pearson r of daily
                    UI, of daily anomalies (calendar-month climatology
                    removed) and of monthly anomalies (WMO-valid airport
                    months, product on the same days); r of the 12-month
                    climatologies; level ratio airport / product (means over
                    the common days).
  Homogeneity       monthly values of both series on the airport's valid days
                    (co-sampled), anomaly from the calendar-month climatology
                    of the whole record, divided by the mean level and
                    averaged over the airport's valid years (>= 10 valid
                    months) → annual relative anomalies (% of the mean level).
                    Difference D = airport − product (ERA5 coast cell; the
                    reference with the longest record): Pettitt change point;
                    a break counts if p < 0.05 and the step (median after −
                    median before) is >= HOMOG_STEP_PCT % of the mean level.
                    Theil–Sen + Mann–Kendall (Hamed–Rao) of D.
  Trends            relative trends (% of the mean level per decade) of the
                    annual anomalies of the airport, of the co-sampled
                    products, and of the products with every day (coast and
                    offshore cells), 2003–2024 and the airport's full-record
                    span of notebook 18 (ERA5: years on disk; CCMP from 1997).
  Product windows   the same relative trends of the products alone (every
                    day, coast and offshore cells) over fixed windows, so the
                    stations can be compared on a common period: ERA5
                    1940–2025, 1960–2025, 1980–2025, 1997–2025, 2003–2024;
                    CCMP 1997–2025, 2003–2024 (window covered from its first
                    year, >= 15 years).

Env WIND_PRODUCTS_DIR (default /data/mgg/Satelite/Wind).

Outputs
  results/22_wind_products_points.csv       grid cells used per station and product
  results/22_wind_products_daily.csv        product daily UI per station, product, point
  results/22_wind_products_agreement.csv    r, level ratio, seasonal-cycle r
  results/22_wind_products_homogeneity.csv  difference series: Pettitt break, trend
  results/22_wind_products_trends.csv       relative trends of airport and products
  results/22_wind_products_windows.csv      relative trends of ERA5 / CCMP over fixed windows
  figures/22_wind_products_seasonal.png, 22_wind_products_annual.png, 22_wind_products_trends.png
"""

import os
import time
import warnings
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
sys.path.insert(0, str(Path.cwd()))
from src.visualization.style import set_nature_style, save_nature, DOUBLE_COL_WIDTH
set_nature_style()

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt

from src.statistics.significance import mann_kendall, pettitt_test

warnings.simplefilter("ignore", RuntimeWarning)

PROD_DIR = Path(os.environ.get("WIND_PRODUCTS_DIR", "/data/mgg/Satelite/Wind"))
RHO_A, CD, RHO_W, OMEGA = 1.22, 1.3e-3, 1025.0, 7.2921e-5        # as notebook 18
COMMON = (2003, 2024)
OFFSHORE_KM = 40.0
HOMOG_P, HOMOG_STEP_PCT = 0.05, 5.0
MIN_YEARS_TREND = 8
PRODUCTS = ("ERA5", "CCMP")
COLORS = {"airport": "k", "ERA5": "#1f77b4", "CCMP": "#d62728"}
t0 = time.time()

st = pd.read_csv("results/18_wind_stations.csv").set_index("station")
ORDER = st.sort_values("lat", ascending=False).index.tolist()
air_d = pd.read_csv("results/18_wind_ui_daily.csv", parse_dates=["day"])
air_m = pd.read_csv("results/18_wind_ui_monthly.csv", parse_dates=["month"])
air_a = pd.read_csv("results/18_wind_ui_annual.csv")
tr18 = pd.read_csv("results/18_wind_ui_trends.csv")
full_span = (tr18[(tr18["period"] == "full record") & (tr18["metric"] == "ui_mean")]
             .set_index("station")[["start", "end", "valid"]])


def slot_hours(s):
    """6-hourly product times (0, 6, 12, 18 UTC) whose 3-hour slot is in the station's slot set."""
    slots = {int(x) // 3 for x in str(s).split(",")}
    return [h for h in (0, 6, 12, 18) if h // 3 in slots]


# ---------------- grid cells ----------------
lsm_ds = xr.open_dataset(PROD_DIR / "ERA5" / "ERA5_lsm_canary.nc")
lsm = lsm_ds["lsm"].isel(valid_time=0)
elat, elon = lsm["latitude"].values, lsm["longitude"].values
ocean = lsm.values < 0.5
OLAT, OLON = np.meshgrid(elat, elon, indexing="ij")


def km(lat1, lon1, lat2, lon2):
    return np.hypot((lon2 - lon1) * 111.32 * np.cos(np.radians(lat1)), (lat2 - lat1) * 110.57)


def nearest_ocean(lat, lon):
    d = np.where(ocean, km(lat, lon, OLAT, OLON), np.inf)
    i, j = np.unravel_index(np.argmin(d), d.shape)
    return float(elat[i]), float(elon[j])


ccmp_files = sorted((PROD_DIR / "CCMP_v3.1").glob("CCMP_v3.1_canary_[0-9][0-9][0-9][0-9].nc"))
with xr.open_dataset(ccmp_files[0]) as c0:
    clat, clon = c0["latitude"].values, c0["longitude"].values
pt_rows = []
for sid in ORDER:
    s = st.loc[sid]
    o = np.array([s.ay, -s.ax])                                   # offshore normal (right of equatorward, NH)
    c_la, c_lo = nearest_ocean(s.lat, s.lon)                       # coast cell
    targets = {"coast": (c_la, c_lo),
               "offshore": (c_la + OFFSHORE_KM * o[1] / 110.57,
                            c_lo + OFFSHORE_KM * o[0] / (111.32 * np.cos(np.radians(c_la))))}
    for point, (tla, tlo) in targets.items():
        la, lo = nearest_ocean(tla, tlo)                           # ERA5 ocean cell
        # CCMP: the CCMP cell closest to the ERA5 cell centre whose nearest ERA5 cell is ocean
        cc = [(km(la, lo, a, b), a, b) for a in clat[np.abs(clat - la) < 0.3] for b in clon[np.abs(clon - lo) < 0.3]
              if ocean[np.abs(elat - a).argmin(), np.abs(elon - b).argmin()]]
        _, cla, clo = min(cc)
        for prod, (a, b) in (("ERA5", (la, lo)), ("CCMP", (cla, clo))):
            pt_rows.append(dict(station=sid, product=prod, point=point, lat=a, lon=b,
                                dist_station_km=float(km(s.lat, s.lon, a, b))))
pts = pd.DataFrame(pt_rows)
pts.to_csv("results/22_wind_products_points.csv", index=False)
print(f"Grid cells chosen ({time.time() - t0:.0f}s)")


# ---------------- product daily UI ----------------
def read_series(files, tname, uname, vname, latname, lonname, sel):
    """6-hourly u, v at the (lat, lon) cells of sel (DataFrame), every file."""
    la = xr.DataArray(sel["lat"].values, dims="p")
    lo = xr.DataArray(sel["lon"].values, dims="p")
    out = []
    for f in files:
        try:
            with xr.open_dataset(f) as ds:
                if ds.sizes[tname] < 1400:                         # incomplete year (download running)
                    continue
                sub = ds[[uname, vname]].sel({latname: la, lonname: lo}, method="nearest").load()
        except (OSError, ValueError, KeyError) as e:
            print(f"  skipped {f.name}: {e}")
            continue
        out.append(pd.DataFrame({"time": np.repeat(sub[tname].values, sub.sizes["p"]),
                                 "p": np.tile(np.arange(sub.sizes["p"]), sub.sizes[tname]),
                                 "u": sub[uname].transpose(tname, "p").values.ravel(),
                                 "v": sub[vname].transpose(tname, "p").values.ravel()}))
    return pd.concat(out, ignore_index=True)


era5_files = sorted((PROD_DIR / "ERA5").glob("ERA5_wind10m_6h_canary_[0-9][0-9][0-9][0-9].nc"))
raw = {}
for prod, files, names in (("ERA5", era5_files, ("valid_time", "u10", "v10", "latitude", "longitude")),
                           ("CCMP", ccmp_files, ("time", "uwnd", "vwnd", "latitude", "longitude"))):
    sel = pts[pts["product"] == prod].reset_index(drop=True)
    r = read_series(files, *names, sel)
    raw[prod] = r.merge(sel[["station", "point"]], left_on="p", right_index=True)
    yrs = pd.to_datetime(raw[prod]["time"]).dt.year
    print(f"{prod}: {yrs.min()}–{yrs.max()}, {yrs.nunique()} years ({time.time() - t0:.0f}s)")

prod_d = []
for prod, r in raw.items():
    r = r.copy()
    r["time"] = pd.to_datetime(r["time"])
    spd = np.hypot(r["u"], r["v"])
    r["tx"], r["ty"] = RHO_A * CD * spd * r["u"], RHO_A * CD * spd * r["v"]
    for sid, g in r.groupby("station"):
        s = st.loc[sid]
        g = g[g["time"].dt.hour.isin(slot_hours(s.slots_utc))]
        f = 2 * OMEGA * np.sin(np.radians(s.lat))
        g = g.assign(ui=(g["tx"] * s.ax + g["ty"] * s.ay) / (RHO_W * f), day=g["time"].dt.floor("D"))   # m2 s-1
        prod_d.append(g.groupby(["point", "day"])["ui"].mean().reset_index().assign(station=sid, product=prod))
prod_d = pd.concat(prod_d, ignore_index=True)
prod_d.to_csv("results/22_wind_products_daily.csv", index=False)
print(f"Product daily UI done ({time.time() - t0:.0f}s)")


def pear(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    return (float(np.corrcoef(a[ok], b[ok])[0, 1]) if ok.sum() >= 24 else np.nan), int(ok.sum())


def anom_m(s):
    return s - s.groupby(s.index.month).transform("mean")


def rel_annual(mon, years):
    """Annual relative anomalies (% of the mean level) from monthly values (index = month start)."""
    clim = mon.groupby(mon.index.month).mean()
    level = clim.mean()
    a = (mon - clim.reindex(mon.index.month).values).groupby(mon.index.year).mean()
    return 100 * a.reindex(years) / level, float(level)


def trend(y):
    y = y.dropna()
    if len(y) < MIN_YEARS_TREND:
        return dict(n=len(y), slope=np.nan, lo=np.nan, hi=np.nan, p=np.nan, mk_method="")
    mk = mann_kendall(pd.Series(y.values), x=y.index.values.astype(float), method="hamed_rao")
    return dict(n=len(y), slope=mk["slope_per_decade"], lo=mk["slope_lo_per_decade"],
                hi=mk["slope_hi_per_decade"], p=mk["p_value"], mk_method=mk["method_used"])


# ---------------- agreement, homogeneity, trends ----------------
ag_rows, hom_rows, tr_rows, series = [], [], [], {}
for sid in ORDER:
    a_day = air_d[air_d["station"] == sid].set_index("day")["ui"]
    a_mon = air_m[air_m["station"] == sid].set_index("month")["ui"]
    yrs_valid = sorted(air_a.loc[air_a["station"] == sid, "year"])
    A_rel, A_lev = rel_annual(a_mon, yrs_valid)
    series[(sid, "airport")] = A_rel
    for prod in PRODUCTS:
        for point in ("coast", "offshore"):
            p_day = prod_d[(prod_d["station"] == sid) & (prod_d["product"] == prod) &
                           (prod_d["point"] == point)].set_index("day")["ui"]
            if p_day.empty:
                continue
            # agreement 2003–2024 on common days
            c = pd.concat([a_day, p_day], axis=1, keys=["a", "p"]).dropna()
            c = c[(c.index.year >= COMMON[0]) & (c.index.year <= COMMON[1])]
            r_d, n_d = pear(c["a"].values, c["p"].values)
            r_da, _ = pear(anom_m(c["a"]).values, anom_m(c["p"]).values)
            p_mon_cs = p_day.reindex(a_day.index).dropna().resample("MS").mean().reindex(a_mon.index)  # co-sampled
            mm = pd.concat([a_mon, p_mon_cs], axis=1, keys=["a", "p"]).dropna()
            mm = mm[(mm.index.year >= COMMON[0]) & (mm.index.year <= COMMON[1])]
            r_ma, n_m = pear(anom_m(mm["a"]).values, anom_m(mm["p"]).values) if len(mm) else (np.nan, 0)
            cl = mm.groupby(mm.index.month).mean()
            r_seas = float(np.corrcoef(cl["a"], cl["p"])[0, 1]) if len(cl) == 12 else np.nan
            ag_rows.append(dict(station=sid, product=prod, point=point, n_days=n_d, r_daily=r_d,
                                r_daily_anom=r_da, n_months=n_m, r_monthly_anom=r_ma, r_seasonal_cycle=r_seas,
                                mean_airport=float(c["a"].mean()) if n_d else np.nan,
                                mean_product=float(c["p"].mean()) if n_d else np.nan,
                                level_ratio=float(c["a"].mean() / c["p"].mean()) if n_d else np.nan))
            # co-sampled relative annual anomalies over the whole record
            P_rel, _ = rel_annual(p_mon_cs.dropna(), yrs_valid)
            # every day of the product (its own record), relative annual anomalies
            pm_all = p_day.resample("MS").mean()
            pm_all = pm_all[pm_all.index.year <= 2025]
            P_all, _ = rel_annual(pm_all, sorted(set(pm_all.index.year)))
            series[(sid, prod, point, "cs")] = P_rel
            series[(sid, prod, point, "all")] = P_all
            if point == "coast":
                D = (A_rel - P_rel).dropna()
                series[(sid, prod, "diff")] = D
                pt_ = pettitt_test(D.values) if len(D) >= MIN_YEARS_TREND else {"index": -1, "p_value": np.nan}
                step = (float(D.iloc[pt_["index"] + 1:].median() - D.iloc[:pt_["index"] + 1].median())
                        if pt_["index"] >= 0 else np.nan)
                t_ = trend(D)
                hom_rows.append(dict(station=sid, product=prod, n_years=len(D),
                                     first_year=int(D.index.min()) if len(D) else np.nan,
                                     last_year=int(D.index.max()) if len(D) else np.nan,
                                     sd_diff_pct=float(D.std()) if len(D) else np.nan,
                                     break_p=pt_["p_value"],
                                     break_year=int(D.index[pt_["index"] + 1]) if pt_["index"] >= 0 else np.nan,
                                     step_pct=step,
                                     break_flag=bool(np.isfinite(pt_["p_value"]) and pt_["p_value"] < HOMOG_P
                                                     and abs(step) >= HOMOG_STEP_PCT),
                                     diff_trend_pct_dec=t_["slope"], diff_trend_p=t_["p"]))
    # trends
    spans = {"2003–2024": COMMON}
    if sid in full_span.index:
        spans["full record"] = (int(full_span.loc[sid, "start"]), int(full_span.loc[sid, "end"]))
    for period, (y0, y1) in spans.items():
        def add(src, point, kind, y):
            y = y[(y.index >= y0) & (y.index <= y1)]
            t_ = trend(y)
            tr_rows.append(dict(station=sid, period=period, start=y0, end=y1, source=src, point=point,
                                sampling=kind, n_years=t_["n"], first_year=int(y.dropna().index.min()) if t_["n"] else np.nan,
                                trend_pct_dec=t_["slope"], lo=t_["lo"], hi=t_["hi"], p=t_["p"],
                                mk_method=t_["mk_method"]))
        add("airport", "station", "airport days", series[(sid, "airport")])
        for prod in PRODUCTS:
            for point in ("coast", "offshore"):
                if (sid, prod, point, "cs") in series:
                    add(prod, point, "airport days", series[(sid, prod, point, "cs")])
                    add(prod, point, "every day", series[(sid, prod, point, "all")])
ag = pd.DataFrame(ag_rows)
hom = pd.DataFrame(hom_rows)
trd = pd.DataFrame(tr_rows)
ag.to_csv("results/22_wind_products_agreement.csv", index=False)
hom.to_csv("results/22_wind_products_homogeneity.csv", index=False)
trd.to_csv("results/22_wind_products_trends.csv", index=False)
WINDOWS = {"ERA5": [(1940, 2025), (1960, 2025), (1980, 2025), (1997, 2025), (2003, 2024)],
           "CCMP": [(1997, 2025), (2003, 2024)]}
win_rows = []
for sid in ORDER:
    for prod, wins in WINDOWS.items():
        for point in ("coast", "offshore"):
            y_all = series.get((sid, prod, point, "all"))
            if y_all is None:
                continue
            for y0, y1 in wins:
                y = y_all[(y_all.index >= y0) & (y_all.index <= y1)].dropna()
                if len(y) < 15 or y.index.min() > y0:
                    continue
                t_ = trend(y)
                win_rows.append(dict(station=sid, product=prod, point=point, window=f"{y0}–{y1}", start=y0, end=y1,
                                     n_years=t_["n"], trend_pct_dec=t_["slope"], lo=t_["lo"], hi=t_["hi"], p=t_["p"],
                                     mk_method=t_["mk_method"]))
win = pd.DataFrame(win_rows)
win.to_csv("results/22_wind_products_windows.csv", index=False)
with pd.option_context("display.width", 250, "display.max_rows", 200):
    print("\n=== Agreement 2003–2024 (coast cells) ===")
    print(ag[ag["point"] == "coast"].drop(columns="point").round(2).to_string(index=False))
    print("\n=== Agreement 2003–2024 (offshore cells) ===")
    print(ag[ag["point"] == "offshore"].drop(columns="point").round(2).to_string(index=False))
    print("\n=== Difference airport − product (relative annual anomalies, % of mean level) ===")
    print(hom.round(3).to_string(index=False))
    w = trd[(trd["point"].isin(["station", "coast"]))]
    w = w.assign(col=w["source"] + " " + w["sampling"].str.replace("airport days", "cs").str.replace("every day", "all"))
    print("\n=== Relative trends (% of mean level per decade; coast cells) ===")
    print(w.pivot_table(index=["station", "period"], columns="col", values="trend_pct_dec").round(1).to_string())
    print(w.pivot_table(index=["station", "period"], columns="col", values="p").round(3).to_string())
    w = win[win["point"] == "coast"].assign(col=lambda x: x["product"] + " " + x["window"])
    print("\n=== ERA5 / CCMP over fixed windows (% of mean level per decade; coast cells, every day) ===")
    print(w.pivot_table(index="station", columns="col", values="trend_pct_dec", sort=False).round(1).to_string())
    print(w.pivot_table(index="station", columns="col", values="p", sort=False).round(3).to_string())

# ---------------- figure 1: seasonal cycles 2003–2024 ----------------
n = len(ORDER)
nc = 4
nr = int(np.ceil(n / nc))
fig, axes = plt.subplots(nr, nc, figsize=(DOUBLE_COL_WIDTH, 1.45 * nr))
mo = np.arange(1, 13)
for ax, sid in zip(axes.ravel(), ORDER):
    a = air_m[(air_m["station"] == sid)].set_index("month")["ui"]
    a = a[(a.index.year >= COMMON[0]) & (a.index.year <= COMMON[1])]
    ax.plot(mo, a.groupby(a.index.month).mean().reindex(mo), "o-", color="k", lw=0.9, ms=2, label="airport")
    for prod in PRODUCTS:
        for point, ls in (("coast", "-"), ("offshore", ":")):
            p = prod_d[(prod_d["station"] == sid) & (prod_d["product"] == prod) & (prod_d["point"] == point)]
            p = p.set_index("day")["ui"]
            p = p[(p.index.year >= COMMON[0]) & (p.index.year <= COMMON[1])]
            if len(p):
                ax.plot(mo, p.groupby(p.index.month).mean().reindex(mo), ls, color=COLORS[prod], lw=0.8,
                        label=f"{prod} {point}")
    ax.axhline(0, color="0.6", lw=0.3)
    ax.set_xticks(mo)
    ax.set_xticklabels(list("JFMAMJJASOND"), fontsize=4.5)
    ax.tick_params(labelsize=4.5)
    r = ag[(ag["station"] == sid) & (ag["point"] == "coast")].set_index("product")
    ax.set_title(f"{sid} {st.loc[sid, 'name']} ({st.loc[sid, 'lat']:.1f}°N)", fontsize=5.5, pad=2)
    if len(r):
        ax.text(0.02, 0.97, "\n".join(f"{p_}: r_m {r.loc[p_, 'r_monthly_anom']:.2f}, ratio {r.loc[p_, 'level_ratio']:.2f}"
                                      for p_ in PRODUCTS if p_ in r.index),
                transform=ax.transAxes, fontsize=3.8, va="top")
for ax in axes.ravel()[n:]:
    ax.axis("off")
axes[0, 0].legend(frameon=False, fontsize=4, loc="lower left")
fig.suptitle(f"Monthly climatology of the upwelling index (m² s⁻¹), {COMMON[0]}–{COMMON[1]}: airport vs "
             f"ERA5 and CCMP at the nearest ocean cell (solid) and {OFFSHORE_KM:.0f} km offshore (dotted); "
             "r_m = r of monthly anomalies, ratio = airport / product level", fontsize=5.8)
plt.tight_layout()
save_nature(fig, "figures/22_wind_products_seasonal.png")
plt.close(fig)

# ---------------- figure 2: annual relative anomalies and difference ----------------
fig, axes = plt.subplots(nr, nc, figsize=(DOUBLE_COL_WIDTH, 1.55 * nr), sharex=True)
for ax, sid in zip(axes.ravel(), ORDER):
    full = lambda y: y.reindex(range(int(y.index.min()), int(y.index.max()) + 1)) if len(y) else y  # gaps break lines
    A = full(series[(sid, "airport")])
    ax.axvspan(COMMON[0], COMMON[1] + 1, color="0.94", lw=0)
    for prod in PRODUCTS:
        if (sid, prod, "coast", "cs") in series:
            P = full(series[(sid, prod, "coast", "cs")])
            ax.plot(P.index + 0.5, P, "-", color=COLORS[prod], lw=0.7, label=f"{prod} coast")
    ax.plot(A.index + 0.5, A, "o-", color="k", lw=0.7, ms=1.4, mfc="white", mew=0.4, label="airport")
    h = hom[(hom["station"] == sid) & (hom["product"] == "ERA5")]
    txt = []
    if len(h) and np.isfinite(h.iloc[0]["break_p"]):
        h = h.iloc[0]
        D = full(series[(sid, "ERA5", "diff")])
        ax.plot(D.index + 0.5, D, "--", color="#ff7f0e", lw=0.6, label="airport − ERA5")
        if h.break_flag:
            ax.axvline(h.break_year, color="#ff7f0e", lw=0.8)
        txt.append(f"Δ vs ERA5: break {h.break_year:.0f} (p {h.break_p:.3f}, {h.step_pct:+.0f} %)"
                   f"{' *' if h.break_flag else ''}")
    ax.axhline(0, color="0.6", lw=0.3)
    ax.set_title(f"{sid} {st.loc[sid, 'name']}", fontsize=5.5, pad=2)
    ax.text(0.02, 0.97, "\n".join(txt), transform=ax.transAxes, fontsize=3.8, va="top")
    ax.tick_params(labelsize=4.5)
    ax.set_xlim(1970, 2027)
for ax in axes.ravel()[n:]:
    ax.axis("off")
for k in range(n - nc, n):                                 # lowest panel of each column keeps its year labels
    axes.ravel()[k].tick_params(labelbottom=True)
axes[0, 0].legend(frameon=False, fontsize=3.8, loc="lower left", ncol=2)
fig.suptitle("Annual anomalies of the upwelling index (% of the mean level) on the airport's valid days: airport, "
             "ERA5 and CCMP at the nearest ocean cell, and airport − ERA5 (orange; vertical line = Pettitt break "
             f"with p < {HOMOG_P} and step ≥ {HOMOG_STEP_PCT:.0f} %)", fontsize=5.6)
plt.tight_layout()
save_nature(fig, "figures/22_wind_products_annual.png")
plt.close(fig)

# ---------------- figure 3: trends airport vs products ----------------
fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_COL_WIDTH, 3.4), sharey=True)
yy = np.arange(n)[::-1]
for ax, period in zip(axes, ("2003–2024", "full record")):
    k = 0
    for src, point, samp, col, dy in (("airport", "station", "airport days", "k", 0.3),
                                      ("ERA5", "coast", "every day", COLORS["ERA5"], 0.1),
                                      ("ERA5", "offshore", "every day", "#9ecae1", -0.1),
                                      ("CCMP", "coast", "every day", COLORS["CCMP"], -0.3)):
        for y_, sid in zip(yy, ORDER):
            t = trd[(trd["station"] == sid) & (trd["period"] == period) & (trd["source"] == src) &
                    (trd["point"] == point) & (trd["sampling"] == samp)]
            if t.empty or not np.isfinite(t.iloc[0]["trend_pct_dec"]):
                continue
            t = t.iloc[0]
            ax.errorbar(t.trend_pct_dec, y_ + dy, xerr=[[t.trend_pct_dec - t.lo], [t.hi - t.trend_pct_dec]],
                        fmt="o", color=col, ms=2.2, lw=0.6, mfc=col if t.p < 0.05 else "white", mew=0.6,
                        label=f"{src} {point}" if y_ == yy[0] or k == 0 else None)
            k += 1
        k = 0
    ax.axvline(0, color="0.5", lw=0.4)
    ax.set_title(f"{period}" + (" (airport span of notebook 18; ERA5 on disk, CCMP from 1997)"
                                if period == "full record" else ""), fontsize=5.8)
    ax.set_xlabel("trend (% of mean level per decade)", fontsize=5.5)
    ax.tick_params(labelsize=5)
    ax.set_xlim(-45, 45)
axes[0].set_yticks(yy)
axes[0].set_yticklabels([f"{s} {st.loc[s, 'name']}" for s in ORDER], fontsize=5)
h_, l_ = axes[0].get_legend_handles_labels()
seen = dict(zip(l_, h_))
axes[1].legend(seen.values(), seen.keys(), frameon=False, fontsize=4.5, loc="lower right")
fig.suptitle("Relative trends of the annual upwelling index: airport vs ERA5 / CCMP at the station "
             "(Theil–Sen, 95 % CI; filled = Mann–Kendall p < 0.05)", fontsize=6.3)
plt.tight_layout()
save_nature(fig, "figures/22_wind_products_trends.png")
plt.close(fig)
print(f"\nSaved figures/22_wind_products_*.png; step 22 complete in {time.time() - t0:.0f}s")
