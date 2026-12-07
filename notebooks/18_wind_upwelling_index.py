"""
# 18 — Upwelling wind index at the airports next to the upwelling cores

In-situ wind from METAR reports (Iowa Environmental Mesonet ASOS archive,
downloaded with scripts/data_prep/download_iem_asos_wind.py, whole record of
each station) → coastal upwelling index (offshore Ekman transport), its
seasonal cycle, annual values, trends, and its link with the chlorophyll of
the core patches of notebook 17 (definition B, P95).

Method (parameters fixed before running)
  Quality control   duplicated timestamps dropped (first kept); sknt > 50 kt
                    dropped (spikes); calm (sknt = 0) = zero wind; variable
                    direction (VRB: drct missing, sknt > 0, light shifting
                    wind) = zero stress vector, kept like the calms (dropping
                    them would bias the index upward, and their share changes
                    over the record).
  Stress            tau = rho_a Cd |U| U per report, rho_a = 1.22 kg m-3,
                    Cd = 1.3e-3, U from the METAR 10 m wind (direction = from).
  Daily value       mean of the 3-hour UTC slots (00–02, 03–05, …, 21–23) of
                    the report means; each station uses the slots present on
                    >= 50 % of its days with data (its "slot set"); a day is
                    valid only if every slot of the set is present (keeps the
                    day / night balance of each station). A station without
                    the night slots is flagged daytime-only.
  Coast             main axis (PCA) of the Natural Earth 10 m coastline
                    vertices within 150 km of the station; a = alongshore unit
                    vector pointing equatorward.
  Upwelling index   UI = (tau · a) / (rho_w f) × 100, rho_w = 1025 kg m-3,
                    f = 2 Ω sin(lat): offshore Ekman transport in m3 s-1 per
                    100 m of coast; positive = upwelling-favourable.
  Monthly           mean of valid days; month valid by the WMO "11/5" rule
                    (at most 10 missing days and no run of 5 or more
                    consecutive missing days; WMO-No. 1203, 2017); also the
                    fraction of valid days with UI > 0.
  Annual            year valid if >= 10 valid months: annual mean = mean of the
                    monthly climatology + mean monthly anomaly of the year
                    (no seasonal bias from missing months); top3 = mean of the
                    3 largest monthly UI, missing months filled with their
                    climatology + the mean anomaly of the year (a gap in the
                    upwelling season does not lower top3); upwelling-day
                    fraction.
  Trends            Theil–Sen + Mann–Kendall (Hamed–Rao variance correction
                    for serial correlation) of annual mean and top3, in two
                    periods: 2003–2024, and the full record = the longest
                    stretch of complete years (up to the last complete year)
                    with no gap longer than TREND_MAX_GAP years.
  Trend validity    (fixed before looking at the trends) a trend is valid only
                    if (1) coverage: >= 80 % of the years of the period are
                    valid (WMO-No. 1203 normals rule), no more than 3
                    consecutive missing years, the first / last valid year
                    within 2 years of the period ends, and >= 20 valid years
                    for the full record; (2) homogeneity of the observing
                    practice: no Pettitt change point (p < 0.05) with a step
                    >= 5 percentage points in the yearly share of reports
                    without a direction (calm + VRB). Those reports are zero
                    stress, so a step of 5 points shifts the index by ~5 %
                    whatever the real wind did. A Pettitt test on the annual
                    UI itself is reported as a diagnostic only (a real shift
                    is possible). BH-FDR over the valid trends (stations × 2
                    metrics) within each period; invalid trends are reported
                    with their reason and left out of the FDR family.
  Chl link          every patch–station pair of stations_cores_P95.csv (core
                    patches rebuilt exactly as in the download script):
                    monthly mean Chl of the patch (log10), 2003–2024;
                    Pearson r of monthly anomalies (UI vs Chl at lag 0 and
                    with Chl one month later), p with effective n =
                    n (1 − r1x r1y) / (1 + r1x r1y), lag-1 autocorrelations
                    from consecutive months only, product clipped at 0
                    (n_eff <= n); Spearman of annual mean UI vs
                    annual mean Chl and of annual top3 UI vs annual peak Chl.

Env WIND_DIR (default /data/mgg/InSitu/IEM_ASOS), CORE_PCT (95).

Outputs
  results/18_wind_stations.csv        station, coast angle, slot set, coverage
  results/18_wind_ui_{daily,monthly,annual}.csv
  results/18_wind_ui_trends.csv
  results/18_wind_chl_links.csv
  figures/P{pct}/18_wind_ui_climatology.png, 18_wind_ui_annual.png, 18_wind_chl_links.png
"""

import os
import time
import warnings
import matplotlib
matplotlib.use("Agg")
from pathlib import Path
import sys
sys.path.insert(0, str(Path.cwd()))
from src.visualization.style import set_nature_style, save_nature, DOUBLE_COL_WIDTH
set_nature_style()

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.io.shapereader as shpreader
from scipy import stats
from scipy.sparse.csgraph import connected_components

from src.utils.config import DATA_DIR, MODISA_FILE
from src.preprocessing.ingestion import load_chlorophyll_dataset
from src.models.clustering import pixel_neighbour_graph
from src.statistics.regional import regional_monthly
from src.statistics.significance import mann_kendall, fdr_bh, pettitt_test
from src.visualization.maps import _add_map_basics

warnings.simplefilter("ignore", RuntimeWarning)

WIND_DIR = Path(os.environ.get("WIND_DIR", "/data/mgg/InSitu/IEM_ASOS"))
_p = os.environ.get("CORE_PCT", "95")
PCT = float(_p) if "." in _p else int(_p)
YEARS = (2003, 2024)
RHO_A, CD, RHO_W, OMEGA = 1.22, 1.3e-3, 1025.0, 7.2921e-5
KT = 0.514444
MAX_KT = 50
COAST_RADIUS_KM = 150
MONTH_MAX_MISSING, MONTH_MAX_RUN = 10, 4             # WMO 11/5 rule
MIN_MONTHS = 10
TREND_MIN_FRAC, TREND_MAX_GAP, TREND_END_TOL, MIN_YEARS_FULL = 0.8, 3, 2, 20
HOMOG_P, HOMOG_STEP = 0.05, 5.0                     # Pettitt on the yearly % of calm + VRB reports
PATCH_GAP, MIN_PATCH = 0.15, 100                    # as scripts/data_prep/download_iem_asos_wind.py
REGIME_NAMES = {0: "C0 south spring", 1: "C1 south winter", 2: "C2 north permanent"}
REGIME_COLORS = {0: "#d62728", 1: "#1f77b4", 2: "#2ca02c"}
t0 = time.time()

links = pd.read_csv(WIND_DIR / f"stations_cores_P{PCT}.csv")
stations = links.drop_duplicates("station").set_index("station")[["name", "country", "lat", "lon", "coord_fixed"]]
ORDER = (stations.sort_values("lat").index.tolist())


def km_xy(lat, lon, lat0, lon0):
    return (np.asarray(lon) - lon0) * 111.32 * np.cos(np.radians(lat0)), (np.asarray(lat) - lat0) * 110.57


# ---------------- coastline orientation ----------------
pts = []
for geom in shpreader.Reader(shpreader.natural_earth("10m", "physical", "coastline")).geometries():
    for line in getattr(geom, "geoms", [geom]):
        xy = np.asarray(line.coords)
        keep = (xy[:, 0] > -26) & (xy[:, 0] < -4) & (xy[:, 1] > 5) & (xy[:, 1] < 30)
        if keep.any():
            pts.append(xy[keep])
pts = np.vstack(pts)
coast = {}
for sid, s in stations.iterrows():
    x, y = km_xy(pts[:, 1], pts[:, 0], s.lat, s.lon)
    near = np.hypot(x, y) <= COAST_RADIUS_KM
    X = np.column_stack([x[near], y[near]])
    X = X - X.mean(0)
    _, _, vt = np.linalg.svd(X, full_matrices=False)
    a = vt[0] if vt[0][1] < 0 else -vt[0]                              # equatorward
    coast[sid] = dict(ax=a[0], ay=a[1], coast_angle_deg=float(np.degrees(np.arctan2(a[0], a[1])) % 360),
                      n_coast_vertices=int(near.sum()))
print(f"Coast axes done ({time.time() - t0:.0f}s)")

# ---------------- wind → daily UI ----------------
daily, st_rows, nodir = {}, [], {}
for sid in ORDER:
    s = stations.loc[sid]
    w = pd.read_csv(WIND_DIR / f"asos_wind_{sid}.csv", usecols=["valid", "drct", "sknt"])
    w["valid"] = pd.to_datetime(w["valid"])
    n_raw = len(w)
    w = w.drop_duplicates("valid").dropna(subset=["sknt"])
    n_spike = int((w["sknt"] > MAX_KT).sum())
    w = w[w["sknt"] <= MAX_KT]
    w = w.copy()
    vrb = w["drct"].isna() & (w["sknt"] > 0)
    w.loc[(w["sknt"] == 0) | vrb, "drct"] = 0.0
    spd = w["sknt"].values * KT
    th = np.radians(w["drct"].values)
    u, v = -spd * np.sin(th), -spd * np.cos(th)
    w["tx"], w["ty"] = RHO_A * CD * spd * u, RHO_A * CD * spd * v
    w.loc[vrb, ["tx", "ty"]] = 0.0                                      # VRB: no mean direction → zero stress
    w["day"], w["slot"] = w["valid"].dt.floor("D"), w["valid"].dt.hour // 3
    nodir[sid] = 100 * ((w["sknt"] == 0) | vrb).groupby(w["valid"].dt.year).mean()
    sl = w.groupby(["day", "slot"])[["tx", "ty"]].mean()
    present = sl.reset_index().groupby("slot")["day"].nunique() / w["day"].nunique()
    slots = sorted(present[present >= 0.5].index.tolist())
    sl = sl.reset_index()
    sl = sl[sl["slot"].isin(slots)]
    d = sl.groupby("day").agg(tx=("tx", "mean"), ty=("ty", "mean"), n_slots=("slot", "nunique"))
    d = d[d["n_slots"] == len(slots)]
    f = 2 * OMEGA * np.sin(np.radians(s.lat))
    c = coast[sid]
    d["tau_along"] = d["tx"] * c["ax"] + d["ty"] * c["ay"]
    d["ui"] = d["tau_along"] / (RHO_W * f) * 100
    daily[sid] = d
    st_rows.append(dict(station=sid, name=s["name"], country=s.country, lat=s.lat, lon=s.lon,
                        coord_fixed=bool(s.coord_fixed), **c, slots_utc=",".join(f"{3 * k:02d}" for k in slots),
                        daytime_only=not ({0, 1} <= set(slots)), reports=n_raw, spikes_removed=n_spike,
                        variable_dir_zero_stress=int(vrb.sum()), valid_days=len(d),
                        first_day=d.index.min().date(), last_day=d.index.max().date()))
st_tab = pd.DataFrame(st_rows)
print(f"Daily UI done ({time.time() - t0:.0f}s)")

# ---------------- monthly and annual ----------------
mon_rows, ann_rows = [], []
monthly = {}
for sid in ORDER:
    d = daily[sid]
    g = d["ui"].resample("MS")
    m = pd.DataFrame({"ui": g.mean(), "n_days": g.count(), "upw_frac": (d["ui"] > 0).resample("MS").mean()})
    # WMO 11/5 rule on the calendar days of each month
    have = pd.Series(1, index=d.index).reindex(pd.date_range(m.index.min(), m.index.max() + pd.offsets.MonthEnd(0),
                                                            freq="D"), fill_value=0)
    miss = have.eq(0)
    run = miss.groupby((~miss).cumsum()).cumsum()                   # length of the current missing run
    m["missing_days"] = miss.resample("MS").sum().reindex(m.index)
    m["max_missing_run"] = run.resample("MS").max().reindex(m.index)
    m = m[(m["missing_days"] <= MONTH_MAX_MISSING) & (m["max_missing_run"] <= MONTH_MAX_RUN)]
    monthly[sid] = m
    mon_rows.append(m.assign(station=sid).reset_index(names="month"))
    clim = m["ui"].groupby(m.index.month).mean()
    anom = m["ui"] - clim.reindex(m.index.month).values
    for y, gy in m.groupby(m.index.year):
        if len(gy) < MIN_MONTHS:
            continue
        a_y = float(anom[gy.index].mean())
        filled = (clim + a_y).reindex(range(1, 13))                     # missing months: climatology + anomaly
        filled[gy.index.month] = gy["ui"].values
        ann_rows.append(dict(station=sid, year=int(y), n_months=len(gy),
                             ui_mean=float(clim.mean() + a_y),
                             ui_top3=float(filled.nlargest(3).mean()),
                             upw_day_frac=float((gy["upw_frac"] * gy["n_days"]).sum() / gy["n_days"].sum())))
mon_tab = pd.concat(mon_rows, ignore_index=True)
ann = pd.DataFrame(ann_rows)
cov = ann.groupby("station").agg(valid_years=("year", "size"), first_year=("year", "min"), last_year=("year", "max"))
cov["valid_years_2003_2024"] = ann[ann["year"].between(*YEARS)].groupby("station").size()
st_tab = st_tab.merge(cov, left_on="station", right_index=True, how="left")
st_tab.to_csv("results/18_wind_stations.csv", index=False)
pd.concat([d.assign(station=k).reset_index(names="day") for k, d in daily.items()]).to_csv(
    "results/18_wind_ui_daily.csv", index=False)
mon_tab.to_csv("results/18_wind_ui_monthly.csv", index=False)
ann.to_csv("results/18_wind_ui_annual.csv", index=False)
with pd.option_context("display.width", 250):
    print("\n=== Stations ===")
    print(st_tab[["station", "name", "lat", "coast_angle_deg", "n_coast_vertices", "slots_utc", "daytime_only",
                  "spikes_removed", "variable_dir_zero_stress", "valid_days", "valid_years", "first_year",
                  "last_year", "valid_years_2003_2024"]].round(1).to_string(index=False))

# ---------------- trends (with validity checks) ----------------
last_day = max(d.index.max() for d in daily.values())
LAST_COMPLETE_YEAR = last_day.year if (last_day.month, last_day.day) == (12, 31) else last_day.year - 1


def full_record_span(years):
    """Longest stretch of valid years (<= LAST_COMPLETE_YEAR) with no gap longer than TREND_MAX_GAP."""
    ys = sorted(y for y in years if y <= LAST_COMPLETE_YEAR)
    if not ys:
        return None
    segs, start = [], ys[0]
    for a, b in zip(ys[:-1], ys[1:]):
        if b - a - 1 > TREND_MAX_GAP:
            segs.append((start, a))
            start = b
    segs.append((start, ys[-1]))
    return max(segs, key=lambda ab: (ab[1] - ab[0], ab[1]))


tr_rows = []
for period in ("2003–2024", "full record"):
    for sid in ORDER:
        ys_all = ann.loc[ann["station"] == sid, "year"].tolist()
        span = YEARS if period == "2003–2024" else full_record_span(ys_all)
        if span is None:
            continue
        y0, y1 = span
        a = ann[(ann["station"] == sid) & ann["year"].between(y0, y1)].sort_values("year")
        ys = a["year"].tolist()
        n_period = y1 - y0 + 1
        gaps = np.diff([y0 - 1] + ys + [y1 + 1]) - 1 if ys else np.array([n_period])
        max_gap = int(gaps[1:-1].max()) if len(ys) > 1 else (0 if ys else n_period)
        cov = len(ys) / n_period
        reasons = []
        if cov < TREND_MIN_FRAC:
            reasons.append(f"{100 * cov:.0f}% of years")
        if max_gap > TREND_MAX_GAP:
            reasons.append(f"gap {max_gap} yr")
        if ys and (ys[0] - y0 > TREND_END_TOL or y1 - ys[-1] > TREND_END_TOL):
            reasons.append(f"covers {ys[0]}–{ys[-1]}")
        if period == "full record" and len(ys) < MIN_YEARS_FULL:
            reasons.append(f"{len(ys)} yr < {MIN_YEARS_FULL}")
        # homogeneity of the observing practice: yearly share of calm + VRB reports
        nd = nodir[sid].reindex(ys).dropna()
        pt = pettitt_test(nd.values) if len(nd) >= 8 else {"index": -1, "p_value": np.nan}
        step = (float(nd.iloc[pt["index"] + 1:].median() - nd.iloc[:pt["index"] + 1].median())
                if pt["index"] >= 0 else np.nan)
        nd_year = int(nd.index[pt["index"] + 1]) if pt["index"] >= 0 else np.nan
        if np.isfinite(pt["p_value"]) and pt["p_value"] < HOMOG_P and abs(step) >= HOMOG_STEP:
            reasons.append(f"calm+VRB step {step:+.0f} pts in {nd_year}")
        for met in ("ui_mean", "ui_top3"):
            row = dict(period=period, station=sid, metric=met, start=y0, end=y1, n_years=len(ys),
                       first_year=ys[0] if ys else np.nan, last_year=ys[-1] if ys else np.nan,
                       coverage_pct=100 * cov, max_gap_years=max_gap, mean=a[met].mean(),
                       nodir_pct_median=float(nd.median()) if len(nd) else np.nan,
                       nodir_break_p=pt["p_value"], nodir_break_year=nd_year, nodir_step_pts=step,
                       valid=not reasons, invalid_reason="; ".join(reasons))
            if len(ys) >= 8:
                pu = pettitt_test(a[met].values)
                row.update(ui_break_p=pu["p_value"], ui_break_year=int(ys[pu["index"] + 1]))
                mk = mann_kendall(a[met].reset_index(drop=True), x=a["year"].values, method="hamed_rao")
                row.update(slope_per_decade=mk["slope_per_decade"], slope_lo_per_decade=mk["slope_lo_per_decade"],
                           slope_hi_per_decade=mk["slope_hi_per_decade"], intercept=mk["intercept"],
                           mk_p=mk["p_value"])
            tr_rows.append(row)
tr = pd.DataFrame(tr_rows)
tr["mk_q"] = np.nan
for period, g in tr.groupby("period"):
    ok = g["valid"] & g["mk_p"].notna()
    tr.loc[g.index[ok], "mk_q"] = fdr_bh(g.loc[ok, "mk_p"].values)
tr["pct_of_mean_per_decade"] = 100 * tr["slope_per_decade"] / tr["mean"]
tr.to_csv("results/18_wind_ui_trends.csv", index=False)
with pd.option_context("display.width", 250, "display.max_rows", 100, "display.max_colwidth", 60):
    print(f"\n=== Trend validity (last complete year {LAST_COMPLETE_YEAR}) ===")
    print(tr[tr["metric"] == "ui_mean"][["period", "station", "start", "end", "n_years", "coverage_pct",
                                         "max_gap_years", "nodir_pct_median", "nodir_break_p", "nodir_break_year",
                                         "nodir_step_pts", "valid", "invalid_reason"]].round(3).to_string(index=False))
    print("\n=== Trends of the upwelling index (m3 s-1 per 100 m, per decade) ===")
    print(tr.dropna(subset=["mk_p"])[["period", "station", "metric", "valid", "n_years", "start", "end", "mean",
                                      "slope_per_decade", "slope_lo_per_decade", "slope_hi_per_decade",
                                      "pct_of_mean_per_decade", "mk_p", "mk_q", "ui_break_p", "ui_break_year"]]
          .round(3).to_string(index=False))

# ---------------- Chl of the core patches ----------------
ds = load_chlorophyll_dataset(DATA_DIR / MODISA_FILE, apply_mask=False)
chl = ds["chl"].transpose("time", ...)
ncol = chl.shape[2]
vals = chl.values.reshape(chl.shape[0], -1)
z = np.load(f"results/17_cores_P{PCT}.npz")
flat = z["ys_idx"] * ncol + z["xs_idx"]
core, regime, lat_s, lon_s = z["core_B"], z["regime"], z["lat_sel"], z["lon_sel"]
patch_idx, patch_ll = {}, {}
for r in np.unique(regime):
    m = np.flatnonzero(core & (regime == r))
    g, _ = pixel_neighbour_graph(lat_s[m], lon_s[m], radius_deg=PATCH_GAP)
    n, lab = connected_components(g, directed=False)
    for k in range(n):
        i = m[lab == k]
        if i.size >= MIN_PATCH:
            name = f"C{r} {lat_s[i].min():.1f}–{lat_s[i].max():.1f}°N"
            patch_idx[name], patch_ll[name] = flat[i], (lat_s[i], lon_s[i], int(r))
assert set(links["patch"]) == set(patch_idx), "core patches differ from the download script"
chl_m = {}
for name, idx in patch_idx.items():
    s_ = regional_monthly(vals, chl.time.values, idx)
    chl_m[name] = np.log10(s_[(s_.index.year >= YEARS[0]) & (s_.index.year <= YEARS[1])])
print(f"Chl of {len(patch_idx)} core patches done ({time.time() - t0:.0f}s)")


def anomalies(s):
    return s - s.groupby(s.index.month).transform("mean")


def r_neff(x, y):
    """Pearson r with effective n; x, y on the full monthly index (NaN = missing), so the
    lag-1 autocorrelations only pair consecutive months."""
    ok = x.notna() & y.notna()
    n = int(ok.sum())
    if n < 24:
        return np.nan, np.nan, n
    r = np.corrcoef(x[ok], y[ok])[0, 1]
    r1 = x.autocorr(1) * y.autocorr(1)
    r1 = max(float(r1), 0.0) if np.isfinite(r1) else 0.0
    neff = n * (1 - r1) / (1 + r1)
    t = r * np.sqrt((neff - 2) / (1 - r ** 2))
    return r, 2 * stats.t.sf(abs(t), neff - 2), n


lk_rows = []
for _, L in links.iterrows():
    mu = monthly[L.station]["ui"]
    mu = mu[(mu.index.year >= YEARS[0]) & (mu.index.year <= YEARS[1])]
    cm = chl_m[L.patch]
    full = pd.date_range(f"{YEARS[0]}-01-01", f"{YEARS[1]}-12-01", freq="MS")
    au, ac = anomalies(mu).reindex(full), anomalies(cm).reindex(full)
    r0, p0, n0 = r_neff(au, ac)
    r1, p1, n1 = r_neff(au, ac.shift(-1))
    # annual Chl: complete years, mean and peak month (linear units → log10 for the mean)
    cl = (10 ** cm).to_frame("chl")
    ca = cl.groupby(cl.index.year)["chl"].agg(["count", "mean", "max"])
    ca = ca[ca["count"] == 12]
    aa = ann[ann["station"] == L.station].set_index("year").join(ca, how="inner")
    rs_mean = stats.spearmanr(aa["ui_mean"], aa["mean"]) if len(aa) >= 10 else (np.nan, np.nan)
    rs_peak = stats.spearmanr(aa["ui_top3"], aa["max"]) if len(aa) >= 10 else (np.nan, np.nan)
    lk_rows.append(dict(regime=L.regime, patch=L.patch, station=L.station, name=L["name"], dist_km=L.dist_km,
                        closest=L.closest, n_months=n0, r_anom_lag0=r0, p_lag0=p0, r_anom_chl_lag1=r1, p_lag1=p1,
                        n_years=len(aa), rho_annual_mean=rs_mean[0], p_annual_mean=rs_mean[1],
                        rho_top3_vs_peak=rs_peak[0], p_top3_vs_peak=rs_peak[1]))
lk = pd.DataFrame(lk_rows)
lk.to_csv("results/18_wind_chl_links.csv", index=False)
with pd.option_context("display.width", 250):
    print("\n=== Chl of the core patch vs upwelling index (2003–2024) ===")
    print(lk.drop(columns=["regime", "name"]).round(3).to_string(index=False))

# ---------------- figure 1: map + monthly climatology (UI bars, Chl of the closest patch) ----------------
Path(f"figures/P{PCT}").mkdir(parents=True, exist_ok=True)
home = lk.sort_values("dist_km").drop_duplicates("station").set_index("station")["patch"]
fig = plt.figure(figsize=(DOUBLE_COL_WIDTH, 5.0))
gs = fig.add_gridspec(5, 3, width_ratios=[1.15, 1, 1], hspace=0.65, wspace=0.45)
axm = fig.add_subplot(gs[:, 0], projection=ccrs.PlateCarree())
_add_map_basics(axm, extent=[-19.5, -14.5, 10, 25])
for name, (la, lo, r) in patch_ll.items():
    axm.scatter(lo, la, s=0.6, color=REGIME_COLORS[r], lw=0, transform=ccrs.PlateCarree(), rasterized=True)
for sid, s in stations.iterrows():
    c = coast[sid]
    axm.plot(s.lon, s.lat, "k^", ms=3, transform=ccrs.PlateCarree())
    axm.annotate("", xy=(s.lon + 0.6 * c["ax"], s.lat + 0.6 * c["ay"]), xytext=(s.lon, s.lat),
                 arrowprops=dict(arrowstyle="->", lw=0.6, color="k"), xycoords=ccrs.PlateCarree()._as_mpl_transform(axm))
    axm.text(s.lon + 0.15, s.lat + 0.12, sid, fontsize=4.5, transform=ccrs.PlateCarree())
for r, col in REGIME_COLORS.items():
    axm.scatter([], [], s=6, color=col, label=f"{REGIME_NAMES[r]} core (B)")
axm.legend(frameon=False, fontsize=4.5, loc="lower left")
axm.set_title("Airports, core patches, equatorward\nalongshore axis (arrows)", fontsize=6)
mo = np.arange(1, 13)
for k, sid in enumerate(ORDER[::-1]):
    ax = fig.add_subplot(gs[k % 5, 1 + k // 5])
    mu = monthly[sid]["ui"]
    mu = mu[(mu.index.year >= YEARS[0]) & (mu.index.year <= YEARS[1])]
    cl = mu.groupby(mu.index.month)
    ax.bar(mo, cl.mean().reindex(mo), yerr=cl.std().reindex(mo), color="0.55", width=0.7,
           error_kw=dict(lw=0.4, capsize=0))
    ax.axhline(0, color="k", lw=0.3)
    ax.set_xticks(mo)
    ax.set_xticklabels(list("JFMAMJJASOND"), fontsize=4.5)
    ax.tick_params(labelsize=4.5)
    info = st_tab.set_index("station").loc[sid]
    ax.set_title(f"{sid} {info['name']} ({info['valid_years_2003_2024']:.0f} yrs)"
                 f"{' daytime' if info['daytime_only'] else ''}", fontsize=5)
    if sid in home.index:
        p = home[sid]
        cm = 10 ** chl_m[p]
        ax2 = ax.twinx()
        ax2.plot(mo, cm.groupby(cm.index.month).mean().reindex(mo), color=REGIME_COLORS[patch_ll[p][2]], lw=0.9)
        ax2.tick_params(labelsize=4.5, colors=REGIME_COLORS[patch_ll[p][2]])
    if k % 5 == 2 and k // 5 == 0:
        ax.set_ylabel("UI (m³ s⁻¹ per 100 m)", fontsize=5)
fig.suptitle(f"Upwelling index from airport wind (IEM METAR, {YEARS[0]}–{YEARS[1]}; bars mean ± sd of monthly UI) "
             f"and Chl-a of the nearest core patch (line, mg m⁻³)", fontsize=6.5, y=0.995)
save_nature(fig, f"figures/P{PCT}/18_wind_ui_climatology.png")
plt.close(fig)

# ---------------- figure 2: annual series and trends ----------------
X0 = 1978                                            # GOOY 1944–45 are isolated years, outside any trend period
fig, axes = plt.subplots(5, 2, figsize=(DOUBLE_COL_WIDTH, 6.6), sharex=True)
for ax, sid in zip(axes.T.ravel(), ORDER[::-1]):
    a = ann[ann["station"] == sid].set_index("year")
    a = a.reindex(range(int(a.index.min()), int(a.index.max()) + 1)) if len(a) else a   # NaN breaks the line at gaps
    ax.axvspan(YEARS[0], YEARS[1] + 1, color="0.93", lw=0)
    ax.plot(a.index + 0.5, a["ui_mean"], "o-", color="k", lw=0.6, ms=1.8, mfc="white", mew=0.4, label="annual mean")
    ax.plot(a.index + 0.5, a["ui_top3"], "s--", color="0.5", lw=0.5, ms=1.5, mfc="white", mew=0.4,
            label="3 strongest months")
    txt = []
    for period, col, lw in (("full record", "#d62728", 1.4), ("2003–2024", "#1f77b4", 0.9)):
        t = tr[(tr["period"] == period) & (tr["station"] == sid) & (tr["metric"] == "ui_mean")]
        if t.empty:
            continue
        t = t.iloc[0]
        lab = "2003–24" if period == "2003–2024" else f"{t.start}–{str(t.end)[-2:]}"
        if t.valid and np.isfinite(t.get("mk_p", np.nan)):
            yy = np.array([t.first_year, t.last_year])
            ax.plot(yy + 0.5, t.intercept + t.slope_per_decade / 10 * yy, color=col, lw=lw)
            sig = "**" if t.mk_q < 0.05 else ("*" if t.mk_p < 0.05 else ("·" if t.mk_p < 0.1 else ""))
            txt.append(f"{lab}: {t.slope_per_decade:+.1f}{sig} /dec (p {t.mk_p:.2f})")
        elif period == "2003–2024" or t.n_years >= 8:
            txt.append(f"{lab}: not valid ({t.invalid_reason})")
    ax.set_title(f"{sid} {stations.loc[sid, 'name']}", fontsize=5.5, loc="left", pad=2)
    ax.text(0.01, 0.97, "\n".join(txt[::-1]), transform=ax.transAxes, fontsize=4.2, va="top")
    ax.tick_params(labelsize=4.8)
    ax.set_xlim(X0, 2027)
    ax.margins(y=0.35)
    if a.empty or a["ui_mean"].notna().sum() == 0:
        ax.text(0.5, 0.4, "no valid year", transform=ax.transAxes, ha="center", fontsize=5, color="0.4")
axes[0, 1].legend(frameon=False, fontsize=4.5, loc="lower right")
axes[2, 0].set_ylabel("UI (m³ s⁻¹ per 100 m)", fontsize=5.5)
fig.suptitle("Annual upwelling index at the airports (years with ≥ 10 valid months, WMO 11/5 months; grey = 2003–2024; "
             f"from {X0}). Trend of the annual mean only where valid\n(≥ 80 % of years, gaps ≤ 3 yr, ends covered, "
             "no calm+VRB step): blue 2003–2024, red full record; · p<0.1 * p<0.05 ** FDR q<0.05",
             fontsize=5.8, y=0.999)
plt.tight_layout()
save_nature(fig, f"figures/P{PCT}/18_wind_ui_annual.png")
plt.close(fig)

# ---------------- figure 3: Chl–UI correlations per patch–station link ----------------
fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_COL_WIDTH, 2.8), sharey=True)
lab = [f"{r.patch} – {r.station}{' (closest)' if r.closest else ''}" for r in lk.itertuples()]
yy = np.arange(len(lk))[::-1]
for ax, cols, title in ((axes[0], (("r_anom_lag0", "p_lag0", "lag 0"), ("r_anom_chl_lag1", "p_lag1", "Chl +1 month")),
                         "Monthly anomalies, Pearson r"),
                        (axes[1], (("rho_annual_mean", "p_annual_mean", "annual mean"),
                                   ("rho_top3_vs_peak", "p_top3_vs_peak", "top3 UI vs Chl peak")),
                         "Annual values, Spearman ρ")):
    for j, (c, pc, ln) in enumerate(cols):
        colr = [REGIME_COLORS[int(p_[1])] for p_ in lk["patch"]]
        ax.barh(yy + (0.2 if j == 0 else -0.2), lk[c], height=0.38, color=colr, alpha=1 if j == 0 else 0.45,
                label=ln)
        for y_, v, p_ in zip(yy, lk[c], lk[pc]):
            if p_ < 0.05:
                ax.text(v + (0.02 if v >= 0 else -0.02), y_ + (0.2 if j == 0 else -0.2), "*", fontsize=6,
                        ha="left" if v >= 0 else "right", va="center")
    ax.axvline(0, color="k", lw=0.4)
    ax.set_title(title, fontsize=6)
    ax.tick_params(labelsize=4.8)
    ax.legend(frameon=False, fontsize=4.5, loc="lower right")
axes[0].set_yticks(yy)
axes[0].set_yticklabels(lab, fontsize=4.6)
fig.suptitle(f"Chl-a of the core patches vs airport upwelling index, {YEARS[0]}–{YEARS[1]} "
             "(* p < 0.05; monthly p with effective n)", fontsize=6.5)
plt.tight_layout()
save_nature(fig, f"figures/P{PCT}/18_wind_chl_links.png")
plt.close(fig)
print(f"\nSaved figures/P{PCT}/18_wind_*.png; step 18 complete in {time.time() - t0:.0f}s")
