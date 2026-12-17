#!/usr/bin/env python3
"""
download_iem_asos_wind.py

In-situ wind (speed and direction) at the airports closest to the upwelling
cores of notebook 17, from the Iowa Environmental Mesonet (IEM) ASOS/METAR
archive.

Steps
  1. Station lists of the IEM networks along the Canary EBUS coast
     (https://mesonet.agron.iastate.edu/geojson/network/<NET>.geojson).
  2. Each core (notebook 17, definition B Gi* hotspots, per regime) is split
     into connected patches (pixels within --patch-gap deg, the Gi* radius);
     patches with >= --min-patch pixels are kept. For each patch: distance of
     every station to its nearest patch pixel (great circle); the closest
     station and every station within --radius-km are kept.
  3. METAR wind (drct, sknt) of the kept stations, the whole IEM archive
     (archive_begin of each station → today), routine and special reports,
     UTC, one request per station and year, cached in yearly/<ICAO>/; a
     re-run fetches missing years, the current one, and any year whose cached
     file was written before that year was over (+ FINAL_LAG_DAYS for late
     reports), so a year cached while still running is completed
     (https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py).
     Requests are throttled (--pause s) as IEM asks.

Nothing is filtered or averaged here: the raw METAR values are written as they
come (missing = empty), plus wind speed in m/s (1 kt = 0.514444 m/s). Calm
reports are drct = 0, sknt = 0; variable direction (VRB) comes as missing drct.

Usage
  python scripts/data_prep/download_iem_asos_wind.py [--pct 95] [--radius-km 30] [--min-patch 100]
      [--dest /data/mgg/InSitu/IEM_ASOS] [--start-year Y] [--end YYYY-MM-DD] [--extra GMML,GMAT,GCFV,GMMI] [--list-only]

Outputs (in --dest)
  stations_cores_P{pct}.csv           core patch → station links: distance, closest flag
  stations_extra.csv                  --extra stations (no core patch): Laâyoune GMML and Tan-Tan GMAT,
                                      either side of Cape Juby, and Fuerteventura GCFV (offshore
                                      reference: open sea upwind for N–ENE winds, unlike Lanzarote GCRR,
                                      with 150–330 m relief 3–20 km to the N–NNE), and Essaouira GMMI
                                      (31.5 N, north of the cores; long, nearly continuous record
                                      that covers the 1982–1999 gap of the southern airports)
  asos_wind_<ICAO>.csv                station, valid (UTC), lon, lat, drct (deg), sknt (kt), wspd_ms
  yearly/<ICAO>/<ICAO>_<year>.csv     raw IEM responses (cache)
  download_log_P{pct}.csv             rows, first / last report, years with data and with >= 50 % of hours, calm and variable-direction %
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

NETWORKS = ["PT__ASOS", "ES__ASOS", "MA__ASOS", "EH__ASOS", "MR__ASOS", "SN__ASOS",
            "GM__ASOS", "GW__ASOS", "GN__ASOS", "CV__ASOS"]
IEM = "https://mesonet.agron.iastate.edu"
UA = {"User-Agent": "chl-ebus-research-script/1.0 (python urllib)"}
# Station positions: the IEM coordinates are rounded to 1' and some are wrong, so every station used here
# takes the aerodrome reference point of OurAirports (https://ourairports.com, airports.csv, 2026-12-15;
# GQNN, closed in 2016, is OurAirports MR-0013). Largest IEM errors: GQNO Nouakchott–Oumtounsy listed at
# 22.26 N, 10.37 W (desert, ~600 km); GBYD Banjul at 13.20 N (15.5 km S of the airport); GMMI Essaouira
# at the town on the shore (16 km NW of the airport, which is inland at 117 m); GMML 2.8 km; GOGS 1.7 km.
COORD_FIX = {"GGOV": (11.8943, -15.6536), "GOGS": (12.3953, -16.7480), "GBYD": (13.3380, -16.6522),
             "GOBD": (14.6709, -17.0728), "GOOY": (14.7423, -17.4792), "GOSS": (16.0498, -16.4610),
             "GQNN": (18.09754, -15.948222), "GQNO": (18.31, -15.969722), "GQPP": (20.9324, -17.0302),
             "GMMH": (23.7183, -15.9320), "GMML": (27.142467, -13.224947), "GCFV": (28.4527, -13.8638),
             "GMAT": (28.4476, -11.1617), "GMMI": (31.397499, -9.68167)}
REGIME_NAMES = {0: "C0 south spring", 1: "C1 south winter", 2: "C2 north permanent"}
FINAL_LAG_DAYS = 7          # a year file is final only if written this long after the year ended


def get(url: str, tries: int = 4) -> bytes:
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=300) as r:
                return r.read()
        except Exception as e:                                        # noqa: BLE001
            if k == tries - 1:
                raise
            print(f"  retry {k + 1} after {e}")
            time.sleep(10 * (k + 1))


def haversine_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pct", default="95")
    ap.add_argument("--radius-km", type=float, default=30.0,
                    help="keep every station within this distance of a core patch (plus the closest one)")
    ap.add_argument("--min-patch", type=int, default=100, help="smallest core patch, in pixels (~4 km)")
    ap.add_argument("--patch-gap", type=float, default=0.15, help="pixels closer than this (deg) join one patch")
    ap.add_argument("--dest", default="/data/mgg/InSitu/IEM_ASOS")
    ap.add_argument("--start-year", type=int, default=None,
                    help="first year (default: the station's archive_begin in IEM)")
    ap.add_argument("--end", default=None, help="exclusive end date YYYY-MM-DD (default: tomorrow, UTC)")
    ap.add_argument("--pause", type=float, default=3.0)
    ap.add_argument("--extra", default="GMML,GMAT,GCFV,GMMI",
                    help="stations downloaded too, with no core patch (comma list; '' = none)")
    ap.add_argument("--list-only", action="store_true")
    args = ap.parse_args()
    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)

    # 1. stations
    rows = []
    for net in NETWORKS:
        d = json.loads(get(f"{IEM}/geojson/network/{net}.geojson"))
        for f in d["features"]:
            p = f["properties"]
            lon, lat = f["geometry"]["coordinates"][:2]
            rows.append(dict(network=net, station=p["sid"], name=p["sname"], country=p.get("country"),
                             lat=lat, lon=lon, elevation=p.get("elevation"),
                             archive_begin=p.get("archive_begin"), archive_end=p.get("archive_end")))
    st = pd.DataFrame(rows).drop_duplicates("station")
    st["coord_fixed"] = st["station"].isin(list(COORD_FIX))
    for sid, (la, lo) in COORD_FIX.items():
        st.loc[st["station"] == sid, ["lat", "lon"]] = la, lo
    print(f"{len(st)} stations in {len(NETWORKS)} IEM networks")

    # 2. core patches (definition B) and their stations
    from scipy.sparse.csgraph import connected_components
    from src.models.clustering import pixel_neighbour_graph
    z = np.load(f"results/17_cores_P{args.pct}.npz")
    core, regime, lat_s, lon_s = z["core_B"], z["regime"], z["lat_sel"], z["lon_sel"]
    links = []
    for r in np.unique(regime):
        m = np.flatnonzero(core & (regime == r))
        g, _ = pixel_neighbour_graph(lat_s[m], lon_s[m], radius_deg=args.patch_gap)
        n, lab = connected_components(g, directed=False)
        for k in range(n):
            i = m[lab == k]
            if i.size < args.min_patch:
                continue
            patch = f"C{r} {lat_s[i].min():.1f}–{lat_s[i].max():.1f}°N"
            d = haversine_km(st["lat"].values[:, None], st["lon"].values[:, None],
                             lat_s[i][None, :], lon_s[i][None, :]).min(axis=1)
            for j in np.flatnonzero((d <= args.radius_km) | (d == d.min())):
                links.append(dict(regime=REGIME_NAMES.get(int(r), f"C{r}"), patch=patch, patch_pixels=int(i.size),
                                  **st.iloc[j][["station", "name", "country", "lat", "lon", "archive_begin", "archive_end",
                                                "coord_fixed"]].to_dict(),
                                  dist_km=float(d[j]), closest=bool(d[j] == d.min())))
    links = pd.DataFrame(links).sort_values(["regime", "patch", "dist_km"])
    links.to_csv(dest / f"stations_cores_P{args.pct}.csv", index=False)
    with pd.option_context("display.width", 250):
        print(links.round(1).to_string(index=False))
    extra = [x for x in args.extra.split(",") if x and x not in set(links["station"])]
    st[st["station"].isin(extra)][["station", "name", "country", "lat", "lon", "archive_begin", "archive_end",
                                   "coord_fixed"]].to_csv(dest / "stations_extra.csv", index=False)
    kept_ids = list(links["station"].unique()) + extra
    print(f"{len(kept_ids)} stations to download: {', '.join(kept_ids)}")
    if args.list_only:
        return

    # 3. METAR wind: whole archive of each station, one cached file per year
    end = pd.Timestamp(args.end) if args.end else pd.Timestamp.utcnow().tz_localize(None).normalize() + pd.Timedelta(days=1)
    begin = st.set_index("station")["archive_begin"]
    log = []
    for sid in kept_ids:
        y0 = args.start_year if args.start_year else (
            pd.Timestamp(begin[sid]).year if pd.notna(begin[sid]) and begin[sid] else 1940)
        cache = dest / "yearly" / sid
        cache.mkdir(parents=True, exist_ok=True)
        n_new = 0
        for y in range(y0, end.year + 1):
            e = min(pd.Timestamp(y + 1, 1, 1), end)
            if e <= pd.Timestamp(y, 1, 1):
                break
            f = cache / f"{sid}_{y}.csv"
            final_after = pd.Timestamp(y + 1, 1, 1) + pd.Timedelta(days=FINAL_LAG_DAYS)
            if (f.exists() and e == pd.Timestamp(y + 1, 1, 1)
                    and pd.Timestamp(f.stat().st_mtime, unit="s") >= final_after):
                continue                                              # whole year cached after it ended
            url = (f"{IEM}/cgi-bin/request/asos.py?station={sid}&data=drct&data=sknt"
                   f"&year1={y}&month1=1&day1=1&year2={e.year}&month2={e.month}&day2={e.day}"
                   f"&tz=Etc/UTC&format=onlycomma&latlon=yes&elev=no&missing=empty&trace=empty"
                   f"&direct=no&report_type=3&report_type=4")
            tmp = f.with_suffix(".part")
            tmp.write_bytes(get(url))
            tmp.replace(f)
            n_new += 1
            time.sleep(args.pause)
        parts = [pd.read_csv(f) for f in sorted(cache.glob(f"{sid}_*.csv"))]
        parts = [p for p in parts if len(p)]
        df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
            columns=["station", "valid", "lon", "lat", "drct", "sknt"])
        df["wspd_ms"] = df["sknt"] * 0.514444
        df.to_csv(dest / f"asos_wind_{sid}.csv", index=False)
        first = df["valid"].iloc[0] if len(df) else None
        last = df["valid"].iloc[-1] if len(df) else None
        w = df.dropna(subset=["sknt"])
        hours = pd.to_datetime(w["valid"]).dt.floor("h").drop_duplicates().dt.year.value_counts()
        good = hours[hours >= 0.5 * 8760]                             # years with a wind report in >= 50 % of hours
        log.append(dict(station=sid, archive_begin=begin[sid], rows=len(df), rows_with_wind=len(w),
                        first=first, last=last, years_with_data=int(hours.size),
                        years_ge50pct_hours=int(good.size),
                        years_ge50pct_hours_2003_2024=int(good.index.isin(range(2003, 2025)).sum()),
                        calm_pct=100 * float((w["sknt"] == 0).mean()),
                        variable_dir_pct=100 * float((w["drct"].isna() & (w["sknt"] > 0)).mean()),
                        median_wspd_ms=float(w["wspd_ms"].median())))
        print(f"{sid}: {len(df)} reports ({first} → {last}), {n_new} yearly requests")
    pd.DataFrame(log).to_csv(dest / f"download_log_P{args.pct}.csv", index=False)

if __name__ == "__main__":
    main()
