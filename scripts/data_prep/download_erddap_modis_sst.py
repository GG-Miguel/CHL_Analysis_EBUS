#!/usr/bin/env python3
"""
download_erddap_modis_sst.py

MODIS-Aqua 8-day 4 km daytime SST for the Canary box from the NOAA CoastWatch
ERDDAP (https://coastwatch.pfeg.noaa.gov/erddap), which needs no login. The
NASA OB.DAAC archive (download_modis_aqua_sst.sh, also night SST) needs an
Earthdata login; use it instead when one is available.

ERDDAP holds the 8-day MODIS-Aqua SST in three datasets with different NASA
processing versions, so the record has a version change between 2019 and 2020:
  erdMH1sstd8day                    2003-01 → 2019-10  older processing (deprecated on ERDDAP), sst
  erdMH1sstd8dayR20190              2019-01 → 2019-12  R2019.0 NRT, sstMasked (quality-masked)
  erdMH1sstd8day_R2022SQMasked      2020-01 → 2026-03  R2019.0 science quality, sstMask (quality-masked)
  erdMH1sstd8day_R2022SQNotMasked   2020-01 → present  R2019.0 science quality, sst + qual_sst
The first three are quality-masked SST (the old one is labelled "Masked
Daytime Sea Surface Temperature"), i.e. the same family; the unmasked one keeps
qual_sst for a quality choice of our own.
Requests are clipped to each dataset's time coverage (ERDDAP answers 404
outside it).
The 2019 overlap of the first two lets the version offset be measured before
the pieces are joined.

Box: lat 10–45 N, lon 25–5 W (the CaCLME Chl box). One file per dataset and
year, written to <dest>/<dataset>/<dataset>_<year>.nc; existing complete
years are skipped (the current year is always fetched again).

Usage
  python scripts/data_prep/download_erddap_modis_sst.py [--dest /data/mgg/Satelite/SST/MODIS_AQUA_ERDDAP]
"""
from __future__ import annotations

import argparse
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ERDDAP = "https://coastwatch.pfeg.noaa.gov/erddap/griddap"
UA = {"User-Agent": "chl-ebus-research-script/1.0 (python urllib)"}
BOX = dict(lat=(45, 10), lon=(-25, -5))            # latitude is stored north → south
DATASETS = {
    "erdMH1sstd8day": (["sst"], 2003, 2019),
    "erdMH1sstd8dayR20190": (["sstMasked"], 2019, 2019),
    "erdMH1sstd8day_R2022SQMasked": (["sstMask"], 2020, None),
    "erdMH1sstd8day_R2022SQNotMasked": (["sst", "qual_sst"], 2020, None),
}


def get(url: str, out: Path, tries: int = 4) -> int:
    for k in range(tries):
        try:
            tmp = out.with_suffix(".part")
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=900) as r, open(tmp, "wb") as f:
                while True:
                    b = r.read(1 << 20)
                    if not b:
                        break
                    f.write(b)
            tmp.replace(out)
            return out.stat().st_size
        except Exception as e:                                        # noqa: BLE001
            if k == tries - 1:
                raise
            print(f"  retry {k + 1} after {e}", flush=True)
            time.sleep(20 * (k + 1))


def coverage(ds: str) -> tuple[str, str]:
    with urllib.request.urlopen(urllib.request.Request(f"https://coastwatch.pfeg.noaa.gov/erddap/info/{ds}/index.csv",
                                                       headers=UA), timeout=120) as r:
        txt = r.read().decode()
    get_ = lambda key: next(l.split(",")[-1].strip('"') for l in txt.splitlines() if f"NC_GLOBAL,{key}," in l)  # noqa: E731
    return get_("time_coverage_start"), get_("time_coverage_end")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dest", default="/data/mgg/Satelite/SST/MODIS_AQUA_ERDDAP")
    ap.add_argument("--pause", type=float, default=2.0)
    args = ap.parse_args()
    now = datetime.now(timezone.utc)
    for ds, (vars_, y0, y1) in DATASETS.items():
        d = Path(args.dest) / ds
        d.mkdir(parents=True, exist_ok=True)
        cov0, cov1 = coverage(ds)
        print(f"{ds}: coverage {cov0} → {cov1}", flush=True)
        for y in range(y0, (y1 or now.year) + 1):
            out = d / f"{ds}_{y}.nc"
            if out.exists() and out.stat().st_size > 0 and y < int(cov1[:4]):
                continue
            t0, t1 = max(f"{y}-01-01T00:00:00Z", cov0), min(f"{y}-12-31T23:59:59Z", cov1)
            if t0 > t1:
                continue
            sel = f"[({t0}):1:({t1})][({BOX['lat'][0]}):1:({BOX['lat'][1]})][({BOX['lon'][0]}):1:({BOX['lon'][1]})]"
            q = ",".join(v + sel for v in vars_)
            url = f"{ERDDAP}/{ds}.nc?" + urllib.request.quote(q, safe="(),:-.T")
            t = time.time()
            try:
                n = get(url, out)
            except Exception as e:                                    # noqa: BLE001
                print(f"{ds} {y}: FAILED {e}", flush=True)
                continue
            print(f"{ds} {y}: {n / 1e6:.0f} MB in {time.time() - t:.0f}s", flush=True)
            time.sleep(args.pause)
    print("Done", flush=True)


if __name__ == "__main__":
    main()
