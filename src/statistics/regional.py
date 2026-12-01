"""Regional mean series -> annual baseline metrics -> Theil–Sen / Mann–Kendall trends.

Shared by notebooks 13 (core trends) and 15 (comparison between clustering
methods), so every region is treated identically.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.statistics.background import annual_baseline_metrics
from src.statistics.significance import theil_sen_with_ci, mann_kendall, fdr_bh, p_value_to_stars

METRICS = ["background_mean", "peak_mean", "seasonal_amplitude", "annual_mean"]
FAMILY_METRICS = ["background_mean", "peak_mean", "seasonal_amplitude"]


def regional_monthly(values: np.ndarray, times, flat_idx: np.ndarray) -> pd.Series:
    """Monthly mean of the regional mean series.

    values: (time, n_cells) array of the flattened field; flat_idx: columns of
    the region. The regional mean at each time step is the mean of its valid
    pixels; months are the mean of the time steps inside them.
    """
    ts = pd.Series(np.nanmean(values[:, flat_idx], axis=1), index=pd.DatetimeIndex(times))
    return ts.resample("MS").mean()


def regional_metrics(values, times, regions: dict, years: tuple[int, int], label_cols: dict) -> pd.DataFrame:
    """Annual baseline metrics (complete years only) for each region.

    regions: {key: flat_idx}; key is a tuple matching ``label_cols`` names
    (e.g. ("C0 south spring", "core") with label_cols {"region": 0, "set": 1}).
    """
    rows = []
    for key, idx in regions.items():
        if len(idx) == 0:
            continue
        monthly = regional_monthly(values, times, idx)
        monthly = monthly[(monthly.index.year >= years[0]) & (monthly.index.year <= years[1])]
        ann = annual_baseline_metrics(monthly, n_low=3, min_months=12)
        for col, pos in reversed(list(label_cols.items())):
            ann.insert(0, col, key[pos])
        ann["n_pixels"] = len(idx)
        rows.append(ann)
    return pd.concat(rows, ignore_index=True)


def trend_table(metrics: pd.DataFrame, group_cols: list[str], family_cols: list[str],
                family_filter=None) -> pd.DataFrame:
    """Theil–Sen + MK per group and metric; BH-FDR within each family.

    family_cols: columns that define an FDR family (e.g. ["product"] or
    ["method"]); only FAMILY_METRICS (and rows where ``family_filter(row)`` is
    True, if given) enter the family.
    """
    rows = []
    for key, g in metrics.groupby(group_cols, sort=False):
        key = key if isinstance(key, tuple) else (key,)
        g = g.sort_values("year")
        x = g["year"].astype(float).values
        for m in METRICS:
            y = g[m].values
            ts = theil_sen_with_ci(pd.Series(y), x=x)
            mk = mann_kendall(pd.Series(y), x=x)
            rows.append(dict(zip(group_cols, key), metric=m, n_years=len(y),
                             years=f"{int(x.min())}-{int(x.max())}", mean=float(np.mean(y)),
                             slope_per_decade=ts["slope_per_decade"],
                             ci_lo=ts["slope_lo_per_decade"], ci_hi=ts["slope_hi_per_decade"],
                             slope_pct_per_decade=ts["slope_pct_per_decade"],
                             intercept=ts["intercept"], mk_p=mk["p_value"]))
    df = pd.DataFrame(rows)
    df["mk_q"] = np.nan
    df["in_family"] = False
    for _, fam_df in df.groupby(family_cols, sort=False):
        fam = fam_df.index[fam_df["metric"].isin(FAMILY_METRICS)]
        if family_filter is not None:
            fam = [i for i in fam if family_filter(df.loc[i])]
        if len(fam):
            df.loc[fam, "mk_q"] = fdr_bh(df.loc[fam, "mk_p"].values)
            df.loc[fam, "in_family"] = True
    df["stars"] = [p_value_to_stars(p) for p in df["mk_p"]]
    df["fdr_stars"] = [p_value_to_stars(q) if np.isfinite(q) else "" for q in df["mk_q"]]
    return df
