# Benchmark summary: Canary EBUS chlorophyll thresholds

This report summarises the benchmark analyses run in ``benchmark/``.

## 1. Benchmark of the 85 % threshold definitions

Inter-annual stability of the threshold value and the patch area:

| definition                | metric       | mean       | std       | cv    | min        | max        | range      | n  |
|---------------------------|--------------|------------|-----------|-------|------------|------------|------------|----|
| A_relative_peak_threshold | threshold_85 | 47.582     | 10.304    | 0.217 | 25.468     | 65.899     | 40.431     | 24 |
| A_relative_peak_area      | area_km2_85  | 33.836     | 16.792    | 0.496 | 15.790     | 82.471     | 66.680     | 24 |
| B1_pooled_threshold       | threshold_85 | 4.448      | 0.469     | 0.105 | 3.629      | 5.999      | 2.369      | 24 |
| B1_pooled_area            | area_km2_85  | 127031.506 | 695.018   | 0.005 | 125219.844 | 128114.578 | 2894.734   | 24 |
| B2_pixel_clim_threshold   | threshold_85 | 1.596      | 0.000     | 0.000 | 1.596      | 1.596      | 0.000      | 24 |
| B2_pixel_clim_area        | area_km2_85  | 107218.010 | 62854.711 | 0.586 | 22073.834  | 293092.969 | 271019.135 | 24 |

* Lowest threshold CV: **B2_pixel_clim_threshold**
* Lowest area CV: **B1_pooled_area**

**Interpretation**: definition A (0.85×annual peak) produces very high, variable thresholds and a tiny patch area; definition B2 (per-pixel climatology) has a stable *summary* threshold but the derived area is highly variable.  Definition **B1 (pooled percentile)** gives both a stable threshold and a stable area, so it is the most reproducible choice for the manuscript.

## 2. MODIS-Aqua: 8-day vs monthly aggregation

### 8-day trends (per decade)

| metric                | slope     | slope_lo   | slope_hi  | mk_p  | stars |
|-----------------------|-----------|------------|-----------|-------|-------|
| area_km2_85           | -38.978   | -504.081   | 432.695   | 0.941 | n.s.  |
| area_km2_90           | 11.676    | -421.025   | 287.891   | 0.980 | n.s.  |
| area_km2_95           | -34.102   | -277.474   | 187.625   | 0.747 | n.s.  |
| area_km2_99           | 4.036     | -73.895    | 38.508    | 0.785 | n.s.  |
| n_patches_85          | -3.038    | -31.667    | 26.471    | 0.747 | n.s.  |
| n_patches_90          | 4.472     | -15.000    | 26.667    | 0.655 | n.s.  |
| n_patches_95          | 14.365    | -3.333     | 33.333    | 0.130 | n.s.  |
| n_patches_99          | 17.184    | 5.385      | 30.000    | 0.005 | **    |
| largest_patch_area_85 | 1125.826  | -9957.847  | 11961.674 | 0.862 | n.s.  |
| largest_patch_area_90 | -6081.180 | -14558.555 | 2305.130  | 0.189 | n.s.  |
| largest_patch_area_95 | -3191.352 | -5620.211  | -1366.268 | 0.006 | **    |
| largest_patch_area_99 | -903.492  | -1906.720  | -348.671  | 0.008 | **    |
| mean_chl_85           | 0.138     | -0.249     | 0.443     | 0.710 | n.s.  |
| mean_chl_90           | 0.071     | -0.332     | 0.468     | 0.862 | n.s.  |
| mean_chl_95           | -0.032    | -0.610     | 0.448     | 0.941 | n.s.  |
| mean_chl_99           | -0.793    | -1.537     | -0.052    | 0.045 | *     |

### monthly trends (per decade)

| metric                | slope     | slope_lo   | slope_hi | mk_p  | stars |
|-----------------------|-----------|------------|----------|-------|-------|
| area_km2_85           | -29.212   | -467.706   | 491.367  | 0.823 | n.s.  |
| area_km2_90           | -24.060   | -386.592   | 348.117  | 0.901 | n.s.  |
| area_km2_95           | 13.100    | -229.102   | 170.067  | 0.901 | n.s.  |
| area_km2_99           | 1.644     | -61.610    | 38.995   | 0.901 | n.s.  |
| n_patches_85          | 6.182     | -25.333    | 38.947   | 0.637 | n.s.  |
| n_patches_90          | 15.584    | -13.000    | 39.286   | 0.206 | n.s.  |
| n_patches_95          | 20.644    | 0.000      | 44.000   | 0.053 | n.s.  |
| n_patches_99          | 15.000    | 4.118      | 24.000   | 0.006 | **    |
| largest_patch_area_85 | -5430.292 | -17977.441 | 7144.255 | 0.333 | n.s.  |
| largest_patch_area_90 | -5646.014 | -13665.638 | 2318.709 | 0.172 | n.s.  |
| largest_patch_area_95 | -1829.046 | -4945.913  | 363.525  | 0.097 | n.s.  |
| largest_patch_area_99 | -787.164  | -1304.011  | -166.143 | 0.009 | **    |
| mean_chl_85           | 0.109     | -0.235     | 0.416    | 0.442 | n.s.  |
| mean_chl_90           | 0.058     | -0.328     | 0.431    | 0.747 | n.s.  |
| mean_chl_95           | -0.082    | -0.459     | 0.441    | 0.747 | n.s.  |
| mean_chl_99           | -0.539    | -1.184     | 0.274    | 0.130 | n.s.  |

## 3. MODIS-Aqua vs ESA-CCI v6.0 (monthly)

Correlation, bias and trends for the common period:

| name                  | n  | r_pearson | r_spearman | bias_y_minus_x | rmse      | theilsen_x_per_decade | theilsen_y_per_decade | mk_x_p | mk_y_p |
|-----------------------|----|-----------|------------|----------------|-----------|-----------------------|-----------------------|--------|--------|
| area_km2_85           | 24 | 0.080     | 0.310      | 10086.751      | 10255.485 | -29.212               | -2108.981             | 0.823  | 0.000  |
| area_km2_90           | 24 | 0.087     | 0.230      | 7442.885       | 7529.911  | -24.060               | -1135.547             | 0.901  | 0.003  |
| area_km2_95           | 24 | 0.198     | 0.303      | 3846.514       | 3877.292  | 13.100                | -454.260              | 0.901  | 0.004  |
| area_km2_99           | 24 | 0.392     | 0.235      | 761.842        | 766.373   | 1.644                 | -56.125               | 0.901  | 0.016  |
| n_patches_85          | 24 | 0.442     | 0.383      | -156.750       | 162.340   | 6.182                 | 8.947                 | 0.637  | 0.091  |
| n_patches_90          | 24 | -0.214    | -0.254     | -136.292       | 143.117   | 15.584                | -10.000               | 0.206  | 0.024  |
| n_patches_95          | 24 | -0.354    | -0.412     | -85.708        | 96.391    | 20.644                | -24.226               | 0.053  | 0.000  |
| n_patches_99          | 24 | -0.360    | -0.427     | -23.875        | 34.174    | 15.000                | -10.955               | 0.006  | 0.001  |
| largest_patch_area_85 | 24 | -0.037    | 0.188      | 8046.451       | 29269.002 | -5430.292             | -658.467              | 0.333  | 0.747  |
| largest_patch_area_90 | 24 | 0.303     | 0.316      | 5948.049       | 12763.800 | -5646.014             | -456.315              | 0.172  | 0.472  |
| largest_patch_area_95 | 24 | 0.352     | 0.479      | 2822.764       | 5164.032  | -1829.046             | -1401.161             | 0.097  | 0.189  |
| largest_patch_area_99 | 24 | -0.204    | -0.201     | -66.173        | 1349.806  | -787.164              | 291.177               | 0.009  | 0.286  |
| mean_chl_85           | 24 | 0.019     | 0.062      | -3.718         | 3.811     | 0.109                 | -0.604                | 0.442  | 0.000  |
| mean_chl_90           | 24 | 0.076     | 0.168      | -4.142         | 4.257     | 0.058                 | -0.759                | 0.747  | 0.000  |
| mean_chl_95           | 24 | 0.150     | 0.222      | -4.899         | 5.062     | -0.082                | -1.004                | 0.747  | 0.002  |
| mean_chl_99           | 24 | 0.317     | 0.281      | -6.381         | 6.731     | -0.539                | -2.215                | 0.130  | 0.005  |
| chl_peak              | 24 | 0.277     | 0.140      | -22.205        | 23.748    | -0.983                | -1.991                | 0.413  | 0.001  |

* **Peak intensity**: r=0.28, bias(ESA−MODIS)=-22.205 mg m⁻³, RMSE=23.748.


## 4. Recommendation for the manuscript

* **85 % threshold**: use the **pooled percentile** definition (B1).  It yields a stable climatological reference, a stable patch-area time series, and is reproducible across products.  The peak-relative definition (A) is dominated by single-pixel annual maxima and gives very high, variable thresholds; the per-pixel climatology (B2) gives a stable *summary* threshold but a highly variable area.
* **Temporal resolution**: keep the primary analysis at **native 8-day resolution**.  Monthly aggregation dampens short-lived blooms, but the headline P99 fragmentation/contraction signal remains qualitatively similar.
* **Product inter-comparison**: ESA-CCI v6.0 and MODIS-Aqua show low-to-moderate Pearson correlations for most area metrics, with ESA-CCI systematically reporting larger high-Chl areas and stronger negative area trends.  Peak intensity is only moderately correlated (r≈0.28).  Report both products and highlight where trends diverge.

## 5. Generated files

### Scripts
* `benchmark/01_build_esa_canary.py`
* `benchmark/02_define_spatial_domain.py`
* `benchmark/03_benchmark_threshold_definitions.py`
* `benchmark/04_run_8day_monthly.py`
* `benchmark/05_compare_modis_esa.py`
* `benchmark/06_summarize_results.py`
* `benchmark/benchmark_utils.py`

### Key outputs
* `benchmark/results` — CSV tables and masks
* `benchmark/figures` — PNG figures
