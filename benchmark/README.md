# Benchmark summary: Canary EBUS chlorophyll thresholds

This report summarises the benchmark analyses run in ``benchmark/``.

## 1. Benchmark of the 85 % threshold definitions

Inter-annual stability of the threshold value and the patch area:

| definition                | metric       | mean      | std      | cv    | min       | max       | range     | n  |
|---------------------------|--------------|-----------|----------|-------|-----------|-----------|-----------|----|
| B0_fixed_clim_threshold   | threshold_85 | 8.263     | 0.000    | 0.000 | 8.263     | 8.263     | 0.000     | 24 |
| B0_fixed_clim_area        | area_km2_85  | 30079.267 | 8134.035 | 0.270 | 19512.630 | 53772.387 | 34259.757 | 24 |
| A_relative_peak_threshold | threshold_85 | 22.369    | 3.682    | 0.165 | 16.185    | 29.188    | 13.003    | 24 |
| A_relative_peak_area      | area_km2_85  | 144.897   | 175.452  | 1.211 | 21.465    | 751.324   | 729.859   | 24 |
| B1_pooled_threshold       | threshold_85 | 9.150     | 0.811    | 0.089 | 8.032     | 11.039    | 3.006     | 24 |
| B1_pooled_area            | area_km2_85  | 21380.169 | 0.039    | 0.000 | 21380.101 | 21380.257 | 0.156     | 24 |
| B2_pixel_clim_threshold   | threshold_85 | 10.140    | 0.000    | 0.000 | 10.140    | 10.140    | 0.000     | 24 |
| B2_pixel_clim_area        | area_km2_85  | 4662.587  | 5046.789 | 1.082 | 622.510   | 21637.714 | 21015.204 | 24 |

* Lowest threshold CV: **B0_fixed_clim_threshold**
* Lowest area CV: **B1_pooled_area**

**Interpretation**: B1 (pooled percentile per year) selects ~15 % of the domain every year *by construction*, so its near-zero area CV is not evidence of robustness and its area trend is ~0 by design; it is only informative for shape metrics (n_patches, largest patch).  B0 (fixed P85 of the long-term mean) keeps one threshold for the whole record, so the area can expand or contract.  A (0.85×annual peak) is driven by a single pixel and yields a tiny area; B2 compares annual means with percentiles of individual 8-day values and gives a small, highly variable area.

### Trends of patch metrics per definition (P85 active-domain mask)

| definition      | metric                | n  | mean      | slope_per_decade | slope_pct_per_decade | mk_p  |
|-----------------|-----------------------|----|-----------|------------------|----------------------|-------|
| B0_fixed_clim   | threshold_85          | 24 | 8.263     | 0.000            | 0.000                | 1.000 |
| B0_fixed_clim   | area_km2_85           | 24 | 30079.267 | 2039.145         | 6.952                | 0.385 |
| B0_fixed_clim   | mean_chl_85           | 24 | 10.718    | -0.355           | -3.325               | 0.056 |
| B0_fixed_clim   | n_patches_85          | 24 | 109.375   | 4.306            | 3.932                | 0.471 |
| B0_fixed_clim   | largest_patch_area_85 | 24 | 10996.878 | -2457.881        | -23.463              | 0.070 |
| A_relative_peak | threshold_85          | 24 | 22.369    | 1.739            | 8.019                | 0.130 |
| A_relative_peak | area_km2_85           | 24 | 144.897   | -34.405          | -53.425              | 0.130 |
| A_relative_peak | mean_chl_85           | 24 | 25.078    | 2.544            | 10.119               | 0.078 |
| A_relative_peak | n_patches_85          | 24 | 4.208     | -0.909           | -30.303              | 0.156 |
| A_relative_peak | largest_patch_area_85 | 24 | 53.666    | -0.003           | -0.010               | 0.148 |
| B1_pooled       | threshold_85          | 24 | 9.150     | 0.091            | 1.016                | 0.710 |
| B1_pooled       | area_km2_85           | 24 | 21380.169 | 0.007            | 0.000                | 0.862 |
| B1_pooled       | mean_chl_85           | 24 | 11.519    | -0.234           | -2.040               | 0.637 |
| B1_pooled       | n_patches_85          | 24 | 99.750    | 6.235            | 6.598                | 0.372 |
| B1_pooled       | largest_patch_area_85 | 24 | 8071.244  | -2880.062        | -37.217              | 0.002 |
| B2_pixel_clim   | threshold_85          | 24 | 10.140    | 0.000            | 0.000                | 1.000 |
| B2_pixel_clim   | area_km2_85           | 24 | 4662.587  | 472.645          | 16.250               | 0.264 |
| B2_pixel_clim   | mean_chl_85           | 24 | 10.053    | 0.207            | 2.041                | 0.413 |

### Trends of patch metrics per definition (full valid field)

| definition      | metric                | n  | mean       | slope_per_decade | slope_pct_per_decade | mk_p  |
|-----------------|-----------------------|----|------------|------------------|----------------------|-------|
| B0_fixed_clim   | threshold_85          | 24 | 0.583      | 0.000            | 0.000                | 1.000 |
| B0_fixed_clim   | area_km2_85           | 24 | 664943.608 | -1287.805        | -0.196               | 0.941 |
| B0_fixed_clim   | mean_chl_85           | 24 | 2.737      | 0.014            | 0.506                | 0.710 |
| B0_fixed_clim   | n_patches_85          | 24 | 215.042    | 44.702           | 21.966               | 0.002 |
| B0_fixed_clim   | largest_patch_area_85 | 24 | 582964.209 | -10580.676       | -1.767               | 0.673 |
| A_relative_peak | threshold_85          | 24 | 22.369     | 1.739            | 8.019                | 0.130 |
| A_relative_peak | area_km2_85           | 24 | 144.897    | -34.405          | -53.425              | 0.130 |
| A_relative_peak | mean_chl_85           | 24 | 25.078     | 2.544            | 10.119               | 0.078 |
| A_relative_peak | n_patches_85          | 24 | 4.208      | -0.909           | -30.303              | 0.156 |
| A_relative_peak | largest_patch_area_85 | 24 | 53.666     | -0.003           | -0.010               | 0.148 |
| B1_pooled       | threshold_85          | 24 | 0.547      | -0.007           | -1.368               | 0.823 |
| B1_pooled       | area_km2_85           | 24 | 703333.809 | 0.062            | 0.000                | 0.224 |
| B1_pooled       | mean_chl_85           | 24 | 2.596      | 0.094            | 3.691                | 0.286 |
| B1_pooled       | n_patches_85          | 24 | 225.250    | 25.692           | 12.322               | 0.078 |
| B1_pooled       | largest_patch_area_85 | 24 | 621112.895 | -12458.758       | -2.005               | 0.018 |
| B2_pixel_clim   | threshold_85          | 24 | 0.289      | 0.000            | 0.000                | 1.000 |
| B2_pixel_clim   | area_km2_85           | 24 | 253350.600 | 13127.039        | 7.032                | 0.785 |
| B2_pixel_clim   | mean_chl_85           | 24 | 1.654      | 0.077            | 5.411                | 0.823 |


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

* **85 % threshold**: use the **fixed climatological threshold (B0)** on the full valid field as the primary definition (area, intensity and fragmentation can all change), and the **pooled percentile (B1)** only for shape metrics.  A is dominated by single-pixel annual maxima; B2 mixes annual means with 8-day percentiles.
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
