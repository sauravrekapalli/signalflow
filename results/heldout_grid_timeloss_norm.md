| Scenario | Controller | Mean delay (s) | std | 95% CI | Mean p95 (s) | std p95 | Mean throughput | std throughput | Spread across |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- |
| grid_2x2-balanced | fixed_time | 19.672 | 0.321 | 19.273 to 20.071 | 37.614 | 0.188 | 2114.000 | 51.730 | 5 demand seeds |
| grid_2x2-balanced | fixed_tuned | 19.672 | 0.321 | 19.273 to 20.071 | 37.614 | 0.188 | 2114.000 | 51.730 | 5 demand seeds |
| grid_2x2-balanced | max_pressure | 14.661 | 0.230 | 14.375 to 14.946 | 31.182 | 0.550 | 2114.000 | 51.730 | 5 demand seeds |
| grid_2x2-balanced | random | 16.644 | 1.044 | 15.348 to 17.940 | 33.350 | 0.707 | 2114.000 | 51.730 | 5 demand seeds |
| grid_2x2-balanced | ppo_independent | 8.724 | 0.170 | 8.513 to 8.936 | 19.008 | 0.360 | 2114.000 | 0.000 | 5 training seeds |
| grid_2x2-balanced | ppo_shared | 9.477 | 0.104 | 9.348 to 9.606 | 22.090 | 0.596 | 2114.000 | 0.000 | 5 training seeds |
| grid_2x2-balanced | ppo_neighbors | 8.762 | 0.140 | 8.587 to 8.936 | 19.181 | 0.277 | 2114.000 | 0.000 | 5 training seeds |
| grid_2x2-rush_ew | fixed_time | 26.875 | 0.660 | 26.056 to 27.694 | 49.234 | 1.371 | 3170.200 | 53.378 | 5 demand seeds |
| grid_2x2-rush_ew | fixed_tuned | 12.631 | 0.173 | 12.416 to 12.846 | 34.322 | 1.132 | 3170.200 | 53.378 | 5 demand seeds |
| grid_2x2-rush_ew | max_pressure | 21.616 | 2.061 | 19.058 to 24.174 | 45.598 | 4.587 | 3170.200 | 53.378 | 5 demand seeds |
| grid_2x2-rush_ew | random | 35.282 | 8.587 | 24.621 to 45.943 | 77.446 | 19.011 | 3170.200 | 53.378 | 5 demand seeds |
| grid_2x2-rush_ew | ppo_independent | 10.781 | 0.130 | 10.619 to 10.943 | 36.450 | 1.833 | 3170.200 | 0.000 | 5 training seeds |
| grid_2x2-rush_ew | ppo_shared | 10.704 | 0.089 | 10.593 to 10.814 | 36.813 | 2.588 | 3170.200 | 0.000 | 5 training seeds |
| grid_2x2-rush_ew | ppo_neighbors | 10.673 | 0.156 | 10.479 to 10.867 | 35.714 | 2.097 | 3170.200 | 0.000 | 5 training seeds |

| Scenario | Controller | Training seed | Mean delay (s) | std | 95% CI | Mean p95 (s) | Mean throughput |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: |
| grid_2x2-balanced | ppo_independent | 0 | 8.702 | 0.381 | 8.229 to 9.175 | 18.900 | 2114.000 |
| grid_2x2-balanced | ppo_independent | 1 | 8.997 | 0.658 | 8.179 to 9.814 | 19.626 | 2114.000 |
| grid_2x2-balanced | ppo_independent | 2 | 8.758 | 0.389 | 8.274 to 9.241 | 19.000 | 2114.000 |
| grid_2x2-balanced | ppo_independent | 3 | 8.580 | 0.243 | 8.278 to 8.882 | 18.750 | 2114.000 |
| grid_2x2-balanced | ppo_independent | 4 | 8.585 | 0.244 | 8.282 to 8.888 | 18.766 | 2114.000 |
| grid_2x2-balanced | ppo_shared | 0 | 9.462 | 0.149 | 9.277 to 9.647 | 22.434 | 2114.000 |
| grid_2x2-balanced | ppo_shared | 1 | 9.309 | 0.258 | 8.990 to 9.629 | 21.158 | 2114.000 |
| grid_2x2-balanced | ppo_shared | 2 | 9.491 | 0.259 | 9.169 to 9.812 | 22.738 | 2114.000 |
| grid_2x2-balanced | ppo_shared | 3 | 9.547 | 0.572 | 8.838 to 10.257 | 21.988 | 2114.000 |
| grid_2x2-balanced | ppo_shared | 4 | 9.576 | 0.082 | 9.474 to 9.677 | 22.132 | 2114.000 |
| grid_2x2-balanced | ppo_neighbors | 0 | 8.709 | 0.165 | 8.504 to 8.914 | 19.226 | 2114.000 |
| grid_2x2-balanced | ppo_neighbors | 1 | 8.925 | 0.391 | 8.440 to 9.411 | 19.498 | 2114.000 |
| grid_2x2-balanced | ppo_neighbors | 2 | 8.857 | 0.252 | 8.544 to 9.170 | 19.306 | 2114.000 |
| grid_2x2-balanced | ppo_neighbors | 3 | 8.561 | 0.108 | 8.426 to 8.695 | 18.750 | 2114.000 |
| grid_2x2-balanced | ppo_neighbors | 4 | 8.757 | 0.265 | 8.427 to 9.086 | 19.126 | 2114.000 |
| grid_2x2-rush_ew | ppo_independent | 0 | 10.877 | 0.313 | 10.488 to 11.265 | 37.350 | 3170.200 |
| grid_2x2-rush_ew | ppo_independent | 1 | 10.904 | 0.294 | 10.538 to 11.269 | 38.342 | 3170.200 |
| grid_2x2-rush_ew | ppo_independent | 2 | 10.584 | 0.389 | 10.101 to 11.068 | 33.662 | 3170.200 |
| grid_2x2-rush_ew | ppo_independent | 3 | 10.820 | 0.306 | 10.439 to 11.200 | 37.246 | 3170.200 |
| grid_2x2-rush_ew | ppo_independent | 4 | 10.722 | 0.187 | 10.490 to 10.954 | 35.650 | 3170.200 |
| grid_2x2-rush_ew | ppo_shared | 0 | 10.763 | 0.156 | 10.569 to 10.957 | 38.246 | 3170.200 |
| grid_2x2-rush_ew | ppo_shared | 1 | 10.554 | 0.172 | 10.340 to 10.768 | 34.046 | 3170.200 |
| grid_2x2-rush_ew | ppo_shared | 2 | 10.735 | 0.525 | 10.084 to 11.387 | 38.950 | 3170.200 |
| grid_2x2-rush_ew | ppo_shared | 3 | 10.694 | 0.239 | 10.397 to 10.991 | 33.942 | 3170.200 |
| grid_2x2-rush_ew | ppo_shared | 4 | 10.772 | 0.270 | 10.437 to 11.107 | 38.880 | 3170.200 |
| grid_2x2-rush_ew | ppo_neighbors | 0 | 10.698 | 0.278 | 10.353 to 11.043 | 37.450 | 3170.200 |
| grid_2x2-rush_ew | ppo_neighbors | 1 | 10.678 | 0.254 | 10.363 to 10.993 | 35.046 | 3170.200 |
| grid_2x2-rush_ew | ppo_neighbors | 2 | 10.837 | 0.260 | 10.514 to 11.160 | 37.490 | 3170.200 |
| grid_2x2-rush_ew | ppo_neighbors | 3 | 10.415 | 0.167 | 10.208 to 10.623 | 32.430 | 3170.200 |
| grid_2x2-rush_ew | ppo_neighbors | 4 | 10.736 | 0.274 | 10.395 to 11.076 | 36.154 | 3170.200 |
wrote results/figures/timeloss_norm/learning-grid_2x2-balanced.png
wrote results/figures/timeloss_norm/learning-grid_2x2-rush_ew.png
