| Scenario | Controller | Mean delay (s) | std | 95% CI | Mean p95 (s) | std p95 | Mean throughput | std throughput | Spread across |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- |
| grid_2x2-balanced | fixed_time | 19.672 | 0.321 | 19.273 to 20.071 | 37.614 | 0.188 | 2114.000 | 51.730 | 5 demand seeds |
| grid_2x2-balanced | fixed_tuned | 19.672 | 0.321 | 19.273 to 20.071 | 37.614 | 0.188 | 2114.000 | 51.730 | 5 demand seeds |
| grid_2x2-balanced | max_pressure | 14.661 | 0.230 | 14.375 to 14.946 | 31.182 | 0.550 | 2114.000 | 51.730 | 5 demand seeds |
| grid_2x2-balanced | random | 16.644 | 1.044 | 15.348 to 17.940 | 33.350 | 0.707 | 2114.000 | 51.730 | 5 demand seeds |
| grid_2x2-balanced | ppo_independent | 20.423 | 0.000 | 20.423 to 20.423 | 31.458 | 0.000 | 2114.000 | 0.000 | 3 training seeds |
| grid_2x2-balanced | ppo_shared | 20.423 | 0.000 | 20.423 to 20.423 | 31.458 | 0.000 | 2114.000 | 0.000 | 3 training seeds |
| grid_2x2-balanced | ppo_neighbors | 20.423 | 0.000 | 20.423 to 20.423 | 31.458 | 0.000 | 2114.000 | 0.000 | 3 training seeds |
| grid_2x2-rush_ew | fixed_time | 26.875 | 0.660 | 26.056 to 27.694 | 49.234 | 1.371 | 3170.200 | 53.378 | 5 demand seeds |
| grid_2x2-rush_ew | fixed_tuned | 12.631 | 0.173 | 12.416 to 12.846 | 34.322 | 1.132 | 3170.200 | 53.378 | 5 demand seeds |
| grid_2x2-rush_ew | max_pressure | 21.616 | 2.061 | 19.058 to 24.174 | 45.598 | 4.587 | 3170.200 | 53.378 | 5 demand seeds |
| grid_2x2-rush_ew | random | 35.282 | 8.587 | 24.621 to 45.943 | 77.446 | 19.011 | 3170.200 | 53.378 | 5 demand seeds |
| grid_2x2-rush_ew | ppo_independent | 16.023 | 1.317 | 12.751 to 19.295 | 40.451 | 3.801 | 3170.200 | 0.000 | 3 training seeds |
| grid_2x2-rush_ew | ppo_shared | 12.829 | 0.212 | 12.301 to 13.356 | 28.097 | 0.124 | 3170.200 | 0.000 | 3 training seeds |
| grid_2x2-rush_ew | ppo_neighbors | 13.332 | 0.609 | 11.818 to 14.845 | 28.778 | 0.746 | 3170.200 | 0.000 | 3 training seeds |

| Scenario | Controller | Training seed | Mean delay (s) | std | 95% CI | Mean p95 (s) | Mean throughput |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: |
| grid_2x2-balanced | ppo_independent | 0 | 20.423 | 0.174 | 20.207 to 20.638 | 31.458 | 2114.000 |
| grid_2x2-balanced | ppo_independent | 1 | 20.423 | 0.174 | 20.207 to 20.638 | 31.458 | 2114.000 |
| grid_2x2-balanced | ppo_independent | 2 | 20.423 | 0.174 | 20.207 to 20.638 | 31.458 | 2114.000 |
| grid_2x2-balanced | ppo_shared | 0 | 20.423 | 0.174 | 20.207 to 20.638 | 31.458 | 2114.000 |
| grid_2x2-balanced | ppo_shared | 1 | 20.423 | 0.174 | 20.207 to 20.638 | 31.458 | 2114.000 |
| grid_2x2-balanced | ppo_shared | 2 | 20.423 | 0.174 | 20.207 to 20.638 | 31.458 | 2114.000 |
| grid_2x2-balanced | ppo_neighbors | 0 | 20.423 | 0.174 | 20.207 to 20.638 | 31.458 | 2114.000 |
| grid_2x2-balanced | ppo_neighbors | 1 | 20.423 | 0.174 | 20.207 to 20.638 | 31.458 | 2114.000 |
| grid_2x2-balanced | ppo_neighbors | 2 | 20.423 | 0.174 | 20.207 to 20.638 | 31.458 | 2114.000 |
| grid_2x2-rush_ew | ppo_independent | 0 | 14.706 | 0.710 | 13.824 to 15.588 | 36.902 | 3170.200 |
| grid_2x2-rush_ew | ppo_independent | 1 | 16.023 | 0.213 | 15.759 to 16.288 | 44.462 | 3170.200 |
| grid_2x2-rush_ew | ppo_independent | 2 | 17.340 | 0.800 | 16.347 to 18.333 | 39.990 | 3170.200 |
| grid_2x2-rush_ew | ppo_shared | 0 | 13.071 | 0.411 | 12.561 to 13.581 | 27.954 | 3170.200 |
| grid_2x2-rush_ew | ppo_shared | 1 | 12.740 | 0.287 | 12.384 to 13.097 | 28.182 | 3170.200 |
| grid_2x2-rush_ew | ppo_shared | 2 | 12.675 | 0.631 | 11.892 to 13.458 | 28.154 | 3170.200 |
| grid_2x2-rush_ew | ppo_neighbors | 0 | 13.964 | 0.666 | 13.136 to 14.791 | 29.434 | 3170.200 |
| grid_2x2-rush_ew | ppo_neighbors | 1 | 13.283 | 0.303 | 12.907 to 13.660 | 28.934 | 3170.200 |
| grid_2x2-rush_ew | ppo_neighbors | 2 | 12.748 | 0.565 | 12.046 to 13.450 | 27.966 | 3170.200 |
wrote results/figures/learning-grid_2x2-balanced.png
wrote results/figures/learning-grid_2x2-rush_ew.png
