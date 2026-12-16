| Scenario | Controller | Mean delay (s) | std | 95% CI | Mean p95 (s) | std p95 | Mean throughput | std throughput | Spread across |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- |
| grid_2x2-balanced | fixed_time | 19.672 | 0.321 | 19.273 to 20.071 | 37.614 | 0.188 | 2114.000 | 51.730 | 5 demand seeds |
| grid_2x2-balanced | fixed_tuned | 19.672 | 0.321 | 19.273 to 20.071 | 37.614 | 0.188 | 2114.000 | 51.730 | 5 demand seeds |
| grid_2x2-balanced | max_pressure | 14.661 | 0.230 | 14.375 to 14.946 | 31.182 | 0.550 | 2114.000 | 51.730 | 5 demand seeds |
| grid_2x2-balanced | random | 16.644 | 1.044 | 15.348 to 17.940 | 33.350 | 0.707 | 2114.000 | 51.730 | 5 demand seeds |
| grid_2x2-balanced | ppo_independent | 20.423 | 0.000 | 20.423 to 20.423 | 31.458 | 0.000 | 2114.000 | 0.000 | 5 training seeds |
| grid_2x2-balanced | ppo_shared | 20.423 | 0.000 | 20.423 to 20.423 | 31.458 | 0.000 | 2114.000 | 0.000 | 5 training seeds |
| grid_2x2-balanced | ppo_neighbors | 20.423 | 0.000 | 20.423 to 20.423 | 31.458 | 0.000 | 2114.000 | 0.000 | 5 training seeds |
| grid_2x2-rush_ew | fixed_time | 26.875 | 0.660 | 26.056 to 27.694 | 49.234 | 1.371 | 3170.200 | 53.378 | 5 demand seeds |
| grid_2x2-rush_ew | fixed_tuned | 12.631 | 0.173 | 12.416 to 12.846 | 34.322 | 1.132 | 3170.200 | 53.378 | 5 demand seeds |
| grid_2x2-rush_ew | max_pressure | 21.616 | 2.061 | 19.058 to 24.174 | 45.598 | 4.587 | 3170.200 | 53.378 | 5 demand seeds |
| grid_2x2-rush_ew | random | 35.282 | 8.587 | 24.621 to 45.943 | 77.446 | 19.011 | 3170.200 | 53.378 | 5 demand seeds |
| grid_2x2-rush_ew | ppo_independent | 13.025 | 0.371 | 12.565 to 13.486 | 29.328 | 0.668 | 3170.200 | 0.000 | 5 training seeds |
| grid_2x2-rush_ew | ppo_shared | 13.190 | 0.248 | 12.882 to 13.499 | 29.500 | 0.435 | 3170.200 | 0.000 | 5 training seeds |
| grid_2x2-rush_ew | ppo_neighbors | 13.531 | 0.290 | 13.172 to 13.890 | 30.096 | 0.290 | 3170.200 | 0.000 | 5 training seeds |

| Scenario | Controller | Training seed | Mean delay (s) | std | 95% CI | Mean p95 (s) | Mean throughput |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: |
| grid_2x2-balanced | ppo_independent | 0 | 20.423 | 0.174 | 20.207 to 20.638 | 31.458 | 2114.000 |
| grid_2x2-balanced | ppo_independent | 1 | 20.423 | 0.174 | 20.207 to 20.638 | 31.458 | 2114.000 |
| grid_2x2-balanced | ppo_independent | 2 | 20.423 | 0.174 | 20.207 to 20.638 | 31.458 | 2114.000 |
| grid_2x2-balanced | ppo_independent | 3 | 20.423 | 0.174 | 20.207 to 20.638 | 31.458 | 2114.000 |
| grid_2x2-balanced | ppo_independent | 4 | 20.423 | 0.174 | 20.207 to 20.638 | 31.458 | 2114.000 |
| grid_2x2-balanced | ppo_shared | 0 | 20.423 | 0.174 | 20.207 to 20.638 | 31.458 | 2114.000 |
| grid_2x2-balanced | ppo_shared | 1 | 20.423 | 0.174 | 20.207 to 20.638 | 31.458 | 2114.000 |
| grid_2x2-balanced | ppo_shared | 2 | 20.423 | 0.174 | 20.207 to 20.638 | 31.458 | 2114.000 |
| grid_2x2-balanced | ppo_shared | 3 | 20.423 | 0.174 | 20.207 to 20.638 | 31.458 | 2114.000 |
| grid_2x2-balanced | ppo_shared | 4 | 20.423 | 0.174 | 20.207 to 20.638 | 31.458 | 2114.000 |
| grid_2x2-balanced | ppo_neighbors | 0 | 20.423 | 0.174 | 20.207 to 20.638 | 31.458 | 2114.000 |
| grid_2x2-balanced | ppo_neighbors | 1 | 20.423 | 0.174 | 20.207 to 20.638 | 31.458 | 2114.000 |
| grid_2x2-balanced | ppo_neighbors | 2 | 20.423 | 0.174 | 20.207 to 20.638 | 31.458 | 2114.000 |
| grid_2x2-balanced | ppo_neighbors | 3 | 20.423 | 0.174 | 20.207 to 20.638 | 31.458 | 2114.000 |
| grid_2x2-balanced | ppo_neighbors | 4 | 20.423 | 0.174 | 20.207 to 20.638 | 31.458 | 2114.000 |
| grid_2x2-rush_ew | ppo_independent | 0 | 13.154 | 0.514 | 12.516 to 13.792 | 29.714 | 3170.200 |
| grid_2x2-rush_ew | ppo_independent | 1 | 13.137 | 0.347 | 12.707 to 13.567 | 29.538 | 3170.200 |
| grid_2x2-rush_ew | ppo_independent | 2 | 13.521 | 0.257 | 13.202 to 13.840 | 30.058 | 3170.200 |
| grid_2x2-rush_ew | ppo_independent | 3 | 12.608 | 0.458 | 12.040 to 13.176 | 28.366 | 3170.200 |
| grid_2x2-rush_ew | ppo_independent | 4 | 12.707 | 0.264 | 12.380 to 13.034 | 28.966 | 3170.200 |
| grid_2x2-rush_ew | ppo_shared | 0 | 13.139 | 0.545 | 12.463 to 13.816 | 29.030 | 3170.200 |
| grid_2x2-rush_ew | ppo_shared | 1 | 13.454 | 0.319 | 13.058 to 13.851 | 29.966 | 3170.200 |
| grid_2x2-rush_ew | ppo_shared | 2 | 13.279 | 0.388 | 12.797 to 13.760 | 29.866 | 3170.200 |
| grid_2x2-rush_ew | ppo_shared | 3 | 13.287 | 0.214 | 13.021 to 13.552 | 29.566 | 3170.200 |
| grid_2x2-rush_ew | ppo_shared | 4 | 12.793 | 0.048 | 12.733 to 12.853 | 29.074 | 3170.200 |
| grid_2x2-rush_ew | ppo_neighbors | 0 | 13.319 | 0.351 | 12.884 to 13.754 | 30.046 | 3170.200 |
| grid_2x2-rush_ew | ppo_neighbors | 1 | 13.795 | 0.475 | 13.205 to 14.384 | 29.766 | 3170.200 |
| grid_2x2-rush_ew | ppo_neighbors | 2 | 13.141 | 0.250 | 12.831 to 13.451 | 29.966 | 3170.200 |
| grid_2x2-rush_ew | ppo_neighbors | 3 | 13.776 | 0.277 | 13.432 to 14.119 | 30.550 | 3170.200 |
| grid_2x2-rush_ew | ppo_neighbors | 4 | 13.625 | 0.667 | 12.797 to 14.453 | 30.150 | 3170.200 |
wrote results/figures/learning-grid_2x2-balanced.png
wrote results/figures/learning-grid_2x2-rush_ew.png
