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
| grid_2x2-rush_ew | ppo_independent | 20.852 | 0.000 | 20.852 to 20.852 | 110.706 | 0.000 | 3170.200 | 0.000 | 5 training seeds |
| grid_2x2-rush_ew | ppo_shared | 13.787 | 0.446 | 13.233 to 14.341 | 66.142 | 3.730 | 3170.200 | 0.000 | 5 training seeds |
| grid_2x2-rush_ew | ppo_neighbors | 15.010 | 1.337 | 13.350 to 16.670 | 76.155 | 9.421 | 3170.200 | 0.000 | 5 training seeds |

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
| grid_2x2-rush_ew | ppo_independent | 0 | 20.852 | 0.990 | 19.623 to 22.081 | 110.706 | 3170.200 |
| grid_2x2-rush_ew | ppo_independent | 1 | 20.852 | 0.990 | 19.623 to 22.081 | 110.706 | 3170.200 |
| grid_2x2-rush_ew | ppo_independent | 2 | 20.852 | 0.990 | 19.623 to 22.081 | 110.706 | 3170.200 |
| grid_2x2-rush_ew | ppo_independent | 3 | 20.852 | 0.990 | 19.623 to 22.081 | 110.706 | 3170.200 |
| grid_2x2-rush_ew | ppo_independent | 4 | 20.852 | 0.990 | 19.623 to 22.081 | 110.706 | 3170.200 |
| grid_2x2-rush_ew | ppo_shared | 0 | 14.033 | 0.759 | 13.092 to 14.975 | 67.982 | 3170.200 |
| grid_2x2-rush_ew | ppo_shared | 1 | 13.504 | 0.241 | 13.205 to 13.804 | 63.566 | 3170.200 |
| grid_2x2-rush_ew | ppo_shared | 2 | 14.317 | 1.364 | 12.624 to 16.011 | 69.922 | 3170.200 |
| grid_2x2-rush_ew | ppo_shared | 3 | 13.896 | 0.556 | 13.205 to 14.586 | 68.274 | 3170.200 |
| grid_2x2-rush_ew | ppo_shared | 4 | 13.184 | 0.507 | 12.555 to 13.814 | 60.966 | 3170.200 |
| grid_2x2-rush_ew | ppo_neighbors | 0 | 14.856 | 0.971 | 13.651 to 16.061 | 74.782 | 3170.200 |
| grid_2x2-rush_ew | ppo_neighbors | 1 | 13.500 | 0.444 | 12.950 to 14.051 | 64.830 | 3170.200 |
| grid_2x2-rush_ew | ppo_neighbors | 2 | 16.786 | 1.310 | 15.160 to 18.412 | 87.998 | 3170.200 |
| grid_2x2-rush_ew | ppo_neighbors | 3 | 14.035 | 0.952 | 12.853 to 15.217 | 70.090 | 3170.200 |
| grid_2x2-rush_ew | ppo_neighbors | 4 | 15.873 | 0.750 | 14.942 to 16.805 | 83.074 | 3170.200 |
wrote results/figures/timeloss/learning-grid_2x2-balanced.png
wrote results/figures/timeloss/learning-grid_2x2-rush_ew.png
