| Scenario | Controller | Mean delay (s) | std | 95% CI | Mean p95 (s) | std p95 | Mean throughput | std throughput | Spread across |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- |
| grid_3x3-balanced | fixed_time | 50.067 | 0.603 | 49.319 to 50.816 | 75.290 | 0.548 | 3186.800 | 73.411 | 5 demand seeds |
| grid_3x3-balanced | fixed_tuned | 50.067 | 0.603 | 49.319 to 50.816 | 75.290 | 0.548 | 3186.800 | 73.411 | 5 demand seeds |
| grid_3x3-balanced | max_pressure | 21.718 | 0.915 | 20.582 to 22.854 | 41.306 | 1.003 | 3186.800 | 73.411 | 5 demand seeds |
| grid_3x3-balanced | random | 24.082 | 1.409 | 22.332 to 25.831 | 43.674 | 1.898 | 3186.800 | 73.411 | 5 demand seeds |
| grid_3x3-balanced | ppo_independent | 10.965 | 0.576 | 9.534 to 12.396 | 24.439 | 1.770 | 3186.800 | 0.000 | 3 training seeds |
| grid_3x3-balanced | ppo_shared | 11.182 | 0.186 | 10.720 to 11.643 | 25.705 | 0.989 | 3186.800 | 0.000 | 3 training seeds |
| grid_3x3-balanced | ppo_neighbors | 10.767 | 0.400 | 9.772 to 11.761 | 24.383 | 1.369 | 3186.800 | 0.000 | 3 training seeds |
| grid_3x3-balanced | ppo_shared_zeroshot_grid_2x2 | 10.892 | 0.287 | 10.535 to 11.249 | 24.719 | 0.770 | 3186.800 | 0.000 | 5 training seeds |
| grid_3x3-balanced | ppo_neighbors_zeroshot_grid_2x2 | 10.299 | 0.309 | 9.915 to 10.684 | 22.471 | 1.101 | 3186.800 | 0.000 | 5 training seeds |
| grid_3x3-rush_ew | fixed_time | 54.295 | 0.476 | 53.704 to 54.887 | 76.414 | 0.481 | 4783.000 | 74.709 | 5 demand seeds |
| grid_3x3-rush_ew | fixed_tuned | 25.002 | 0.150 | 24.816 to 25.188 | 44.480 | 1.687 | 4783.000 | 74.709 | 5 demand seeds |
| grid_3x3-rush_ew | max_pressure | 36.673 | 2.653 | 33.380 to 39.967 | 71.906 | 9.239 | 4783.000 | 74.709 | 5 demand seeds |
| grid_3x3-rush_ew | random | 47.077 | 7.270 | 38.052 to 56.102 | 94.262 | 23.113 | 4783.000 | 74.709 | 5 demand seeds |
| grid_3x3-rush_ew | ppo_independent | 15.438 | 0.208 | 14.921 to 15.954 | 51.182 | 1.378 | 4783.000 | 0.000 | 3 training seeds |
| grid_3x3-rush_ew | ppo_shared | 15.203 | 0.217 | 14.663 to 15.742 | 49.707 | 1.245 | 4783.000 | 0.000 | 3 training seeds |
| grid_3x3-rush_ew | ppo_neighbors | 15.065 | 0.187 | 14.601 to 15.530 | 47.047 | 3.126 | 4783.000 | 0.000 | 3 training seeds |
| grid_3x3-rush_ew | ppo_shared_zeroshot_grid_2x2 | 15.162 | 0.045 | 15.106 to 15.217 | 48.527 | 3.809 | 4783.000 | 0.000 | 5 training seeds |
| grid_3x3-rush_ew | ppo_neighbors_zeroshot_grid_2x2 | 15.141 | 0.164 | 14.937 to 15.345 | 47.989 | 1.903 | 4783.000 | 0.000 | 5 training seeds |

| Scenario | Controller | Training seed | Mean delay (s) | std | 95% CI | Mean p95 (s) | Mean throughput |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: |
| grid_3x3-balanced | ppo_independent | 0 | 11.365 | 0.935 | 10.203 to 12.526 | 25.806 | 3186.800 |
| grid_3x3-balanced | ppo_independent | 1 | 11.226 | 1.777 | 9.020 to 13.433 | 25.070 | 3186.800 |
| grid_3x3-balanced | ppo_independent | 2 | 10.305 | 0.706 | 9.428 to 11.182 | 22.440 | 3186.800 |
| grid_3x3-balanced | ppo_shared | 0 | 11.030 | 0.448 | 10.473 to 11.586 | 24.846 | 3186.800 |
| grid_3x3-balanced | ppo_shared | 1 | 11.127 | 0.780 | 10.158 to 12.096 | 25.484 | 3186.800 |
| grid_3x3-balanced | ppo_shared | 2 | 11.389 | 0.391 | 10.904 to 11.874 | 26.786 | 3186.800 |
| grid_3x3-balanced | ppo_neighbors | 0 | 11.150 | 0.337 | 10.731 to 11.569 | 25.760 | 3186.800 |
| grid_3x3-balanced | ppo_neighbors | 1 | 10.799 | 0.218 | 10.528 to 11.069 | 24.366 | 3186.800 |
| grid_3x3-balanced | ppo_neighbors | 2 | 10.351 | 0.462 | 9.778 to 10.924 | 23.022 | 3186.800 |
| grid_3x3-balanced | ppo_shared_zeroshot_grid_2x2 | 0 | 11.084 | 0.852 | 10.027 to 12.142 | 25.342 | 3186.800 |
| grid_3x3-balanced | ppo_shared_zeroshot_grid_2x2 | 1 | 10.388 | 0.435 | 9.849 to 10.928 | 23.448 | 3186.800 |
| grid_3x3-balanced | ppo_shared_zeroshot_grid_2x2 | 2 | 10.958 | 0.517 | 10.316 to 11.600 | 25.194 | 3186.800 |
| grid_3x3-balanced | ppo_shared_zeroshot_grid_2x2 | 3 | 11.064 | 0.298 | 10.694 to 11.434 | 25.058 | 3186.800 |
| grid_3x3-balanced | ppo_shared_zeroshot_grid_2x2 | 4 | 10.967 | 0.431 | 10.433 to 11.501 | 24.552 | 3186.800 |
| grid_3x3-balanced | ppo_neighbors_zeroshot_grid_2x2 | 0 | 10.012 | 0.458 | 9.444 to 10.580 | 21.662 | 3186.800 |
| grid_3x3-balanced | ppo_neighbors_zeroshot_grid_2x2 | 1 | 10.404 | 0.834 | 9.368 to 11.440 | 22.930 | 3186.800 |
| grid_3x3-balanced | ppo_neighbors_zeroshot_grid_2x2 | 2 | 10.113 | 0.384 | 9.637 to 10.590 | 21.870 | 3186.800 |
| grid_3x3-balanced | ppo_neighbors_zeroshot_grid_2x2 | 3 | 10.179 | 0.443 | 9.628 to 10.729 | 21.686 | 3186.800 |
| grid_3x3-balanced | ppo_neighbors_zeroshot_grid_2x2 | 4 | 10.789 | 0.167 | 10.583 to 10.996 | 24.206 | 3186.800 |
| grid_3x3-rush_ew | ppo_independent | 0 | 15.199 | 0.457 | 14.632 to 15.767 | 49.690 | 4783.000 |
| grid_3x3-rush_ew | ppo_independent | 1 | 15.534 | 0.531 | 14.876 to 16.193 | 51.450 | 4783.000 |
| grid_3x3-rush_ew | ppo_independent | 2 | 15.579 | 0.401 | 15.081 to 16.077 | 52.406 | 4783.000 |
| grid_3x3-rush_ew | ppo_shared | 0 | 15.438 | 0.474 | 14.849 to 16.026 | 49.878 | 4783.000 |
| grid_3x3-rush_ew | ppo_shared | 1 | 15.009 | 0.212 | 14.746 to 15.272 | 50.858 | 4783.000 |
| grid_3x3-rush_ew | ppo_shared | 2 | 15.162 | 0.583 | 14.438 to 15.885 | 48.386 | 4783.000 |
| grid_3x3-rush_ew | ppo_neighbors | 0 | 15.020 | 0.713 | 14.135 to 15.906 | 46.502 | 4783.000 |
| grid_3x3-rush_ew | ppo_neighbors | 1 | 15.270 | 0.461 | 14.698 to 15.843 | 50.410 | 4783.000 |
| grid_3x3-rush_ew | ppo_neighbors | 2 | 14.905 | 0.413 | 14.392 to 15.417 | 44.230 | 4783.000 |
| grid_3x3-rush_ew | ppo_shared_zeroshot_grid_2x2 | 0 | 15.130 | 0.384 | 14.654 to 15.607 | 50.570 | 4783.000 |
| grid_3x3-rush_ew | ppo_shared_zeroshot_grid_2x2 | 1 | 15.116 | 0.390 | 14.632 to 15.599 | 44.166 | 4783.000 |
| grid_3x3-rush_ew | ppo_shared_zeroshot_grid_2x2 | 2 | 15.220 | 0.114 | 15.078 to 15.362 | 51.188 | 4783.000 |
| grid_3x3-rush_ew | ppo_shared_zeroshot_grid_2x2 | 3 | 15.197 | 0.405 | 14.694 to 15.700 | 44.634 | 4783.000 |
| grid_3x3-rush_ew | ppo_shared_zeroshot_grid_2x2 | 4 | 15.146 | 0.428 | 14.615 to 15.676 | 52.078 | 4783.000 |
| grid_3x3-rush_ew | ppo_neighbors_zeroshot_grid_2x2 | 0 | 15.281 | 0.340 | 14.859 to 15.702 | 48.890 | 4783.000 |
| grid_3x3-rush_ew | ppo_neighbors_zeroshot_grid_2x2 | 1 | 14.967 | 0.563 | 14.269 to 15.666 | 46.058 | 4783.000 |
| grid_3x3-rush_ew | ppo_neighbors_zeroshot_grid_2x2 | 2 | 15.132 | 0.359 | 14.686 to 15.577 | 48.138 | 4783.000 |
| grid_3x3-rush_ew | ppo_neighbors_zeroshot_grid_2x2 | 3 | 14.994 | 0.408 | 14.487 to 15.500 | 46.246 | 4783.000 |
| grid_3x3-rush_ew | ppo_neighbors_zeroshot_grid_2x2 | 4 | 15.331 | 0.326 | 14.927 to 15.736 | 50.614 | 4783.000 |
wrote results/figures/m7_3x3/learning-grid_2x2-balanced.png
wrote results/figures/m7_3x3/learning-grid_2x2-rush_ew.png
wrote results/figures/m7_3x3/learning-grid_3x3-balanced.png
wrote results/figures/m7_3x3/learning-grid_3x3-rush_ew.png
