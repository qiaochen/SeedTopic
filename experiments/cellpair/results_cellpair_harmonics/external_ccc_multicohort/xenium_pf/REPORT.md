# External CCC Baseline Benchmark on `xenium_pf` (26 Disease vs 9 Control)

## 1. Pathway & Sender -> Receiver Discovery Comparison

| method | pw_tests | pw_p005 | pw_bh | pw_lopo | pair_tests | pair_p005 | pair_bh | pair_lopo_total | pair_lopo_pos | pair_lopo_neg |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SeedTopic (mCLR) | 8 | 5 | 5 | 5 | 1720 | 794 | 623 | 600 | 279 | 321 |
| Raw LxR (model_free) | 8 | 6 | 6 | 6 | 1692 | 560 | 392 | 386 | 355 | 31 |
| liana_native | 8 | 4 | 4 | 4 | 3824 | 810 | 306 | 305 | 268 | 37 |
| liana_mclr | 8 | 3 | 3 | 3 | 5318 | 831 | 208 | 208 | 181 | 27 |
| cpdb_native | 8 | 6 | 6 | 6 | 5329 | 1412 | 812 | 802 | 662 | 140 |
| cpdb_mclr | 8 | 1 | 0 | 0 | 6936 | 1445 | 487 | 486 | 307 | 179 |
| cellchat_native | 8 | 6 | 6 | 5 | 3091 | 825 | 432 | 431 | 402 | 29 |
| cellchat_mclr | 8 | 2 | 2 | 2 | 3646 | 843 | 421 | 420 | 379 | 41 |
| commot_native | 8 | 1 | 0 | 0 | 6856 | 1353 | 483 | 480 | 117 | 363 |
| commot_mclr | 8 | 1 | 0 | 0 | 7326 | 1634 | 556 | 551 | 141 | 410 |

## 2. Label-Permutation Null Calibration

| method | observed_bh | observed_lopo | n_perms | null_bh_mean | null_bh_max | null_lopo_mean | null_lopo_max |
| --- | --- | --- | --- | --- | --- | --- | --- |
| liana_native | 306 | 305 | 100 | 0.180 | 6 | 0.180 | 6 |
| liana_mclr | 208 | 208 | 100 | 0.510 | 14 | 0.510 | 14 |
| cpdb_native | 812 | 802 | 100 | 0.340 | 14 | 0.340 | 14 |
| cpdb_mclr | 487 | 486 | 100 | 0.670 | 30 | 0.670 | 30 |
| cellchat_native | 432 | 431 | 100 | 1.100 | 52 | 1.100 | 52 |
| cellchat_mclr | 421 | 420 | 100 | 0.800 | 45 | 0.800 | 45 |
| commot_native | 483 | 480 | 100 | 0.340 | 11 | 0.340 | 11 |
| commot_mclr | 556 | 551 | 100 | 0.120 | 3 | 0.120 | 3 |
