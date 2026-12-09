# External CCC Baseline Benchmark on `hcc_pd1` (4 R vs 3 NR)

## 1. Pathway & Sender -> Receiver Discovery Comparison

| method | pw_tests | pw_p005 | pw_bh | pw_lopo | pair_tests | pair_p005 | pair_bh | pair_lopo_total | pair_lopo_pos | pair_lopo_neg |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SeedTopic (mCLR) | 20 | 3 | 0 | 0 | 980 | 125 | 0 | 0 | 0 | 0 |
| Raw LxR (model_free) | 20 | 11 | 5 | 3 | 980 | 371 | 118 | 77 | 77 | 0 |
| liana_native | 18 | 2 | 0 | 0 | 861 | 72 | 0 | 0 | 0 | 0 |
| liana_mclr | 20 | 3 | 0 | 0 | 980 | 94 | 0 | 0 | 0 | 0 |
| cpdb_native | 20 | 6 | 2 | 2 | 761 | 90 | 7 | 7 | 7 | 0 |
| cpdb_mclr | 20 | 5 | 2 | 2 | 921 | 87 | 9 | 9 | 9 | 0 |
| cellchat_native | 18 | 1 | 0 | 0 | 701 | 23 | 0 | 0 | 0 | 0 |
| cellchat_mclr | 20 | 2 | 1 | 0 | 845 | 28 | 0 | 0 | 0 | 0 |
| commot_native | 20 | 7 | 0 | 0 | 980 | 171 | 0 | 0 | 0 | 0 |
| commot_mclr | 20 | 3 | 1 | 0 | 980 | 57 | 0 | 0 | 0 | 0 |

## 2. Label-Permutation Null Calibration

| method | observed_bh | observed_lopo | n_perms | null_bh_mean | null_bh_max | null_lopo_mean | null_lopo_max |
| --- | --- | --- | --- | --- | --- | --- | --- |
| liana_native | 0 | 0 | 34 | 1.147 | 28 | 1.147 | 28 |
| liana_mclr | 0 | 0 | 34 | 0.000 | 0 | 0.000 | 0 |
| cpdb_native | 7 | 7 | 34 | 2.853 | 44 | 2.853 | 44 |
| cpdb_mclr | 9 | 9 | 34 | 2.294 | 32 | 2.294 | 32 |
| cellchat_native | 0 | 0 | 34 | 1.588 | 13 | 1.588 | 13 |
| cellchat_mclr | 0 | 0 | 34 | 1.412 | 12 | 1.412 | 12 |
| commot_native | 0 | 0 | 34 | 0.029 | 1 | 0.029 | 1 |
| commot_mclr | 0 | 0 | 34 | 0.147 | 4 | 0.147 | 4 |
