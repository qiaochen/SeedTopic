# External CCC Baseline Benchmark on Paired CRC (`crc_wtx`, 6 paired patients, CRC vs REF)

All methods receive identical cells, raw counts, spatial coordinates, and 20 CellChatDB pathways,
and are evaluated with the exact same paired patient-level EB moderated t-test (BH q < 0.05 & LOPO).

## 1. Pathway & Sender -> Receiver Discovery Comparison

| method | pw_tests | pw_bh | pw_lopo | pair_tests | pair_bh | pair_lopo_total | pair_lopo_pos | pair_lopo_neg |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SeedTopic (mCLR, matched 306k) | 20 | 12 | 10 | 860 | 101 | 101 | 62 | 39 |
| Raw LxR (native, matched 306k) | 20 | 10 | 7 | 860 | 1 | 1 | 1 | 0 |
| Raw LxR (mCLR, matched 306k) | 20 | 12 | 6 | 860 | 0 | 0 | 0 | 0 |
| SeedTopic (mCLR, full 19-sample) | 20 | 9 | 8 | 920 | 53 | 53 | 34 | 19 |
| Raw LxR (full 19-sample) | 20 | 10 | 7 | 920 | 1 | 1 | 1 | 0 |
| commot_native | 20 | 0 | 0 | 7744 | 0 | 0 | 0 | 0 |
| commot_mclr | 20 | 1 | 1 | 7885 | 0 | 0 | 0 | 0 |
| cellchat_native | 19 | 6 | 6 | 1466 | 0 | 0 | 0 | 0 |
| cellchat_mclr | 20 | 6 | 4 | 1557 | 0 | 0 | 0 | 0 |
| liana_native | 19 | 9 | 8 | 2260 | 89 | 87 | 87 | 0 |
| liana_mclr | 20 | 15 | 11 | 2389 | 49 | 47 | 47 | 0 |
| cpdb_native | 20 | 9 | 6 | 7034 | 0 | 0 | 0 | 0 |
| cpdb_mclr | 20 | 3 | 2 | 7916 | 22 | 22 | 6 | 16 |

## 2. Exact Sign-Flip Null-Permutation Calibration (31 non-trivial flips, U = 6 patients)

| method | observed_bh | observed_lopo | n_flips | null_bh_mean | null_bh_median | null_bh_max | null_lopo_mean | null_lopo_median | null_lopo_max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SeedTopic (mCLR, matched 306k) | 101 | 101 | 31 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0 |
| Raw LxR (native, matched 306k) | 1 | 1 | 31 | 0.065 | 0.000 | 2 | 0.065 | 0.000 | 2 |
| Raw LxR (mCLR, matched 306k) | 0 | 0 | 31 | 0.065 | 0.000 | 2 | 0.065 | 0.000 | 2 |
| SeedTopic (mCLR) [cell-profile] | 208 | 147 | 31 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0 |
| Raw LxR (model_free) [cell-profile] | 68 | 58 | 31 | 0.129 | 0.000 | 4 | 0.129 | 0.000 | 4 |
| commot_native | 0 | 0 | 31 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0 |
| commot_mclr | 0 | 0 | 31 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0 |
| cellchat_native | 0 | 0 | 31 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0 |
| cellchat_mclr | 0 | 0 | 31 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0 |
| liana_native | 89 | 87 | 31 | 0.226 | 0.000 | 7 | 0.226 | 0.000 | 7 |
| liana_mclr | 49 | 47 | 31 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0 |
| cpdb_native | 0 | 0 | 31 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0 |
| cpdb_mclr | 22 | 22 | 31 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0 |
