# External CCC Baseline Benchmark on FineST Visium HD (`P2CRC`, 13 shared pathways)

Sender -> Receiver x Pathway matrix recovery (Pearson & Spearman vs measured 8 um Ground Truth).

| method | n_entries_16um | pearson_16um_vs_8umGT | spearman_16um_vs_8umGT | n_entries_finest | pearson_finest_vs_8umGT | spearman_finest_vs_8umGT | delta_pearson |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SeedTopic (theta) | 1898 | 0.687 | 0.491 | 1898 | 0.919 | 0.763 | 0.232 |
| SeedTopic (rate) | 1898 | 0.753 | 0.483 | 1898 | 0.845 | 0.631 | 0.092 |
| Raw LxR (model_free) | 1898 | 0.827 | 0.820 | 1898 | 0.769 | 0.744 | -0.058 |
| liana_native | 5200 | 0.405 | 0.289 | 5200 | 0.474 | 0.359 | 0.070 |
| liana_mclr | 5200 | 0.330 | 0.244 | 5200 | 0.474 | 0.359 | 0.144 |
| cpdb_native | 5200 | 0.788 | 0.700 | 5200 | 0.682 | 0.580 | -0.106 |
| cpdb_mclr | 5200 | 0.734 | 0.652 | 5200 | 0.644 | 0.549 | -0.090 |
| cellchat_native | 5200 | 0.392 | 0.237 | 5200 | 0.735 | 0.457 | 0.343 |
| cellchat_mclr | 5200 | 0.358 | 0.224 | 5200 | 0.735 | 0.457 | 0.376 |
| commot_native | 5200 | 0.690 | 0.626 | 5200 | 0.783 | 0.631 | 0.093 |
| commot_mclr | 5200 | 0.510 | 0.552 | 5200 | 0.634 | 0.521 | 0.124 |
