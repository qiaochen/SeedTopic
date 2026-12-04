# Communication-niche study, stage 1: validation on simulation

## seedtopic

- V1 null: seeds with any call 0 of 5 (allowed <= 1) -> PASS
- V1 expr: seeds with any call 0 of 5 (allowed <= 1) -> PASS
- V1 comp: seeds with any call 0 of 5 (allowed <= 1) -> PASS
- V1 depth: seeds with any call 0 of 5 (allowed <= 1) -> PASS
- V1 contact_4: mean family FDP 0.000 over 3 seeds (<= 0.1) -> FAIL
- V1 contact_16: mean family FDP 0.000 over 3 seeds (<= 0.1) -> FAIL
- V1 contact_64: mean family FDP 0.000 over 3 seeds (<= 0.1) -> FAIL
- V2 contact_16: true cell called in 0 of 3 seeds (needed >= 3) -> FAIL
- interpretable on real data: no

### Per scenario

| scenario | seeds | seeds_with_calls | mean_calls | mean_false | mean_fdp | seeds_true_called | mean_t_true | mean_tests | mean_C_nc_calls |
|---|---|---|---|---|---|---|---|---|---|
| null | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | nan | 0.000 | 0.000 |
| expr | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | nan | 0.000 | 0.000 |
| comp | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | nan | 0.000 | 0.000 |
| depth | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | nan | 0.000 | 0.000 |
| contact_4 | 3 | 0 | 0.000 | 0.000 | 0.000 | 0 | nan | 0.000 | 0.000 |
| contact_16 | 3 | 0 | 0.000 | 0.000 | 0.000 | 0 | nan | 0.000 | 0.000 |
| contact_64 | 3 | 0 | 0.000 | 0.000 | 0.000 | 0 | nan | 0.000 | 0.000 |

## model_free

- V1 null: seeds with any call 0 of 5 (allowed <= 1) -> PASS
- V1 expr: seeds with any call 0 of 5 (allowed <= 1) -> PASS
- V1 comp: seeds with any call 0 of 5 (allowed <= 1) -> PASS
- V1 depth: seeds with any call 0 of 5 (allowed <= 1) -> PASS
- V1 contact_4: mean family FDP 0.000 over 3 seeds (<= 0.1) -> FAIL
- V1 contact_16: mean family FDP 0.000 over 3 seeds (<= 0.1) -> FAIL
- V1 contact_64: mean family FDP 0.000 over 3 seeds (<= 0.1) -> FAIL
- V2 contact_16: true cell called in 0 of 3 seeds (needed >= 3) -> FAIL
- interpretable on real data: no

### Per scenario

| scenario | seeds | seeds_with_calls | mean_calls | mean_false | mean_fdp | seeds_true_called | mean_t_true | mean_tests | mean_C_nc_calls |
|---|---|---|---|---|---|---|---|---|---|
| null | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | nan | 0.000 | 0.000 |
| expr | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | nan | 0.000 | 0.000 |
| comp | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | nan | 0.000 | 0.000 |
| depth | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | nan | 0.000 | 0.000 |
| contact_4 | 3 | 0 | 0.000 | 0.000 | 0.000 | 0 | nan | 0.000 | 0.000 |
| contact_16 | 3 | 0 | 0.000 | 0.000 | 0.000 | 0 | nan | 0.000 | 0.000 |
| contact_64 | 3 | 0 | 0.000 | 0.000 | 0.000 | 0 | nan | 0.000 | 0.000 |

## Per run

| estimator | scenario | seed | n_tests | n_calls | n_false | fdp | n_true | n_true_tested | n_true_called | t_true | C_nc_tests | C_nc_calls | runtime_s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| model_free | comp | 20 | 0 | 0 | 0 | 0.000 | 0 | 0 | 0 | None | 0 | 0 | 619.100 |
| model_free | comp | 21 | 0 | 0 | 0 | 0.000 | 0 | 0 | 0 | None | 0 | 0 | 546.400 |
| model_free | comp | 22 | 0 | 0 | 0 | 0.000 | 0 | 0 | 0 | None | 0 | 0 | 529.100 |
| model_free | comp | 23 | 0 | 0 | 0 | 0.000 | 0 | 0 | 0 | None | 0 | 0 | 696.900 |
| model_free | comp | 24 | 0 | 0 | 0 | 0.000 | 0 | 0 | 0 | None | 0 | 0 | 521.600 |
| model_free | contact_16 | 21 | 0 | 0 | 0 | 0.000 | 1 | 0 | 0 | None | 0 | 0 | 622.100 |
| model_free | contact_16 | 22 | 0 | 0 | 0 | 0.000 | 1 | 0 | 0 | None | 0 | 0 | 572.500 |
| model_free | contact_16 | 24 | 0 | 0 | 0 | 0.000 | 1 | 0 | 0 | None | 0 | 0 | 470.700 |
| model_free | contact_4 | 21 | 0 | 0 | 0 | 0.000 | 1 | 0 | 0 | None | 0 | 0 | 585.600 |
| model_free | contact_4 | 22 | 0 | 0 | 0 | 0.000 | 1 | 0 | 0 | None | 0 | 0 | 631.900 |
| model_free | contact_4 | 24 | 0 | 0 | 0 | 0.000 | 1 | 0 | 0 | None | 0 | 0 | 555.800 |
| model_free | contact_64 | 21 | 0 | 0 | 0 | 0.000 | 1 | 0 | 0 | None | 0 | 0 | 611.600 |
| model_free | contact_64 | 22 | 0 | 0 | 0 | 0.000 | 1 | 0 | 0 | None | 0 | 0 | 575.600 |
| model_free | contact_64 | 24 | 0 | 0 | 0 | 0.000 | 1 | 0 | 0 | None | 0 | 0 | 478.400 |
| model_free | depth | 20 | 0 | 0 | 0 | 0.000 | 0 | 0 | 0 | None | 0 | 0 | 716.300 |
| model_free | depth | 21 | 0 | 0 | 0 | 0.000 | 0 | 0 | 0 | None | 0 | 0 | 576.400 |
| model_free | depth | 22 | 0 | 0 | 0 | 0.000 | 0 | 0 | 0 | None | 0 | 0 | 578.700 |
| model_free | depth | 23 | 0 | 0 | 0 | 0.000 | 0 | 0 | 0 | None | 0 | 0 | 626.200 |
| model_free | depth | 24 | 0 | 0 | 0 | 0.000 | 0 | 0 | 0 | None | 0 | 0 | 511.600 |
| model_free | expr | 20 | 0 | 0 | 0 | 0.000 | 0 | 0 | 0 | None | 0 | 0 | 659.900 |
| model_free | expr | 21 | 0 | 0 | 0 | 0.000 | 0 | 0 | 0 | None | 0 | 0 | 585.400 |
| model_free | expr | 22 | 0 | 0 | 0 | 0.000 | 0 | 0 | 0 | None | 0 | 0 | 572.300 |
| model_free | expr | 23 | 0 | 0 | 0 | 0.000 | 0 | 0 | 0 | None | 0 | 0 | 667.200 |
| model_free | expr | 24 | 0 | 0 | 0 | 0.000 | 0 | 0 | 0 | None | 0 | 0 | 502.600 |
| model_free | null | 20 | 0 | 0 | 0 | 0.000 | 0 | 0 | 0 | None | 0 | 0 | 569.900 |
| model_free | null | 21 | 0 | 0 | 0 | 0.000 | 0 | 0 | 0 | None | 0 | 0 | 563.500 |
| model_free | null | 22 | 0 | 0 | 0 | 0.000 | 0 | 0 | 0 | None | 0 | 0 | 567.000 |
| model_free | null | 23 | 0 | 0 | 0 | 0.000 | 0 | 0 | 0 | None | 0 | 0 | 607.600 |
| model_free | null | 24 | 0 | 0 | 0 | 0.000 | 0 | 0 | 0 | None | 0 | 0 | 538.900 |
| seedtopic | comp | 20 | 0 | 0 | 0 | 0.000 | 0 | 0 | 0 | None | 0 | 0 | 13796.500 |
| seedtopic | comp | 21 | 0 | 0 | 0 | 0.000 | 0 | 0 | 0 | None | 0 | 0 | 13790.900 |
| seedtopic | comp | 22 | 0 | 0 | 0 | 0.000 | 0 | 0 | 0 | None | 0 | 0 | 13570.700 |
| seedtopic | comp | 23 | 0 | 0 | 0 | 0.000 | 0 | 0 | 0 | None | 0 | 0 | 13724.100 |
| seedtopic | comp | 24 | 0 | 0 | 0 | 0.000 | 0 | 0 | 0 | None | 0 | 0 | 13733.000 |
| seedtopic | contact_16 | 21 | 0 | 0 | 0 | 0.000 | 1 | 0 | 0 | None | 0 | 0 | 11274.600 |
| seedtopic | contact_16 | 22 | 0 | 0 | 0 | 0.000 | 1 | 0 | 0 | None | 0 | 0 | 11128.400 |
| seedtopic | contact_16 | 24 | 0 | 0 | 0 | 0.000 | 1 | 0 | 0 | None | 0 | 0 | 11193.300 |
| seedtopic | contact_4 | 21 | 0 | 0 | 0 | 0.000 | 1 | 0 | 0 | None | 0 | 0 | 11233.600 |
| seedtopic | contact_4 | 22 | 0 | 0 | 0 | 0.000 | 1 | 0 | 0 | None | 0 | 0 | 11148.900 |
| seedtopic | contact_4 | 24 | 0 | 0 | 0 | 0.000 | 1 | 0 | 0 | None | 0 | 0 | 11257.800 |
| seedtopic | contact_64 | 21 | 0 | 0 | 0 | 0.000 | 1 | 0 | 0 | None | 0 | 0 | 11241.600 |
| seedtopic | contact_64 | 22 | 0 | 0 | 0 | 0.000 | 1 | 0 | 0 | None | 0 | 0 | 11379.300 |
| seedtopic | contact_64 | 24 | 0 | 0 | 0 | 0.000 | 1 | 0 | 0 | None | 0 | 0 | 11186.000 |
| seedtopic | depth | 20 | 0 | 0 | 0 | 0.000 | 0 | 0 | 0 | None | 0 | 0 | 13674.900 |
| seedtopic | depth | 21 | 0 | 0 | 0 | 0.000 | 0 | 0 | 0 | None | 0 | 0 | 13708.300 |
| seedtopic | depth | 22 | 0 | 0 | 0 | 0.000 | 0 | 0 | 0 | None | 0 | 0 | 13575.400 |
| seedtopic | depth | 23 | 0 | 0 | 0 | 0.000 | 0 | 0 | 0 | None | 0 | 0 | 13667.100 |
| seedtopic | depth | 24 | 0 | 0 | 0 | 0.000 | 0 | 0 | 0 | None | 0 | 0 | 13695.400 |
| seedtopic | expr | 20 | 0 | 0 | 0 | 0.000 | 0 | 0 | 0 | None | 0 | 0 | 13751.400 |
| seedtopic | expr | 21 | 0 | 0 | 0 | 0.000 | 0 | 0 | 0 | None | 0 | 0 | 13729.300 |
| seedtopic | expr | 22 | 0 | 0 | 0 | 0.000 | 0 | 0 | 0 | None | 0 | 0 | 13612.200 |
| seedtopic | expr | 23 | 0 | 0 | 0 | 0.000 | 0 | 0 | 0 | None | 0 | 0 | 13702.700 |
| seedtopic | expr | 24 | 0 | 0 | 0 | 0.000 | 0 | 0 | 0 | None | 0 | 0 | 13744.800 |
| seedtopic | null | 20 | 0 | 0 | 0 | 0.000 | 0 | 0 | 0 | None | 0 | 0 | 13733.900 |
| seedtopic | null | 21 | 0 | 0 | 0 | 0.000 | 0 | 0 | 0 | None | 0 | 0 | 13756.500 |
| seedtopic | null | 22 | 0 | 0 | 0 | 0.000 | 0 | 0 | 0 | None | 0 | 0 | 13714.100 |
| seedtopic | null | 23 | 0 | 0 | 0 | 0.000 | 0 | 0 | 0 | None | 0 | 0 | 13699.000 |
| seedtopic | null | 24 | 0 | 0 | 0 | 0.000 | 0 | 0 | 0 | None | 0 | 0 | 13686.100 |

## Descriptive: niches found, overlap with the planted niche, oracle contrast

| estimator | scenario | seed | harmonics | n_basic | n_csn | discovery_recall | discovery_precision | discovery_jaccard | test_recall | test_precision | test_jaccard | oracle_calls | oracle_false | oracle_true_called | oracle_t_true |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| model_free | comp | 20 | ok | 7 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 0 | nan |
| model_free | comp | 21 | ok | 6 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 0 | nan |
| model_free | comp | 22 | ok | 7 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 0 | nan |
| model_free | comp | 23 | ok | 7 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 0 | nan |
| model_free | comp | 24 | ok | 8 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 0 | nan |
| model_free | contact_16 | 21 | ok | 6 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1 | 0 | 1 | 5.571 |
| model_free | contact_16 | 22 | ok | 7 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1 | 0 | 1 | 6.164 |
| model_free | contact_16 | 24 | ok | 8 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 2 | 0 | 1 | 8.125 |
| model_free | contact_4 | 21 | ok | 6 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 0 | 3.746 |
| model_free | contact_4 | 22 | ok | 7 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 0 | 2.245 |
| model_free | contact_4 | 24 | ok | 8 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1 | 0 | 1 | 6.225 |
| model_free | contact_64 | 21 | ok | 6 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1 | 0 | 1 | 7.424 |
| model_free | contact_64 | 22 | ok | 7 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 4 | 0 | 1 | 7.374 |
| model_free | contact_64 | 24 | ok | 8 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1 | 0 | 1 | 6.886 |
| model_free | depth | 20 | ok | 7 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 2 | 2 | 0 | nan |
| model_free | depth | 21 | ok | 6 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 0 | nan |
| model_free | depth | 22 | ok | 7 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 0 | nan |
| model_free | depth | 23 | ok | 7 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 0 | nan |
| model_free | depth | 24 | ok | 8 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 0 | nan |
| model_free | expr | 20 | ok | 7 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 0 | nan |
| model_free | expr | 21 | ok | 6 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 0 | nan |
| model_free | expr | 22 | ok | 7 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 0 | nan |
| model_free | expr | 23 | ok | 7 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 0 | nan |
| model_free | expr | 24 | ok | 8 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 0 | nan |
| model_free | null | 20 | ok | 7 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 0 | nan |
| model_free | null | 21 | ok | 6 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 0 | nan |
| model_free | null | 22 | ok | 7 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 0 | nan |
| model_free | null | 23 | ok | 7 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 0 | nan |
| model_free | null | 24 | ok | 8 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 0 | nan |
| seedtopic | comp | 20 | ok | 8 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 0 | nan |
| seedtopic | comp | 21 | ok | 8 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 0 | nan |
| seedtopic | comp | 22 | ok | 8 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 0 | nan |
| seedtopic | comp | 23 | ok | 7 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 0 | nan |
| seedtopic | comp | 24 | ok | 8 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 0 | nan |
| seedtopic | contact_16 | 21 | ok | 8 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 3 | 0 | 1 | 7.071 |
| seedtopic | contact_16 | 22 | ok | 7 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 5 | 0 | 1 | 14.925 |
| seedtopic | contact_16 | 24 | ok | 8 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 3 | 0 | 1 | 12.380 |
| seedtopic | contact_4 | 21 | ok | 8 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 0 | 4.648 |
| seedtopic | contact_4 | 22 | ok | 7 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 0 | 4.277 |
| seedtopic | contact_4 | 24 | ok | 8 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 0 | 3.119 |
| seedtopic | contact_64 | 21 | ok | 8 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 9 | 0 | 1 | 13.266 |
| seedtopic | contact_64 | 22 | ok | 7 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 9 | 1 | 1 | 12.459 |
| seedtopic | contact_64 | 24 | ok | 8 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 8 | 1 | 1 | 9.216 |
| seedtopic | depth | 20 | ok | 8 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 0 | nan |
| seedtopic | depth | 21 | ok | 8 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 0 | nan |
| seedtopic | depth | 22 | ok | 7 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 0 | nan |
| seedtopic | depth | 23 | ok | 8 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 0 | nan |
| seedtopic | depth | 24 | ok | 8 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 0 | nan |
| seedtopic | expr | 20 | ok | 8 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 0 | nan |
| seedtopic | expr | 21 | ok | 8 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 0 | nan |
| seedtopic | expr | 22 | ok | 8 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 0 | nan |
| seedtopic | expr | 23 | ok | 7 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 0 | nan |
| seedtopic | expr | 24 | ok | 8 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 0 | nan |
| seedtopic | null | 20 | ok | 8 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 0 | nan |
| seedtopic | null | 21 | ok | 8 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 0 | nan |
| seedtopic | null | 22 | ok | 7 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 0 | nan |
| seedtopic | null | 23 | ok | 7 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 0 | nan |
| seedtopic | null | 24 | ok | 8 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 0 | nan |