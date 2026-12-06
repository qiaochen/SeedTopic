# Both-ends call rule, stage 1: validation on simulation

Known-niche contrast (v3); rule 'both' = intersection-union of the receiver-side (v3) and sender-side contrasts; criteria on it, other rules descriptive.

## seedtopic

- V1 null: seeds with any call 0 of 5 (allowed <= 1) -> PASS
- V1 expr: seeds with any call 0 of 5 (allowed <= 1) -> PASS
- V1 comp: seeds with any call 0 of 5 (allowed <= 1) -> PASS
- V1 depth: seeds with any call 0 of 5 (allowed <= 1) -> PASS
- V1 contact_4: mean FDP 0.0 over 5 seeds (<= 0.1) -> PASS
- V1 contact_16: mean FDP 0.0 over 5 seeds (<= 0.1) -> PASS
- V1 contact_64: mean FDP 0.0 over 5 seeds (<= 0.1) -> PASS
- V2 contact_16: contact cell called in 5 of 5 seeds (needed >= 3) -> PASS
- V3 recvonly_16: seeds with any call 0 of 5 (allowed <= 1) -> PASS
- V3 sendonly_16: seeds with any call 0 of 5 (allowed <= 1) -> PASS
- V4 null: seeds with any C_nc call 0 of 5 (allowed <= 1) -> PASS
- V4 expr: seeds with any C_nc call 0 of 5 (allowed <= 1) -> PASS
- V4 comp: seeds with any C_nc call 0 of 5 (allowed <= 1) -> PASS
- V4 depth: seeds with any C_nc call 0 of 5 (allowed <= 1) -> PASS
- V4 contact_4: seeds with any C_nc call 0 of 5 (allowed <= 1) -> PASS
- V4 contact_16: seeds with any C_nc call 0 of 5 (allowed <= 1) -> PASS
- V4 contact_64: seeds with any C_nc call 0 of 5 (allowed <= 1) -> PASS
- V4 recvonly_16: seeds with any C_nc call 0 of 5 (allowed <= 1) -> PASS
- V4 sendonly_16: seeds with any C_nc call 0 of 5 (allowed <= 1) -> PASS
- usable on real data (V1-V4): yes

## model_free

- V1 null: seeds with any call 0 of 5 (allowed <= 1) -> PASS
- V1 expr: seeds with any call 0 of 5 (allowed <= 1) -> PASS
- V1 comp: seeds with any call 0 of 5 (allowed <= 1) -> PASS
- V1 depth: seeds with any call 0 of 5 (allowed <= 1) -> PASS
- V1 contact_4: mean FDP 0.0 over 5 seeds (<= 0.1) -> PASS
- V1 contact_16: mean FDP 0.0 over 5 seeds (<= 0.1) -> PASS
- V1 contact_64: mean FDP 0.0 over 5 seeds (<= 0.1) -> PASS
- V2 contact_16: contact cell called in 5 of 5 seeds (needed >= 3) -> PASS
- V3 recvonly_16: seeds with any call 0 of 5 (allowed <= 1) -> PASS
- V3 sendonly_16: seeds with any call 0 of 5 (allowed <= 1) -> PASS
- V4 null: seeds with any C_nc call 0 of 5 (allowed <= 1) -> PASS
- V4 expr: seeds with any C_nc call 0 of 5 (allowed <= 1) -> PASS
- V4 comp: seeds with any C_nc call 0 of 5 (allowed <= 1) -> PASS
- V4 depth: seeds with any C_nc call 0 of 5 (allowed <= 1) -> PASS
- V4 contact_4: seeds with any C_nc call 0 of 5 (allowed <= 1) -> PASS
- V4 contact_16: seeds with any C_nc call 0 of 5 (allowed <= 1) -> PASS
- V4 contact_64: seeds with any C_nc call 0 of 5 (allowed <= 1) -> PASS
- V4 recvonly_16: seeds with any C_nc call 0 of 5 (allowed <= 1) -> PASS
- V4 sendonly_16: seeds with any C_nc call 0 of 5 (allowed <= 1) -> PASS
- usable on real data (V1-V4): yes

### seedtopic, rule both: per scenario

| scenario | seeds | seeds_with_calls | mean_calls | mean_false | mean_fdp | seeds_contact_cell_called | mean_t_contact_cell | mean_tests | seeds_with_C_nc_call |
|---|---|---|---|---|---|---|---|---|---|
| null | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | nan | 723.200 | 0 |
| expr | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | nan | 723.200 | 0 |
| comp | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | nan | 745.600 | 0 |
| depth | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | nan | 723.200 | 0 |
| contact_4 | 5 | 3 | 0.600 | 0.000 | 0.000 | 3 | 5.458 | 723.200 | 0 |
| contact_16 | 5 | 5 | 2.600 | 0.000 | 0.000 | 5 | 10.907 | 723.200 | 0 |
| contact_64 | 5 | 5 | 5.200 | 0.000 | 0.000 | 5 | 14.221 | 723.200 | 0 |
| recvonly_16 | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0.196 | 723.200 | 0 |
| sendonly_16 | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0.330 | 723.200 | 0 |

### seedtopic, rule v3: per scenario

| scenario | seeds | seeds_with_calls | mean_calls | mean_false | mean_fdp | seeds_contact_cell_called | mean_t_contact_cell | mean_tests | seeds_with_C_nc_call |
|---|---|---|---|---|---|---|---|---|---|
| null | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | nan | 723.200 | 0 |
| expr | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | nan | 723.200 | 0 |
| comp | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | nan | 745.600 | 0 |
| depth | 5 | 2 | 0.400 | 0.400 | 0.400 | 0 | nan | 723.200 | 0 |
| contact_4 | 5 | 3 | 0.600 | 0.000 | 0.000 | 3 | 5.493 | 723.200 | 0 |
| contact_16 | 5 | 5 | 4.600 | 0.200 | 0.033 | 5 | 10.907 | 723.200 | 0 |
| contact_64 | 5 | 5 | 8.000 | 0.200 | 0.029 | 5 | 14.221 | 723.200 | 0 |
| recvonly_16 | 5 | 5 | 4.000 | 4.000 | 1.000 | 5 | 10.890 | 723.200 | 0 |
| sendonly_16 | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | -0.482 | 723.200 | 1 |

### seedtopic, rule sender: per scenario

| scenario | seeds | seeds_with_calls | mean_calls | mean_false | mean_fdp | seeds_contact_cell_called | mean_t_contact_cell | mean_tests | seeds_with_C_nc_call |
|---|---|---|---|---|---|---|---|---|---|
| null | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | nan | 723.200 | 0 |
| expr | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | nan | 723.200 | 0 |
| comp | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | nan | 745.600 | 0 |
| depth | 5 | 1 | 0.400 | 0.400 | 0.200 | 0 | nan | 723.200 | 0 |
| contact_4 | 5 | 4 | 1.000 | 0.000 | 0.000 | 4 | 6.490 | 723.200 | 0 |
| contact_16 | 5 | 5 | 6.400 | 0.200 | 0.033 | 5 | 14.094 | 723.200 | 0 |
| contact_64 | 5 | 5 | 10.600 | 0.600 | 0.056 | 5 | 21.699 | 723.200 | 0 |
| recvonly_16 | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0.117 | 723.200 | 0 |
| sendonly_16 | 5 | 5 | 7.600 | 7.600 | 1.000 | 5 | 13.664 | 723.200 | 0 |

### model_free, rule both: per scenario

| scenario | seeds | seeds_with_calls | mean_calls | mean_false | mean_fdp | seeds_contact_cell_called | mean_t_contact_cell | mean_tests | seeds_with_C_nc_call |
|---|---|---|---|---|---|---|---|---|---|
| null | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | nan | 723.200 | 0 |
| expr | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | nan | 723.200 | 0 |
| comp | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | nan | 745.600 | 0 |
| depth | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | nan | 723.200 | 0 |
| contact_4 | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | 3.535 | 723.200 | 0 |
| contact_16 | 5 | 5 | 1.000 | 0.000 | 0.000 | 5 | 8.095 | 723.200 | 0 |
| contact_64 | 5 | 5 | 1.200 | 0.000 | 0.000 | 5 | 9.842 | 723.200 | 0 |
| recvonly_16 | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0.600 | 723.200 | 0 |
| sendonly_16 | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0.450 | 723.200 | 0 |

### model_free, rule v3: per scenario

| scenario | seeds | seeds_with_calls | mean_calls | mean_false | mean_fdp | seeds_contact_cell_called | mean_t_contact_cell | mean_tests | seeds_with_C_nc_call |
|---|---|---|---|---|---|---|---|---|---|
| null | 5 | 1 | 0.200 | 0.200 | 0.200 | 0 | nan | 723.200 | 0 |
| expr | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | nan | 723.200 | 0 |
| comp | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | nan | 745.600 | 0 |
| depth | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | nan | 723.200 | 1 |
| contact_4 | 5 | 1 | 0.200 | 0.000 | 0.000 | 1 | 3.965 | 723.200 | 0 |
| contact_16 | 5 | 5 | 1.200 | 0.000 | 0.000 | 5 | 8.591 | 723.200 | 0 |
| contact_64 | 5 | 5 | 1.400 | 0.000 | 0.000 | 5 | 9.842 | 723.200 | 1 |
| recvonly_16 | 5 | 3 | 0.800 | 0.800 | 0.600 | 3 | 6.211 | 723.200 | 1 |
| sendonly_16 | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0.083 | 723.200 | 0 |

### model_free, rule sender: per scenario

| scenario | seeds | seeds_with_calls | mean_calls | mean_false | mean_fdp | seeds_contact_cell_called | mean_t_contact_cell | mean_tests | seeds_with_C_nc_call |
|---|---|---|---|---|---|---|---|---|---|
| null | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | nan | 723.200 | 0 |
| expr | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | nan | 723.200 | 0 |
| comp | 5 | 1 | 0.200 | 0.200 | 0.200 | 0 | nan | 745.600 | 1 |
| depth | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | nan | 723.200 | 1 |
| contact_4 | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | 3.710 | 723.200 | 0 |
| contact_16 | 5 | 5 | 1.200 | 0.000 | 0.000 | 5 | 9.268 | 723.200 | 0 |
| contact_64 | 5 | 5 | 2.400 | 0.200 | 0.029 | 5 | 16.146 | 723.200 | 0 |
| recvonly_16 | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0.022 | 723.200 | 0 |
| sendonly_16 | 5 | 2 | 0.600 | 0.600 | 0.400 | 2 | 4.171 | 723.200 | 0 |

## Per run

| estimator | rule | scenario | seed | n_tests | n_calls | n_false | true_called | contact_cell_called | t_contact_cell | C_nc_calls | fdp | epochs_run | runtime_s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| model_free | both | comp | 50 | 760 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 60.900 |
| model_free | both | comp | 51 | 632 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 57.700 |
| model_free | both | comp | 52 | 736 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 61.000 |
| model_free | both | comp | 53 | 824 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 63.200 |
| model_free | both | comp | 54 | 776 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 59.800 |
| model_free | both | contact_16 | 50 | 728 | 1 | 0 | 1 | 1 | 7.080 | 0 | 0.000 | nan | 55.000 |
| model_free | both | contact_16 | 51 | 608 | 1 | 0 | 1 | 1 | 8.067 | 0 | 0.000 | nan | 59.500 |
| model_free | both | contact_16 | 52 | 712 | 1 | 0 | 1 | 1 | 7.268 | 0 | 0.000 | nan | 60.000 |
| model_free | both | contact_16 | 53 | 816 | 1 | 0 | 1 | 1 | 8.568 | 0 | 0.000 | nan | 58.400 |
| model_free | both | contact_16 | 54 | 752 | 1 | 0 | 1 | 1 | 9.491 | 0 | 0.000 | nan | 59.500 |
| model_free | both | contact_4 | 50 | 728 | 0 | 0 | 0 | 0 | 4.398 | 0 | 0.000 | nan | 58.600 |
| model_free | both | contact_4 | 51 | 608 | 0 | 0 | 0 | 0 | 3.308 | 0 | 0.000 | nan | 57.100 |
| model_free | both | contact_4 | 52 | 712 | 0 | 0 | 0 | 0 | 3.435 | 0 | 0.000 | nan | 60.700 |
| model_free | both | contact_4 | 53 | 816 | 0 | 0 | 0 | 0 | 4.277 | 0 | 0.000 | nan | 61.200 |
| model_free | both | contact_4 | 54 | 752 | 0 | 0 | 0 | 0 | 2.260 | 0 | 0.000 | nan | 59.400 |
| model_free | both | contact_64 | 50 | 728 | 1 | 0 | 1 | 1 | 11.120 | 0 | 0.000 | nan | 57.100 |
| model_free | both | contact_64 | 51 | 608 | 2 | 0 | 1 | 1 | 9.198 | 0 | 0.000 | nan | 60.200 |
| model_free | both | contact_64 | 52 | 712 | 1 | 0 | 1 | 1 | 10.791 | 0 | 0.000 | nan | 59.600 |
| model_free | both | contact_64 | 53 | 816 | 1 | 0 | 1 | 1 | 8.731 | 0 | 0.000 | nan | 62.200 |
| model_free | both | contact_64 | 54 | 752 | 1 | 0 | 1 | 1 | 9.369 | 0 | 0.000 | nan | 58.600 |
| model_free | both | depth | 50 | 728 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 63.000 |
| model_free | both | depth | 51 | 608 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 59.100 |
| model_free | both | depth | 52 | 712 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 61.100 |
| model_free | both | depth | 53 | 816 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 59.900 |
| model_free | both | depth | 54 | 752 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 63.300 |
| model_free | both | expr | 50 | 728 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 57.400 |
| model_free | both | expr | 51 | 608 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 56.600 |
| model_free | both | expr | 52 | 712 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 61.100 |
| model_free | both | expr | 53 | 816 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 60.000 |
| model_free | both | expr | 54 | 752 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 61.000 |
| model_free | both | null | 50 | 728 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 57.900 |
| model_free | both | null | 51 | 608 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 57.900 |
| model_free | both | null | 52 | 712 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 59.800 |
| model_free | both | null | 53 | 816 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 60.200 |
| model_free | both | null | 54 | 752 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 59.800 |
| model_free | both | recvonly_16 | 50 | 728 | 0 | 0 | 0 | 0 | 0.000 | 0 | 0.000 | nan | 58.400 |
| model_free | both | recvonly_16 | 51 | 608 | 0 | 0 | 0 | 0 | 0.000 | 0 | 0.000 | nan | 57.800 |
| model_free | both | recvonly_16 | 52 | 712 | 0 | 0 | 0 | 0 | 1.210 | 0 | 0.000 | nan | 58.300 |
| model_free | both | recvonly_16 | 53 | 816 | 0 | 0 | 0 | 0 | 0.000 | 0 | 0.000 | nan | 57.600 |
| model_free | both | recvonly_16 | 54 | 752 | 0 | 0 | 0 | 0 | 1.790 | 0 | 0.000 | nan | 59.300 |
| model_free | both | sendonly_16 | 50 | 728 | 0 | 0 | 0 | 0 | 0.000 | 0 | 0.000 | nan | 56.700 |
| model_free | both | sendonly_16 | 51 | 608 | 0 | 0 | 0 | 0 | 0.850 | 0 | 0.000 | nan | 55.800 |
| model_free | both | sendonly_16 | 52 | 712 | 0 | 0 | 0 | 0 | 0.813 | 0 | 0.000 | nan | 55.900 |
| model_free | both | sendonly_16 | 53 | 816 | 0 | 0 | 0 | 0 | 0.587 | 0 | 0.000 | nan | 55.900 |
| model_free | both | sendonly_16 | 54 | 752 | 0 | 0 | 0 | 0 | 0.000 | 0 | 0.000 | nan | 59.900 |
| model_free | sender | comp | 50 | 760 | 1 | 1 | 0 | 0 | nan | 0 | 1.000 | nan | 60.900 |
| model_free | sender | comp | 51 | 632 | 0 | 0 | 0 | 0 | nan | 1 | 0.000 | nan | 57.700 |
| model_free | sender | comp | 52 | 736 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 61.000 |
| model_free | sender | comp | 53 | 824 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 63.200 |
| model_free | sender | comp | 54 | 776 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 59.800 |
| model_free | sender | contact_16 | 50 | 728 | 1 | 0 | 1 | 1 | 7.308 | 0 | 0.000 | nan | 55.000 |
| model_free | sender | contact_16 | 51 | 608 | 2 | 0 | 1 | 1 | 10.246 | 0 | 0.000 | nan | 59.500 |
| model_free | sender | contact_16 | 52 | 712 | 1 | 0 | 1 | 1 | 10.191 | 0 | 0.000 | nan | 60.000 |
| model_free | sender | contact_16 | 53 | 816 | 1 | 0 | 1 | 1 | 8.568 | 0 | 0.000 | nan | 58.400 |
| model_free | sender | contact_16 | 54 | 752 | 1 | 0 | 1 | 1 | 10.025 | 0 | 0.000 | nan | 59.500 |
| model_free | sender | contact_4 | 50 | 728 | 0 | 0 | 0 | 0 | 4.543 | 0 | 0.000 | nan | 58.600 |
| model_free | sender | contact_4 | 51 | 608 | 0 | 0 | 0 | 0 | 3.775 | 0 | 0.000 | nan | 57.100 |
| model_free | sender | contact_4 | 52 | 712 | 0 | 0 | 0 | 0 | 3.699 | 0 | 0.000 | nan | 60.700 |
| model_free | sender | contact_4 | 53 | 816 | 0 | 0 | 0 | 0 | 4.277 | 0 | 0.000 | nan | 61.200 |
| model_free | sender | contact_4 | 54 | 752 | 0 | 0 | 0 | 0 | 2.260 | 0 | 0.000 | nan | 59.400 |
| model_free | sender | contact_64 | 50 | 728 | 1 | 0 | 1 | 1 | 13.404 | 0 | 0.000 | nan | 57.100 |
| model_free | sender | contact_64 | 51 | 608 | 7 | 1 | 1 | 1 | 16.732 | 0 | 0.143 | nan | 60.200 |
| model_free | sender | contact_64 | 52 | 712 | 1 | 0 | 1 | 1 | 17.894 | 0 | 0.000 | nan | 59.600 |
| model_free | sender | contact_64 | 53 | 816 | 2 | 0 | 1 | 1 | 12.154 | 0 | 0.000 | nan | 62.200 |
| model_free | sender | contact_64 | 54 | 752 | 1 | 0 | 1 | 1 | 20.546 | 0 | 0.000 | nan | 58.600 |
| model_free | sender | depth | 50 | 728 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 63.000 |
| model_free | sender | depth | 51 | 608 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 59.100 |
| model_free | sender | depth | 52 | 712 | 0 | 0 | 0 | 0 | nan | 1 | 0.000 | nan | 61.100 |
| model_free | sender | depth | 53 | 816 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 59.900 |
| model_free | sender | depth | 54 | 752 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 63.300 |
| model_free | sender | expr | 50 | 728 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 57.400 |
| model_free | sender | expr | 51 | 608 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 56.600 |
| model_free | sender | expr | 52 | 712 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 61.100 |
| model_free | sender | expr | 53 | 816 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 60.000 |
| model_free | sender | expr | 54 | 752 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 61.000 |
| model_free | sender | null | 50 | 728 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 57.900 |
| model_free | sender | null | 51 | 608 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 57.900 |
| model_free | sender | null | 52 | 712 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 59.800 |
| model_free | sender | null | 53 | 816 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 60.200 |
| model_free | sender | null | 54 | 752 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 59.800 |
| model_free | sender | recvonly_16 | 50 | 728 | 0 | 0 | 0 | 0 | -0.723 | 0 | 0.000 | nan | 58.400 |
| model_free | sender | recvonly_16 | 51 | 608 | 0 | 0 | 0 | 0 | -1.724 | 0 | 0.000 | nan | 57.800 |
| model_free | sender | recvonly_16 | 52 | 712 | 0 | 0 | 0 | 0 | 1.210 | 0 | 0.000 | nan | 58.300 |
| model_free | sender | recvonly_16 | 53 | 816 | 0 | 0 | 0 | 0 | -0.440 | 0 | 0.000 | nan | 57.600 |
| model_free | sender | recvonly_16 | 54 | 752 | 0 | 0 | 0 | 0 | 1.790 | 0 | 0.000 | nan | 59.300 |
| model_free | sender | sendonly_16 | 50 | 728 | 0 | 0 | 0 | 0 | 4.111 | 0 | 0.000 | nan | 56.700 |
| model_free | sender | sendonly_16 | 51 | 608 | 2 | 2 | 0 | 1 | 4.881 | 0 | 1.000 | nan | 55.800 |
| model_free | sender | sendonly_16 | 52 | 712 | 1 | 1 | 0 | 1 | 6.365 | 0 | 1.000 | nan | 55.900 |
| model_free | sender | sendonly_16 | 53 | 816 | 0 | 0 | 0 | 0 | 3.997 | 0 | 0.000 | nan | 55.900 |
| model_free | sender | sendonly_16 | 54 | 752 | 0 | 0 | 0 | 0 | 1.504 | 0 | 0.000 | nan | 59.900 |
| model_free | v3 | comp | 50 | 760 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 60.900 |
| model_free | v3 | comp | 51 | 632 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 57.700 |
| model_free | v3 | comp | 52 | 736 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 61.000 |
| model_free | v3 | comp | 53 | 824 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 63.200 |
| model_free | v3 | comp | 54 | 776 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 59.800 |
| model_free | v3 | contact_16 | 50 | 728 | 1 | 0 | 1 | 1 | 7.080 | 0 | 0.000 | nan | 55.000 |
| model_free | v3 | contact_16 | 51 | 608 | 1 | 0 | 1 | 1 | 8.067 | 0 | 0.000 | nan | 59.500 |
| model_free | v3 | contact_16 | 52 | 712 | 1 | 0 | 1 | 1 | 7.268 | 0 | 0.000 | nan | 60.000 |
| model_free | v3 | contact_16 | 53 | 816 | 1 | 0 | 1 | 1 | 11.049 | 0 | 0.000 | nan | 58.400 |
| model_free | v3 | contact_16 | 54 | 752 | 2 | 0 | 1 | 1 | 9.491 | 0 | 0.000 | nan | 59.500 |
| model_free | v3 | contact_4 | 50 | 728 | 0 | 0 | 0 | 0 | 4.398 | 0 | 0.000 | nan | 58.600 |
| model_free | v3 | contact_4 | 51 | 608 | 0 | 0 | 0 | 0 | 3.308 | 0 | 0.000 | nan | 57.100 |
| model_free | v3 | contact_4 | 52 | 712 | 0 | 0 | 0 | 0 | 3.435 | 0 | 0.000 | nan | 60.700 |
| model_free | v3 | contact_4 | 53 | 816 | 1 | 0 | 1 | 1 | 6.104 | 0 | 0.000 | nan | 61.200 |
| model_free | v3 | contact_4 | 54 | 752 | 0 | 0 | 0 | 0 | 2.580 | 0 | 0.000 | nan | 59.400 |
| model_free | v3 | contact_64 | 50 | 728 | 2 | 0 | 1 | 1 | 11.120 | 1 | 0.000 | nan | 57.100 |
| model_free | v3 | contact_64 | 51 | 608 | 2 | 0 | 1 | 1 | 9.198 | 0 | 0.000 | nan | 60.200 |
| model_free | v3 | contact_64 | 52 | 712 | 1 | 0 | 1 | 1 | 10.791 | 0 | 0.000 | nan | 59.600 |
| model_free | v3 | contact_64 | 53 | 816 | 1 | 0 | 1 | 1 | 8.731 | 0 | 0.000 | nan | 62.200 |
| model_free | v3 | contact_64 | 54 | 752 | 1 | 0 | 1 | 1 | 9.369 | 0 | 0.000 | nan | 58.600 |
| model_free | v3 | depth | 50 | 728 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 63.000 |
| model_free | v3 | depth | 51 | 608 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 59.100 |
| model_free | v3 | depth | 52 | 712 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 61.100 |
| model_free | v3 | depth | 53 | 816 | 0 | 0 | 0 | 0 | nan | 1 | 0.000 | nan | 59.900 |
| model_free | v3 | depth | 54 | 752 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 63.300 |
| model_free | v3 | expr | 50 | 728 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 57.400 |
| model_free | v3 | expr | 51 | 608 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 56.600 |
| model_free | v3 | expr | 52 | 712 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 61.100 |
| model_free | v3 | expr | 53 | 816 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 60.000 |
| model_free | v3 | expr | 54 | 752 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 61.000 |
| model_free | v3 | null | 50 | 728 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 57.900 |
| model_free | v3 | null | 51 | 608 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 57.900 |
| model_free | v3 | null | 52 | 712 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 59.800 |
| model_free | v3 | null | 53 | 816 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 60.200 |
| model_free | v3 | null | 54 | 752 | 1 | 1 | 0 | 0 | nan | 0 | 1.000 | nan | 59.800 |
| model_free | v3 | recvonly_16 | 50 | 728 | 1 | 1 | 0 | 1 | 5.976 | 1 | 1.000 | nan | 58.400 |
| model_free | v3 | recvonly_16 | 51 | 608 | 0 | 0 | 0 | 0 | 4.010 | 0 | 0.000 | nan | 57.800 |
| model_free | v3 | recvonly_16 | 52 | 712 | 0 | 0 | 0 | 0 | 4.486 | 0 | 0.000 | nan | 58.300 |
| model_free | v3 | recvonly_16 | 53 | 816 | 2 | 2 | 0 | 1 | 9.005 | 0 | 1.000 | nan | 57.600 |
| model_free | v3 | recvonly_16 | 54 | 752 | 1 | 1 | 0 | 1 | 7.577 | 0 | 1.000 | nan | 59.300 |
| model_free | v3 | sendonly_16 | 50 | 728 | 0 | 0 | 0 | 0 | -0.159 | 0 | 0.000 | nan | 56.700 |
| model_free | v3 | sendonly_16 | 51 | 608 | 0 | 0 | 0 | 0 | 0.850 | 0 | 0.000 | nan | 55.800 |
| model_free | v3 | sendonly_16 | 52 | 712 | 0 | 0 | 0 | 0 | 0.813 | 0 | 0.000 | nan | 55.900 |
| model_free | v3 | sendonly_16 | 53 | 816 | 0 | 0 | 0 | 0 | 0.587 | 0 | 0.000 | nan | 55.900 |
| model_free | v3 | sendonly_16 | 54 | 752 | 0 | 0 | 0 | 0 | -1.678 | 0 | 0.000 | nan | 59.900 |
| seedtopic | both | comp | 50 | 760 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 152.000 | 2653.500 |
| seedtopic | both | comp | 51 | 632 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 185.000 | 3160.200 |
| seedtopic | both | comp | 52 | 736 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 185.000 | 3196.000 |
| seedtopic | both | comp | 53 | 824 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 176.000 | 2948.700 |
| seedtopic | both | comp | 54 | 776 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 233.000 | 3800.200 |
| seedtopic | both | contact_16 | 50 | 728 | 2 | 0 | 1 | 1 | 9.496 | 0 | 0.000 | 193.000 | 3056.500 |
| seedtopic | both | contact_16 | 51 | 608 | 2 | 0 | 1 | 1 | 10.584 | 0 | 0.000 | 128.000 | 2158.300 |
| seedtopic | both | contact_16 | 52 | 712 | 3 | 0 | 1 | 1 | 9.243 | 0 | 0.000 | 176.000 | 2810.800 |
| seedtopic | both | contact_16 | 53 | 816 | 3 | 0 | 1 | 1 | 12.107 | 0 | 0.000 | 163.000 | 2797.800 |
| seedtopic | both | contact_16 | 54 | 752 | 3 | 0 | 1 | 1 | 13.104 | 0 | 0.000 | 127.000 | 2123.300 |
| seedtopic | both | contact_4 | 50 | 728 | 0 | 0 | 0 | 0 | 2.625 | 0 | 0.000 | 122.000 | 2065.900 |
| seedtopic | both | contact_4 | 51 | 608 | 1 | 0 | 1 | 1 | 6.130 | 0 | 0.000 | 158.000 | 2592.700 |
| seedtopic | both | contact_4 | 52 | 712 | 0 | 0 | 0 | 0 | 3.914 | 0 | 0.000 | 176.000 | 2906.100 |
| seedtopic | both | contact_4 | 53 | 816 | 1 | 0 | 1 | 1 | 5.624 | 0 | 0.000 | 167.000 | 2812.800 |
| seedtopic | both | contact_4 | 54 | 752 | 1 | 0 | 1 | 1 | 8.999 | 0 | 0.000 | 171.000 | 2727.700 |
| seedtopic | both | contact_64 | 50 | 728 | 4 | 0 | 1 | 1 | 12.167 | 0 | 0.000 | 173.000 | 2804.600 |
| seedtopic | both | contact_64 | 51 | 608 | 5 | 0 | 1 | 1 | 13.693 | 0 | 0.000 | 138.000 | 2348.200 |
| seedtopic | both | contact_64 | 52 | 712 | 5 | 0 | 1 | 1 | 14.506 | 0 | 0.000 | 133.000 | 2233.400 |
| seedtopic | both | contact_64 | 53 | 816 | 6 | 0 | 1 | 1 | 12.303 | 0 | 0.000 | 161.000 | 2750.800 |
| seedtopic | both | contact_64 | 54 | 752 | 6 | 0 | 1 | 1 | 18.437 | 0 | 0.000 | 198.000 | 3016.400 |
| seedtopic | both | depth | 50 | 728 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 146.000 | 2573.500 |
| seedtopic | both | depth | 51 | 608 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 156.000 | 2788.100 |
| seedtopic | both | depth | 52 | 712 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 248.000 | 4089.300 |
| seedtopic | both | depth | 53 | 816 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 141.000 | 2524.900 |
| seedtopic | both | depth | 54 | 752 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 171.000 | 2922.800 |
| seedtopic | both | expr | 50 | 728 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 199.000 | 3114.300 |
| seedtopic | both | expr | 51 | 608 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 184.000 | 3049.300 |
| seedtopic | both | expr | 52 | 712 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 205.000 | 3441.000 |
| seedtopic | both | expr | 53 | 816 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 129.000 | 2346.500 |
| seedtopic | both | expr | 54 | 752 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 122.000 | 2210.700 |
| seedtopic | both | null | 50 | 728 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 148.000 | 2589.300 |
| seedtopic | both | null | 51 | 608 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 220.000 | 3550.400 |
| seedtopic | both | null | 52 | 712 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 129.000 | 2321.200 |
| seedtopic | both | null | 53 | 816 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 177.000 | 2974.700 |
| seedtopic | both | null | 54 | 752 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 127.000 | 2280.300 |
| seedtopic | both | recvonly_16 | 50 | 728 | 0 | 0 | 0 | 0 | 0.000 | 0 | 0.000 | 136.000 | 2310.300 |
| seedtopic | both | recvonly_16 | 51 | 608 | 0 | 0 | 0 | 0 | 0.000 | 0 | 0.000 | 175.000 | 2758.500 |
| seedtopic | both | recvonly_16 | 52 | 712 | 0 | 0 | 0 | 0 | 0.000 | 0 | 0.000 | 218.000 | 3194.100 |
| seedtopic | both | recvonly_16 | 53 | 816 | 0 | 0 | 0 | 0 | 0.601 | 0 | 0.000 | 215.000 | 3382.700 |
| seedtopic | both | recvonly_16 | 54 | 752 | 0 | 0 | 0 | 0 | 0.377 | 0 | 0.000 | 124.000 | 1993.300 |
| seedtopic | both | sendonly_16 | 50 | 728 | 0 | 0 | 0 | 0 | 0.000 | 0 | 0.000 | 130.000 | 1825.000 |
| seedtopic | both | sendonly_16 | 51 | 608 | 0 | 0 | 0 | 0 | 1.119 | 0 | 0.000 | 157.000 | 2028.900 |
| seedtopic | both | sendonly_16 | 52 | 712 | 0 | 0 | 0 | 0 | 0.000 | 0 | 0.000 | 176.000 | 2389.800 |
| seedtopic | both | sendonly_16 | 53 | 816 | 0 | 0 | 0 | 0 | 0.316 | 0 | 0.000 | 184.000 | 2458.100 |
| seedtopic | both | sendonly_16 | 54 | 752 | 0 | 0 | 0 | 0 | 0.212 | 0 | 0.000 | 151.000 | 2172.000 |
| seedtopic | sender | comp | 50 | 760 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 152.000 | 2653.500 |
| seedtopic | sender | comp | 51 | 632 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 185.000 | 3160.200 |
| seedtopic | sender | comp | 52 | 736 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 185.000 | 3196.000 |
| seedtopic | sender | comp | 53 | 824 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 176.000 | 2948.700 |
| seedtopic | sender | comp | 54 | 776 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 233.000 | 3800.200 |
| seedtopic | sender | contact_16 | 50 | 728 | 6 | 0 | 1 | 1 | 11.232 | 0 | 0.000 | 193.000 | 3056.500 |
| seedtopic | sender | contact_16 | 51 | 608 | 7 | 0 | 1 | 1 | 16.405 | 0 | 0.000 | 128.000 | 2158.300 |
| seedtopic | sender | contact_16 | 52 | 712 | 6 | 1 | 1 | 1 | 13.545 | 0 | 0.167 | 176.000 | 2810.800 |
| seedtopic | sender | contact_16 | 53 | 816 | 7 | 0 | 1 | 1 | 13.349 | 0 | 0.000 | 163.000 | 2797.800 |
| seedtopic | sender | contact_16 | 54 | 752 | 6 | 0 | 1 | 1 | 15.941 | 0 | 0.000 | 127.000 | 2123.300 |
| seedtopic | sender | contact_4 | 50 | 728 | 1 | 0 | 1 | 1 | 5.140 | 0 | 0.000 | 122.000 | 2065.900 |
| seedtopic | sender | contact_4 | 51 | 608 | 2 | 0 | 1 | 1 | 7.419 | 0 | 0.000 | 158.000 | 2592.700 |
| seedtopic | sender | contact_4 | 52 | 712 | 0 | 0 | 0 | 0 | 4.671 | 0 | 0.000 | 176.000 | 2906.100 |
| seedtopic | sender | contact_4 | 53 | 816 | 1 | 0 | 1 | 1 | 5.624 | 0 | 0.000 | 167.000 | 2812.800 |
| seedtopic | sender | contact_4 | 54 | 752 | 1 | 0 | 1 | 1 | 9.594 | 0 | 0.000 | 171.000 | 2727.700 |
| seedtopic | sender | contact_64 | 50 | 728 | 11 | 0 | 1 | 1 | 18.937 | 0 | 0.000 | 173.000 | 2804.600 |
| seedtopic | sender | contact_64 | 51 | 608 | 10 | 0 | 1 | 1 | 20.284 | 0 | 0.000 | 138.000 | 2348.200 |
| seedtopic | sender | contact_64 | 52 | 712 | 10 | 1 | 1 | 1 | 22.636 | 0 | 0.100 | 133.000 | 2233.400 |
| seedtopic | sender | contact_64 | 53 | 816 | 11 | 1 | 1 | 1 | 20.832 | 0 | 0.091 | 161.000 | 2750.800 |
| seedtopic | sender | contact_64 | 54 | 752 | 11 | 1 | 1 | 1 | 25.804 | 0 | 0.091 | 198.000 | 3016.400 |
| seedtopic | sender | depth | 50 | 728 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 146.000 | 2573.500 |
| seedtopic | sender | depth | 51 | 608 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 156.000 | 2788.100 |
| seedtopic | sender | depth | 52 | 712 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 248.000 | 4089.300 |
| seedtopic | sender | depth | 53 | 816 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 141.000 | 2524.900 |
| seedtopic | sender | depth | 54 | 752 | 2 | 2 | 0 | 0 | nan | 0 | 1.000 | 171.000 | 2922.800 |
| seedtopic | sender | expr | 50 | 728 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 199.000 | 3114.300 |
| seedtopic | sender | expr | 51 | 608 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 184.000 | 3049.300 |
| seedtopic | sender | expr | 52 | 712 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 205.000 | 3441.000 |
| seedtopic | sender | expr | 53 | 816 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 129.000 | 2346.500 |
| seedtopic | sender | expr | 54 | 752 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 122.000 | 2210.700 |
| seedtopic | sender | null | 50 | 728 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 148.000 | 2589.300 |
| seedtopic | sender | null | 51 | 608 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 220.000 | 3550.400 |
| seedtopic | sender | null | 52 | 712 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 129.000 | 2321.200 |
| seedtopic | sender | null | 53 | 816 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 177.000 | 2974.700 |
| seedtopic | sender | null | 54 | 752 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 127.000 | 2280.300 |
| seedtopic | sender | recvonly_16 | 50 | 728 | 0 | 0 | 0 | 0 | -0.058 | 0 | 0.000 | 136.000 | 2310.300 |
| seedtopic | sender | recvonly_16 | 51 | 608 | 0 | 0 | 0 | 0 | -0.119 | 0 | 0.000 | 175.000 | 2758.500 |
| seedtopic | sender | recvonly_16 | 52 | 712 | 0 | 0 | 0 | 0 | -0.215 | 0 | 0.000 | 218.000 | 3194.100 |
| seedtopic | sender | recvonly_16 | 53 | 816 | 0 | 0 | 0 | 0 | 0.601 | 0 | 0.000 | 215.000 | 3382.700 |
| seedtopic | sender | recvonly_16 | 54 | 752 | 0 | 0 | 0 | 0 | 0.377 | 0 | 0.000 | 124.000 | 1993.300 |
| seedtopic | sender | sendonly_16 | 50 | 728 | 8 | 8 | 0 | 1 | 11.150 | 0 | 1.000 | 130.000 | 1825.000 |
| seedtopic | sender | sendonly_16 | 51 | 608 | 8 | 8 | 0 | 1 | 16.041 | 0 | 1.000 | 157.000 | 2028.900 |
| seedtopic | sender | sendonly_16 | 52 | 712 | 6 | 6 | 0 | 1 | 12.092 | 0 | 1.000 | 176.000 | 2389.800 |
| seedtopic | sender | sendonly_16 | 53 | 816 | 7 | 7 | 0 | 1 | 12.766 | 0 | 1.000 | 184.000 | 2458.100 |
| seedtopic | sender | sendonly_16 | 54 | 752 | 9 | 9 | 0 | 1 | 16.272 | 0 | 1.000 | 151.000 | 2172.000 |
| seedtopic | v3 | comp | 50 | 760 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 152.000 | 2653.500 |
| seedtopic | v3 | comp | 51 | 632 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 185.000 | 3160.200 |
| seedtopic | v3 | comp | 52 | 736 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 185.000 | 3196.000 |
| seedtopic | v3 | comp | 53 | 824 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 176.000 | 2948.700 |
| seedtopic | v3 | comp | 54 | 776 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 233.000 | 3800.200 |
| seedtopic | v3 | contact_16 | 50 | 728 | 4 | 0 | 1 | 1 | 9.496 | 0 | 0.000 | 193.000 | 3056.500 |
| seedtopic | v3 | contact_16 | 51 | 608 | 6 | 1 | 1 | 1 | 10.584 | 0 | 0.167 | 128.000 | 2158.300 |
| seedtopic | v3 | contact_16 | 52 | 712 | 4 | 0 | 1 | 1 | 9.243 | 0 | 0.000 | 176.000 | 2810.800 |
| seedtopic | v3 | contact_16 | 53 | 816 | 4 | 0 | 1 | 1 | 12.107 | 0 | 0.000 | 163.000 | 2797.800 |
| seedtopic | v3 | contact_16 | 54 | 752 | 5 | 0 | 1 | 1 | 13.104 | 0 | 0.000 | 127.000 | 2123.300 |
| seedtopic | v3 | contact_4 | 50 | 728 | 0 | 0 | 0 | 0 | 2.625 | 0 | 0.000 | 122.000 | 2065.900 |
| seedtopic | v3 | contact_4 | 51 | 608 | 1 | 0 | 1 | 1 | 6.130 | 0 | 0.000 | 158.000 | 2592.700 |
| seedtopic | v3 | contact_4 | 52 | 712 | 0 | 0 | 0 | 0 | 3.914 | 0 | 0.000 | 176.000 | 2906.100 |
| seedtopic | v3 | contact_4 | 53 | 816 | 1 | 0 | 1 | 1 | 5.797 | 0 | 0.000 | 167.000 | 2812.800 |
| seedtopic | v3 | contact_4 | 54 | 752 | 1 | 0 | 1 | 1 | 8.999 | 0 | 0.000 | 171.000 | 2727.700 |
| seedtopic | v3 | contact_64 | 50 | 728 | 8 | 0 | 1 | 1 | 12.167 | 0 | 0.000 | 173.000 | 2804.600 |
| seedtopic | v3 | contact_64 | 51 | 608 | 8 | 0 | 1 | 1 | 13.693 | 0 | 0.000 | 138.000 | 2348.200 |
| seedtopic | v3 | contact_64 | 52 | 712 | 9 | 0 | 1 | 1 | 14.506 | 0 | 0.000 | 133.000 | 2233.400 |
| seedtopic | v3 | contact_64 | 53 | 816 | 7 | 1 | 1 | 1 | 12.303 | 0 | 0.143 | 161.000 | 2750.800 |
| seedtopic | v3 | contact_64 | 54 | 752 | 8 | 0 | 1 | 1 | 18.437 | 0 | 0.000 | 198.000 | 3016.400 |
| seedtopic | v3 | depth | 50 | 728 | 1 | 1 | 0 | 0 | nan | 0 | 1.000 | 146.000 | 2573.500 |
| seedtopic | v3 | depth | 51 | 608 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 156.000 | 2788.100 |
| seedtopic | v3 | depth | 52 | 712 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 248.000 | 4089.300 |
| seedtopic | v3 | depth | 53 | 816 | 1 | 1 | 0 | 0 | nan | 0 | 1.000 | 141.000 | 2524.900 |
| seedtopic | v3 | depth | 54 | 752 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 171.000 | 2922.800 |
| seedtopic | v3 | expr | 50 | 728 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 199.000 | 3114.300 |
| seedtopic | v3 | expr | 51 | 608 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 184.000 | 3049.300 |
| seedtopic | v3 | expr | 52 | 712 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 205.000 | 3441.000 |
| seedtopic | v3 | expr | 53 | 816 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 129.000 | 2346.500 |
| seedtopic | v3 | expr | 54 | 752 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 122.000 | 2210.700 |
| seedtopic | v3 | null | 50 | 728 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 148.000 | 2589.300 |
| seedtopic | v3 | null | 51 | 608 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 220.000 | 3550.400 |
| seedtopic | v3 | null | 52 | 712 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 129.000 | 2321.200 |
| seedtopic | v3 | null | 53 | 816 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 177.000 | 2974.700 |
| seedtopic | v3 | null | 54 | 752 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 127.000 | 2280.300 |
| seedtopic | v3 | recvonly_16 | 50 | 728 | 5 | 5 | 0 | 1 | 9.052 | 0 | 1.000 | 136.000 | 2310.300 |
| seedtopic | v3 | recvonly_16 | 51 | 608 | 3 | 3 | 0 | 1 | 13.219 | 0 | 1.000 | 175.000 | 2758.500 |
| seedtopic | v3 | recvonly_16 | 52 | 712 | 4 | 4 | 0 | 1 | 8.993 | 0 | 1.000 | 218.000 | 3194.100 |
| seedtopic | v3 | recvonly_16 | 53 | 816 | 4 | 4 | 0 | 1 | 11.095 | 0 | 1.000 | 215.000 | 3382.700 |
| seedtopic | v3 | recvonly_16 | 54 | 752 | 4 | 4 | 0 | 1 | 12.090 | 0 | 1.000 | 124.000 | 1993.300 |
| seedtopic | v3 | sendonly_16 | 50 | 728 | 0 | 0 | 0 | 0 | -2.337 | 0 | 0.000 | 130.000 | 1825.000 |
| seedtopic | v3 | sendonly_16 | 51 | 608 | 0 | 0 | 0 | 0 | 1.119 | 0 | 0.000 | 157.000 | 2028.900 |
| seedtopic | v3 | sendonly_16 | 52 | 712 | 0 | 0 | 0 | 0 | -1.722 | 0 | 0.000 | 176.000 | 2389.800 |
| seedtopic | v3 | sendonly_16 | 53 | 816 | 0 | 0 | 0 | 0 | 0.316 | 0 | 0.000 | 184.000 | 2458.100 |
| seedtopic | v3 | sendonly_16 | 54 | 752 | 0 | 0 | 0 | 0 | 0.212 | 2 | 0.000 | 151.000 | 2172.000 |