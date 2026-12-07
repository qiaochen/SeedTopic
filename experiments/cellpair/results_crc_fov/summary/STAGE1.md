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
- V1 expr: seeds with any call 1 of 5 (allowed <= 1) -> PASS
- V1 comp: seeds with any call 0 of 5 (allowed <= 1) -> PASS
- V1 depth: seeds with any call 0 of 5 (allowed <= 1) -> PASS
- V1 contact_4: mean FDP 0.0 over 5 seeds (<= 0.1) -> PASS
- V1 contact_16: mean FDP 0.0 over 5 seeds (<= 0.1) -> PASS
- V1 contact_64: mean FDP 0.0 over 5 seeds (<= 0.1) -> PASS
- V2 contact_16: contact cell called in 2 of 5 seeds (needed >= 3) -> FAIL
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
- usable on real data (V1-V4): no

### seedtopic, rule both: per scenario

| scenario | seeds | seeds_with_calls | mean_calls | mean_false | mean_fdp | seeds_contact_cell_called | mean_t_contact_cell | mean_tests | seeds_with_C_nc_call |
|---|---|---|---|---|---|---|---|---|---|
| null | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | nan | 339.200 | 0 |
| expr | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | nan | 339.200 | 0 |
| comp | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | nan | 331.200 | 0 |
| depth | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | nan | 339.200 | 0 |
| contact_4 | 5 | 5 | 1.000 | 0.000 | 0.000 | 5 | 5.617 | 339.200 | 0 |
| contact_16 | 5 | 5 | 3.400 | 0.000 | 0.000 | 5 | 11.382 | 339.200 | 0 |
| contact_64 | 5 | 5 | 5.800 | 0.000 | 0.000 | 5 | 16.053 | 339.200 | 0 |
| recvonly_16 | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0.521 | 339.200 | 0 |
| sendonly_16 | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0.484 | 339.200 | 0 |

### seedtopic, rule v3: per scenario

| scenario | seeds | seeds_with_calls | mean_calls | mean_false | mean_fdp | seeds_contact_cell_called | mean_t_contact_cell | mean_tests | seeds_with_C_nc_call |
|---|---|---|---|---|---|---|---|---|---|
| null | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | nan | 339.200 | 1 |
| expr | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | nan | 339.200 | 1 |
| comp | 5 | 1 | 0.200 | 0.200 | 0.200 | 0 | nan | 331.200 | 1 |
| depth | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | nan | 339.200 | 0 |
| contact_4 | 5 | 5 | 1.600 | 0.000 | 0.000 | 5 | 5.799 | 339.200 | 1 |
| contact_16 | 5 | 5 | 7.800 | 0.400 | 0.080 | 5 | 11.382 | 339.200 | 1 |
| contact_64 | 5 | 5 | 10.400 | 0.400 | 0.034 | 5 | 16.053 | 339.200 | 0 |
| recvonly_16 | 5 | 5 | 6.400 | 6.400 | 1.000 | 5 | 12.677 | 339.200 | 1 |
| sendonly_16 | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0.230 | 339.200 | 2 |

### seedtopic, rule sender: per scenario

| scenario | seeds | seeds_with_calls | mean_calls | mean_false | mean_fdp | seeds_contact_cell_called | mean_t_contact_cell | mean_tests | seeds_with_C_nc_call |
|---|---|---|---|---|---|---|---|---|---|
| null | 5 | 1 | 0.200 | 0.200 | 0.200 | 0 | nan | 339.200 | 1 |
| expr | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | nan | 339.200 | 0 |
| comp | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | nan | 331.200 | 0 |
| depth | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | nan | 339.200 | 0 |
| contact_4 | 5 | 5 | 1.400 | 0.000 | 0.000 | 5 | 6.804 | 339.200 | 0 |
| contact_16 | 5 | 5 | 8.800 | 1.200 | 0.149 | 5 | 16.625 | 339.200 | 1 |
| contact_64 | 5 | 5 | 15.400 | 0.600 | 0.029 | 5 | 24.571 | 339.200 | 0 |
| recvonly_16 | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0.276 | 339.200 | 1 |
| sendonly_16 | 5 | 5 | 8.600 | 8.600 | 1.000 | 5 | 17.961 | 339.200 | 0 |

### model_free, rule both: per scenario

| scenario | seeds | seeds_with_calls | mean_calls | mean_false | mean_fdp | seeds_contact_cell_called | mean_t_contact_cell | mean_tests | seeds_with_C_nc_call |
|---|---|---|---|---|---|---|---|---|---|
| null | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | nan | 339.200 | 0 |
| expr | 5 | 1 | 0.200 | 0.200 | 0.200 | 0 | nan | 339.200 | 0 |
| comp | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | nan | 331.200 | 0 |
| depth | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | nan | 339.200 | 0 |
| contact_4 | 5 | 1 | 0.200 | 0.000 | 0.000 | 1 | 2.208 | 339.200 | 0 |
| contact_16 | 5 | 2 | 0.400 | 0.000 | 0.000 | 2 | 4.653 | 339.200 | 0 |
| contact_64 | 5 | 5 | 1.200 | 0.000 | 0.000 | 5 | 6.103 | 339.200 | 0 |
| recvonly_16 | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0.460 | 339.200 | 0 |
| sendonly_16 | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0.013 | 339.200 | 0 |

### model_free, rule v3: per scenario

| scenario | seeds | seeds_with_calls | mean_calls | mean_false | mean_fdp | seeds_contact_cell_called | mean_t_contact_cell | mean_tests | seeds_with_C_nc_call |
|---|---|---|---|---|---|---|---|---|---|
| null | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | nan | 339.200 | 0 |
| expr | 5 | 2 | 0.400 | 0.400 | 0.400 | 0 | nan | 339.200 | 0 |
| comp | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | nan | 331.200 | 0 |
| depth | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | nan | 339.200 | 0 |
| contact_4 | 5 | 1 | 0.200 | 0.000 | 0.000 | 1 | 2.519 | 339.200 | 0 |
| contact_16 | 5 | 2 | 0.400 | 0.000 | 0.000 | 2 | 4.859 | 339.200 | 0 |
| contact_64 | 5 | 5 | 2.600 | 0.200 | 0.067 | 5 | 6.103 | 339.200 | 0 |
| recvonly_16 | 5 | 4 | 0.800 | 0.800 | 0.800 | 4 | 5.145 | 339.200 | 0 |
| sendonly_16 | 5 | 1 | 0.200 | 0.200 | 0.200 | 0 | -1.032 | 339.200 | 0 |

### model_free, rule sender: per scenario

| scenario | seeds | seeds_with_calls | mean_calls | mean_false | mean_fdp | seeds_contact_cell_called | mean_t_contact_cell | mean_tests | seeds_with_C_nc_call |
|---|---|---|---|---|---|---|---|---|---|
| null | 5 | 1 | 0.200 | 0.200 | 0.200 | 0 | nan | 339.200 | 0 |
| expr | 5 | 1 | 0.200 | 0.200 | 0.200 | 0 | nan | 339.200 | 1 |
| comp | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | nan | 331.200 | 0 |
| depth | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | nan | 339.200 | 0 |
| contact_4 | 5 | 2 | 0.400 | 0.200 | 0.200 | 1 | 2.805 | 339.200 | 0 |
| contact_16 | 5 | 4 | 1.200 | 0.200 | 0.100 | 4 | 7.385 | 339.200 | 0 |
| contact_64 | 5 | 5 | 4.800 | 0.200 | 0.033 | 5 | 7.828 | 339.200 | 0 |
| recvonly_16 | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0.234 | 339.200 | 0 |
| sendonly_16 | 5 | 4 | 1.400 | 1.400 | 0.800 | 4 | 5.210 | 339.200 | 0 |

## Per run

| estimator | rule | scenario | seed | n_tests | n_calls | n_false | true_called | contact_cell_called | t_contact_cell | C_nc_calls | fdp | epochs_run | runtime_s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| model_free | both | comp | 80 | 344 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 19.000 |
| model_free | both | comp | 81 | 320 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 19.600 |
| model_free | both | comp | 82 | 384 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 20.200 |
| model_free | both | comp | 83 | 272 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 19.300 |
| model_free | both | comp | 84 | 336 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 19.500 |
| model_free | both | contact_16 | 80 | 368 | 0 | 0 | 0 | 0 | 2.859 | 0 | 0.000 | nan | 19.300 |
| model_free | both | contact_16 | 81 | 320 | 1 | 0 | 1 | 1 | 4.543 | 0 | 0.000 | nan | 18.700 |
| model_free | both | contact_16 | 82 | 384 | 0 | 0 | 0 | 0 | 3.766 | 0 | 0.000 | nan | 22.800 |
| model_free | both | contact_16 | 83 | 272 | 0 | 0 | 0 | 0 | 3.710 | 0 | 0.000 | nan | 18.300 |
| model_free | both | contact_16 | 84 | 352 | 1 | 0 | 1 | 1 | 8.388 | 0 | 0.000 | nan | 18.700 |
| model_free | both | contact_4 | 80 | 368 | 0 | 0 | 0 | 0 | 2.416 | 0 | 0.000 | nan | 19.400 |
| model_free | both | contact_4 | 81 | 320 | 1 | 0 | 1 | 1 | 4.374 | 0 | 0.000 | nan | 19.900 |
| model_free | both | contact_4 | 82 | 384 | 0 | 0 | 0 | 0 | 0.983 | 0 | 0.000 | nan | 18.600 |
| model_free | both | contact_4 | 83 | 272 | 0 | 0 | 0 | 0 | 1.578 | 0 | 0.000 | nan | 18.800 |
| model_free | both | contact_4 | 84 | 352 | 0 | 0 | 0 | 0 | 1.689 | 0 | 0.000 | nan | 18.700 |
| model_free | both | contact_64 | 80 | 368 | 1 | 0 | 1 | 1 | 6.735 | 0 | 0.000 | nan | 19.300 |
| model_free | both | contact_64 | 81 | 320 | 1 | 0 | 1 | 1 | 5.818 | 0 | 0.000 | nan | 19.700 |
| model_free | both | contact_64 | 82 | 384 | 1 | 0 | 1 | 1 | 5.066 | 0 | 0.000 | nan | 16.200 |
| model_free | both | contact_64 | 83 | 272 | 2 | 0 | 1 | 1 | 5.617 | 0 | 0.000 | nan | 18.100 |
| model_free | both | contact_64 | 84 | 352 | 1 | 0 | 1 | 1 | 7.280 | 0 | 0.000 | nan | 19.200 |
| model_free | both | depth | 80 | 368 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 19.000 |
| model_free | both | depth | 81 | 320 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 19.800 |
| model_free | both | depth | 82 | 384 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 21.200 |
| model_free | both | depth | 83 | 272 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 19.000 |
| model_free | both | depth | 84 | 352 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 17.300 |
| model_free | both | expr | 80 | 368 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 19.500 |
| model_free | both | expr | 81 | 320 | 1 | 1 | 0 | 0 | nan | 0 | 1.000 | nan | 19.100 |
| model_free | both | expr | 82 | 384 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 18.800 |
| model_free | both | expr | 83 | 272 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 19.700 |
| model_free | both | expr | 84 | 352 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 19.300 |
| model_free | both | null | 80 | 368 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 20.100 |
| model_free | both | null | 81 | 320 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 19.100 |
| model_free | both | null | 82 | 384 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 19.400 |
| model_free | both | null | 83 | 272 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 19.400 |
| model_free | both | null | 84 | 352 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 19.700 |
| model_free | both | recvonly_16 | 80 | 368 | 0 | 0 | 0 | 0 | 0.651 | 0 | 0.000 | nan | 19.300 |
| model_free | both | recvonly_16 | 81 | 320 | 0 | 0 | 0 | 0 | 0.000 | 0 | 0.000 | nan | 17.400 |
| model_free | both | recvonly_16 | 82 | 384 | 0 | 0 | 0 | 0 | 0.000 | 0 | 0.000 | nan | 19.000 |
| model_free | both | recvonly_16 | 83 | 272 | 0 | 0 | 0 | 0 | 0.781 | 0 | 0.000 | nan | 19.000 |
| model_free | both | recvonly_16 | 84 | 352 | 0 | 0 | 0 | 0 | 0.869 | 0 | 0.000 | nan | 19.000 |
| model_free | both | sendonly_16 | 80 | 368 | 0 | 0 | 0 | 0 | 0.000 | 0 | 0.000 | nan | 18.400 |
| model_free | both | sendonly_16 | 81 | 320 | 0 | 0 | 0 | 0 | 0.000 | 0 | 0.000 | nan | 16.700 |
| model_free | both | sendonly_16 | 82 | 384 | 0 | 0 | 0 | 0 | 0.000 | 0 | 0.000 | nan | 18.400 |
| model_free | both | sendonly_16 | 83 | 272 | 0 | 0 | 0 | 0 | 0.000 | 0 | 0.000 | nan | 19.200 |
| model_free | both | sendonly_16 | 84 | 352 | 0 | 0 | 0 | 0 | 0.065 | 0 | 0.000 | nan | 18.900 |
| model_free | sender | comp | 80 | 344 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 19.000 |
| model_free | sender | comp | 81 | 320 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 19.600 |
| model_free | sender | comp | 82 | 384 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 20.200 |
| model_free | sender | comp | 83 | 272 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 19.300 |
| model_free | sender | comp | 84 | 336 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 19.500 |
| model_free | sender | contact_16 | 80 | 368 | 0 | 0 | 0 | 0 | 2.859 | 0 | 0.000 | nan | 19.300 |
| model_free | sender | contact_16 | 81 | 320 | 2 | 0 | 1 | 1 | 7.114 | 0 | 0.000 | nan | 18.700 |
| model_free | sender | contact_16 | 82 | 384 | 2 | 1 | 1 | 1 | 8.014 | 0 | 0.500 | nan | 22.800 |
| model_free | sender | contact_16 | 83 | 272 | 1 | 0 | 1 | 1 | 10.100 | 0 | 0.000 | nan | 18.300 |
| model_free | sender | contact_16 | 84 | 352 | 1 | 0 | 1 | 1 | 8.837 | 0 | 0.000 | nan | 18.700 |
| model_free | sender | contact_4 | 80 | 368 | 0 | 0 | 0 | 0 | 3.353 | 0 | 0.000 | nan | 19.400 |
| model_free | sender | contact_4 | 81 | 320 | 1 | 0 | 1 | 1 | 5.010 | 0 | 0.000 | nan | 19.900 |
| model_free | sender | contact_4 | 82 | 384 | 1 | 1 | 0 | 0 | 2.022 | 0 | 1.000 | nan | 18.600 |
| model_free | sender | contact_4 | 83 | 272 | 0 | 0 | 0 | 0 | 1.953 | 0 | 0.000 | nan | 18.800 |
| model_free | sender | contact_4 | 84 | 352 | 0 | 0 | 0 | 0 | 1.689 | 0 | 0.000 | nan | 18.700 |
| model_free | sender | contact_64 | 80 | 368 | 6 | 0 | 1 | 1 | 7.171 | 0 | 0.000 | nan | 19.300 |
| model_free | sender | contact_64 | 81 | 320 | 4 | 0 | 1 | 1 | 6.706 | 0 | 0.000 | nan | 19.700 |
| model_free | sender | contact_64 | 82 | 384 | 6 | 1 | 1 | 1 | 9.144 | 0 | 0.167 | nan | 16.200 |
| model_free | sender | contact_64 | 83 | 272 | 5 | 0 | 1 | 1 | 5.999 | 0 | 0.000 | nan | 18.100 |
| model_free | sender | contact_64 | 84 | 352 | 3 | 0 | 1 | 1 | 10.118 | 0 | 0.000 | nan | 19.200 |
| model_free | sender | depth | 80 | 368 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 19.000 |
| model_free | sender | depth | 81 | 320 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 19.800 |
| model_free | sender | depth | 82 | 384 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 21.200 |
| model_free | sender | depth | 83 | 272 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 19.000 |
| model_free | sender | depth | 84 | 352 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 17.300 |
| model_free | sender | expr | 80 | 368 | 0 | 0 | 0 | 0 | nan | 3 | 0.000 | nan | 19.500 |
| model_free | sender | expr | 81 | 320 | 1 | 1 | 0 | 0 | nan | 0 | 1.000 | nan | 19.100 |
| model_free | sender | expr | 82 | 384 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 18.800 |
| model_free | sender | expr | 83 | 272 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 19.700 |
| model_free | sender | expr | 84 | 352 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 19.300 |
| model_free | sender | null | 80 | 368 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 20.100 |
| model_free | sender | null | 81 | 320 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 19.100 |
| model_free | sender | null | 82 | 384 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 19.400 |
| model_free | sender | null | 83 | 272 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 19.400 |
| model_free | sender | null | 84 | 352 | 1 | 1 | 0 | 0 | nan | 0 | 1.000 | nan | 19.700 |
| model_free | sender | recvonly_16 | 80 | 368 | 0 | 0 | 0 | 0 | 0.651 | 0 | 0.000 | nan | 19.300 |
| model_free | sender | recvonly_16 | 81 | 320 | 0 | 0 | 0 | 0 | -0.739 | 0 | 0.000 | nan | 17.400 |
| model_free | sender | recvonly_16 | 82 | 384 | 0 | 0 | 0 | 0 | -0.392 | 0 | 0.000 | nan | 19.000 |
| model_free | sender | recvonly_16 | 83 | 272 | 0 | 0 | 0 | 0 | 0.781 | 0 | 0.000 | nan | 19.000 |
| model_free | sender | recvonly_16 | 84 | 352 | 0 | 0 | 0 | 0 | 0.869 | 0 | 0.000 | nan | 19.000 |
| model_free | sender | sendonly_16 | 80 | 368 | 2 | 2 | 0 | 1 | 4.206 | 0 | 1.000 | nan | 18.400 |
| model_free | sender | sendonly_16 | 81 | 320 | 3 | 3 | 0 | 1 | 6.738 | 0 | 1.000 | nan | 16.700 |
| model_free | sender | sendonly_16 | 82 | 384 | 1 | 1 | 0 | 1 | 5.257 | 0 | 1.000 | nan | 18.400 |
| model_free | sender | sendonly_16 | 83 | 272 | 0 | 0 | 0 | 0 | 1.799 | 0 | 0.000 | nan | 19.200 |
| model_free | sender | sendonly_16 | 84 | 352 | 1 | 1 | 0 | 1 | 8.051 | 0 | 1.000 | nan | 18.900 |
| model_free | v3 | comp | 80 | 344 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 19.000 |
| model_free | v3 | comp | 81 | 320 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 19.600 |
| model_free | v3 | comp | 82 | 384 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 20.200 |
| model_free | v3 | comp | 83 | 272 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 19.300 |
| model_free | v3 | comp | 84 | 336 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 19.500 |
| model_free | v3 | contact_16 | 80 | 368 | 0 | 0 | 0 | 0 | 3.886 | 0 | 0.000 | nan | 19.300 |
| model_free | v3 | contact_16 | 81 | 320 | 1 | 0 | 1 | 1 | 4.543 | 0 | 0.000 | nan | 18.700 |
| model_free | v3 | contact_16 | 82 | 384 | 0 | 0 | 0 | 0 | 3.766 | 0 | 0.000 | nan | 22.800 |
| model_free | v3 | contact_16 | 83 | 272 | 0 | 0 | 0 | 0 | 3.710 | 0 | 0.000 | nan | 18.300 |
| model_free | v3 | contact_16 | 84 | 352 | 1 | 0 | 1 | 1 | 8.388 | 0 | 0.000 | nan | 18.700 |
| model_free | v3 | contact_4 | 80 | 368 | 0 | 0 | 0 | 0 | 2.416 | 0 | 0.000 | nan | 19.400 |
| model_free | v3 | contact_4 | 81 | 320 | 1 | 0 | 1 | 1 | 4.374 | 0 | 0.000 | nan | 19.900 |
| model_free | v3 | contact_4 | 82 | 384 | 0 | 0 | 0 | 0 | 0.983 | 0 | 0.000 | nan | 18.600 |
| model_free | v3 | contact_4 | 83 | 272 | 0 | 0 | 0 | 0 | 1.578 | 0 | 0.000 | nan | 18.800 |
| model_free | v3 | contact_4 | 84 | 352 | 0 | 0 | 0 | 0 | 3.245 | 0 | 0.000 | nan | 18.700 |
| model_free | v3 | contact_64 | 80 | 368 | 3 | 0 | 1 | 1 | 6.735 | 0 | 0.000 | nan | 19.300 |
| model_free | v3 | contact_64 | 81 | 320 | 3 | 1 | 1 | 1 | 5.818 | 0 | 0.333 | nan | 19.700 |
| model_free | v3 | contact_64 | 82 | 384 | 2 | 0 | 1 | 1 | 5.066 | 0 | 0.000 | nan | 16.200 |
| model_free | v3 | contact_64 | 83 | 272 | 4 | 0 | 1 | 1 | 5.617 | 0 | 0.000 | nan | 18.100 |
| model_free | v3 | contact_64 | 84 | 352 | 1 | 0 | 1 | 1 | 7.280 | 0 | 0.000 | nan | 19.200 |
| model_free | v3 | depth | 80 | 368 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 19.000 |
| model_free | v3 | depth | 81 | 320 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 19.800 |
| model_free | v3 | depth | 82 | 384 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 21.200 |
| model_free | v3 | depth | 83 | 272 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 19.000 |
| model_free | v3 | depth | 84 | 352 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 17.300 |
| model_free | v3 | expr | 80 | 368 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 19.500 |
| model_free | v3 | expr | 81 | 320 | 1 | 1 | 0 | 0 | nan | 0 | 1.000 | nan | 19.100 |
| model_free | v3 | expr | 82 | 384 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 18.800 |
| model_free | v3 | expr | 83 | 272 | 1 | 1 | 0 | 0 | nan | 0 | 1.000 | nan | 19.700 |
| model_free | v3 | expr | 84 | 352 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 19.300 |
| model_free | v3 | null | 80 | 368 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 20.100 |
| model_free | v3 | null | 81 | 320 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 19.100 |
| model_free | v3 | null | 82 | 384 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 19.400 |
| model_free | v3 | null | 83 | 272 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 19.400 |
| model_free | v3 | null | 84 | 352 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 19.700 |
| model_free | v3 | recvonly_16 | 80 | 368 | 1 | 1 | 0 | 1 | 6.295 | 0 | 1.000 | nan | 19.300 |
| model_free | v3 | recvonly_16 | 81 | 320 | 0 | 0 | 0 | 0 | 2.822 | 0 | 0.000 | nan | 17.400 |
| model_free | v3 | recvonly_16 | 82 | 384 | 1 | 1 | 0 | 1 | 5.863 | 0 | 1.000 | nan | 19.000 |
| model_free | v3 | recvonly_16 | 83 | 272 | 1 | 1 | 0 | 1 | 4.106 | 0 | 1.000 | nan | 19.000 |
| model_free | v3 | recvonly_16 | 84 | 352 | 1 | 1 | 0 | 1 | 6.637 | 0 | 1.000 | nan | 19.000 |
| model_free | v3 | sendonly_16 | 80 | 368 | 0 | 0 | 0 | 0 | -1.616 | 0 | 0.000 | nan | 18.400 |
| model_free | v3 | sendonly_16 | 81 | 320 | 1 | 1 | 0 | 0 | -0.306 | 0 | 1.000 | nan | 16.700 |
| model_free | v3 | sendonly_16 | 82 | 384 | 0 | 0 | 0 | 0 | -1.665 | 0 | 0.000 | nan | 18.400 |
| model_free | v3 | sendonly_16 | 83 | 272 | 0 | 0 | 0 | 0 | -1.638 | 0 | 0.000 | nan | 19.200 |
| model_free | v3 | sendonly_16 | 84 | 352 | 0 | 0 | 0 | 0 | 0.065 | 0 | 0.000 | nan | 18.900 |
| seedtopic | both | comp | 80 | 344 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 131.000 | 2978.600 |
| seedtopic | both | comp | 81 | 320 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 130.000 | 2913.800 |
| seedtopic | both | comp | 82 | 384 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 144.000 | 3270.000 |
| seedtopic | both | comp | 83 | 272 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 169.000 | 3856.500 |
| seedtopic | both | comp | 84 | 336 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 144.000 | 3255.100 |
| seedtopic | both | contact_16 | 80 | 368 | 3 | 0 | 1 | 1 | 13.668 | 0 | 0.000 | 138.000 | 3165.600 |
| seedtopic | both | contact_16 | 81 | 320 | 4 | 0 | 1 | 1 | 10.303 | 0 | 0.000 | 127.000 | 2923.100 |
| seedtopic | both | contact_16 | 82 | 384 | 2 | 0 | 1 | 1 | 9.024 | 0 | 0.000 | 131.000 | 3081.800 |
| seedtopic | both | contact_16 | 83 | 272 | 2 | 0 | 1 | 1 | 11.054 | 0 | 0.000 | 201.000 | 4551.100 |
| seedtopic | both | contact_16 | 84 | 352 | 6 | 0 | 1 | 1 | 12.861 | 0 | 0.000 | 175.000 | 3768.200 |
| seedtopic | both | contact_4 | 80 | 368 | 1 | 0 | 1 | 1 | 7.368 | 0 | 0.000 | 162.000 | 3655.400 |
| seedtopic | both | contact_4 | 81 | 320 | 1 | 0 | 1 | 1 | 5.264 | 0 | 0.000 | 146.000 | 3287.700 |
| seedtopic | both | contact_4 | 82 | 384 | 1 | 0 | 1 | 1 | 4.520 | 0 | 0.000 | 193.000 | 4104.700 |
| seedtopic | both | contact_4 | 83 | 272 | 1 | 0 | 1 | 1 | 5.022 | 0 | 0.000 | 218.000 | 4825.300 |
| seedtopic | both | contact_4 | 84 | 352 | 1 | 0 | 1 | 1 | 5.912 | 0 | 0.000 | 137.000 | 3144.200 |
| seedtopic | both | contact_64 | 80 | 368 | 6 | 0 | 1 | 1 | 15.679 | 0 | 0.000 | 218.000 | 3113.500 |
| seedtopic | both | contact_64 | 81 | 320 | 6 | 0 | 1 | 1 | 16.718 | 0 | 0.000 | 149.000 | 2228.100 |
| seedtopic | both | contact_64 | 82 | 384 | 5 | 0 | 1 | 1 | 18.362 | 0 | 0.000 | 146.000 | 2137.300 |
| seedtopic | both | contact_64 | 83 | 272 | 5 | 0 | 1 | 1 | 12.804 | 0 | 0.000 | 201.000 | 2882.700 |
| seedtopic | both | contact_64 | 84 | 352 | 7 | 0 | 1 | 1 | 16.700 | 0 | 0.000 | 146.000 | 2102.600 |
| seedtopic | both | depth | 80 | 368 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 175.000 | 3907.300 |
| seedtopic | both | depth | 81 | 320 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 163.000 | 3550.500 |
| seedtopic | both | depth | 82 | 384 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 147.000 | 3327.100 |
| seedtopic | both | depth | 83 | 272 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 201.000 | 4554.500 |
| seedtopic | both | depth | 84 | 352 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 136.000 | 3148.000 |
| seedtopic | both | expr | 80 | 368 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 204.000 | 4308.200 |
| seedtopic | both | expr | 81 | 320 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 123.000 | 2747.700 |
| seedtopic | both | expr | 82 | 384 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 183.000 | 3896.900 |
| seedtopic | both | expr | 83 | 272 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 201.000 | 4484.300 |
| seedtopic | both | expr | 84 | 352 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 134.000 | 3063.100 |
| seedtopic | both | null | 80 | 368 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 139.000 | 3068.800 |
| seedtopic | both | null | 81 | 320 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 157.000 | 3360.200 |
| seedtopic | both | null | 82 | 384 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 148.000 | 3256.200 |
| seedtopic | both | null | 83 | 272 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 197.000 | 4327.800 |
| seedtopic | both | null | 84 | 352 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 178.000 | 3762.300 |
| seedtopic | both | recvonly_16 | 80 | 368 | 0 | 0 | 0 | 0 | 1.249 | 0 | 0.000 | 155.000 | 2419.700 |
| seedtopic | both | recvonly_16 | 81 | 320 | 0 | 0 | 0 | 0 | 0.000 | 0 | 0.000 | 191.000 | 2586.500 |
| seedtopic | both | recvonly_16 | 82 | 384 | 0 | 0 | 0 | 0 | 0.089 | 0 | 0.000 | 193.000 | 2636.100 |
| seedtopic | both | recvonly_16 | 83 | 272 | 0 | 0 | 0 | 0 | 1.160 | 0 | 0.000 | 176.000 | 2403.700 |
| seedtopic | both | recvonly_16 | 84 | 352 | 0 | 0 | 0 | 0 | 0.106 | 0 | 0.000 | 232.000 | 2961.800 |
| seedtopic | both | sendonly_16 | 80 | 368 | 0 | 0 | 0 | 0 | 0.797 | 0 | 0.000 | 144.000 | 2146.800 |
| seedtopic | both | sendonly_16 | 81 | 320 | 0 | 0 | 0 | 0 | 0.810 | 0 | 0.000 | 130.000 | 1780.700 |
| seedtopic | both | sendonly_16 | 82 | 384 | 0 | 0 | 0 | 0 | 0.000 | 0 | 0.000 | 166.000 | 2320.200 |
| seedtopic | both | sendonly_16 | 83 | 272 | 0 | 0 | 0 | 0 | 0.000 | 0 | 0.000 | 201.000 | 2629.800 |
| seedtopic | both | sendonly_16 | 84 | 352 | 0 | 0 | 0 | 0 | 0.810 | 0 | 0.000 | 192.000 | 2499.300 |
| seedtopic | sender | comp | 80 | 344 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 131.000 | 2978.600 |
| seedtopic | sender | comp | 81 | 320 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 130.000 | 2913.800 |
| seedtopic | sender | comp | 82 | 384 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 144.000 | 3270.000 |
| seedtopic | sender | comp | 83 | 272 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 169.000 | 3856.500 |
| seedtopic | sender | comp | 84 | 336 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 144.000 | 3255.100 |
| seedtopic | sender | contact_16 | 80 | 368 | 8 | 1 | 1 | 1 | 13.739 | 0 | 0.125 | 138.000 | 3165.600 |
| seedtopic | sender | contact_16 | 81 | 320 | 11 | 0 | 1 | 1 | 19.340 | 1 | 0.000 | 127.000 | 2923.100 |
| seedtopic | sender | contact_16 | 82 | 384 | 6 | 1 | 1 | 1 | 19.610 | 0 | 0.167 | 131.000 | 3081.800 |
| seedtopic | sender | contact_16 | 83 | 272 | 7 | 2 | 1 | 1 | 12.808 | 0 | 0.286 | 201.000 | 4551.100 |
| seedtopic | sender | contact_16 | 84 | 352 | 12 | 2 | 1 | 1 | 17.630 | 0 | 0.167 | 175.000 | 3768.200 |
| seedtopic | sender | contact_4 | 80 | 368 | 1 | 0 | 1 | 1 | 7.368 | 0 | 0.000 | 162.000 | 3655.400 |
| seedtopic | sender | contact_4 | 81 | 320 | 2 | 0 | 1 | 1 | 6.503 | 0 | 0.000 | 146.000 | 3287.700 |
| seedtopic | sender | contact_4 | 82 | 384 | 1 | 0 | 1 | 1 | 7.283 | 0 | 0.000 | 193.000 | 4104.700 |
| seedtopic | sender | contact_4 | 83 | 272 | 1 | 0 | 1 | 1 | 6.863 | 0 | 0.000 | 218.000 | 4825.300 |
| seedtopic | sender | contact_4 | 84 | 352 | 2 | 0 | 1 | 1 | 6.003 | 0 | 0.000 | 137.000 | 3144.200 |
| seedtopic | sender | contact_64 | 80 | 368 | 15 | 0 | 1 | 1 | 25.749 | 0 | 0.000 | 218.000 | 3113.500 |
| seedtopic | sender | contact_64 | 81 | 320 | 16 | 1 | 1 | 1 | 29.721 | 0 | 0.062 | 149.000 | 2228.100 |
| seedtopic | sender | contact_64 | 82 | 384 | 12 | 0 | 1 | 1 | 25.813 | 0 | 0.000 | 146.000 | 2137.300 |
| seedtopic | sender | contact_64 | 83 | 272 | 9 | 0 | 1 | 1 | 20.429 | 0 | 0.000 | 201.000 | 2882.700 |
| seedtopic | sender | contact_64 | 84 | 352 | 25 | 2 | 1 | 1 | 21.140 | 0 | 0.080 | 146.000 | 2102.600 |
| seedtopic | sender | depth | 80 | 368 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 175.000 | 3907.300 |
| seedtopic | sender | depth | 81 | 320 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 163.000 | 3550.500 |
| seedtopic | sender | depth | 82 | 384 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 147.000 | 3327.100 |
| seedtopic | sender | depth | 83 | 272 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 201.000 | 4554.500 |
| seedtopic | sender | depth | 84 | 352 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 136.000 | 3148.000 |
| seedtopic | sender | expr | 80 | 368 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 204.000 | 4308.200 |
| seedtopic | sender | expr | 81 | 320 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 123.000 | 2747.700 |
| seedtopic | sender | expr | 82 | 384 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 183.000 | 3896.900 |
| seedtopic | sender | expr | 83 | 272 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 201.000 | 4484.300 |
| seedtopic | sender | expr | 84 | 352 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 134.000 | 3063.100 |
| seedtopic | sender | null | 80 | 368 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 139.000 | 3068.800 |
| seedtopic | sender | null | 81 | 320 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 157.000 | 3360.200 |
| seedtopic | sender | null | 82 | 384 | 1 | 1 | 0 | 0 | nan | 1 | 1.000 | 148.000 | 3256.200 |
| seedtopic | sender | null | 83 | 272 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 197.000 | 4327.800 |
| seedtopic | sender | null | 84 | 352 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 178.000 | 3762.300 |
| seedtopic | sender | recvonly_16 | 80 | 368 | 0 | 0 | 0 | 0 | 1.249 | 0 | 0.000 | 155.000 | 2419.700 |
| seedtopic | sender | recvonly_16 | 81 | 320 | 0 | 0 | 0 | 0 | -1.224 | 0 | 0.000 | 191.000 | 2586.500 |
| seedtopic | sender | recvonly_16 | 82 | 384 | 0 | 0 | 0 | 0 | 0.089 | 1 | 0.000 | 193.000 | 2636.100 |
| seedtopic | sender | recvonly_16 | 83 | 272 | 0 | 0 | 0 | 0 | 1.160 | 0 | 0.000 | 176.000 | 2403.700 |
| seedtopic | sender | recvonly_16 | 84 | 352 | 0 | 0 | 0 | 0 | 0.106 | 0 | 0.000 | 232.000 | 2961.800 |
| seedtopic | sender | sendonly_16 | 80 | 368 | 8 | 8 | 0 | 1 | 16.010 | 0 | 1.000 | 144.000 | 2146.800 |
| seedtopic | sender | sendonly_16 | 81 | 320 | 12 | 12 | 0 | 1 | 20.168 | 0 | 1.000 | 130.000 | 1780.700 |
| seedtopic | sender | sendonly_16 | 82 | 384 | 6 | 6 | 0 | 1 | 20.446 | 0 | 1.000 | 166.000 | 2320.200 |
| seedtopic | sender | sendonly_16 | 83 | 272 | 4 | 4 | 0 | 1 | 15.060 | 0 | 1.000 | 201.000 | 2629.800 |
| seedtopic | sender | sendonly_16 | 84 | 352 | 13 | 13 | 0 | 1 | 18.120 | 0 | 1.000 | 192.000 | 2499.300 |
| seedtopic | v3 | comp | 80 | 344 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 131.000 | 2978.600 |
| seedtopic | v3 | comp | 81 | 320 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 130.000 | 2913.800 |
| seedtopic | v3 | comp | 82 | 384 | 1 | 1 | 0 | 0 | nan | 0 | 1.000 | 144.000 | 3270.000 |
| seedtopic | v3 | comp | 83 | 272 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 169.000 | 3856.500 |
| seedtopic | v3 | comp | 84 | 336 | 0 | 0 | 0 | 0 | nan | 2 | 0.000 | 144.000 | 3255.100 |
| seedtopic | v3 | contact_16 | 80 | 368 | 7 | 0 | 1 | 1 | 13.668 | 0 | 0.000 | 138.000 | 3165.600 |
| seedtopic | v3 | contact_16 | 81 | 320 | 8 | 0 | 1 | 1 | 10.303 | 0 | 0.000 | 127.000 | 2923.100 |
| seedtopic | v3 | contact_16 | 82 | 384 | 5 | 2 | 1 | 1 | 9.024 | 0 | 0.400 | 131.000 | 3081.800 |
| seedtopic | v3 | contact_16 | 83 | 272 | 11 | 0 | 1 | 1 | 11.054 | 0 | 0.000 | 201.000 | 4551.100 |
| seedtopic | v3 | contact_16 | 84 | 352 | 8 | 0 | 1 | 1 | 12.861 | 1 | 0.000 | 175.000 | 3768.200 |
| seedtopic | v3 | contact_4 | 80 | 368 | 1 | 0 | 1 | 1 | 8.275 | 1 | 0.000 | 162.000 | 3655.400 |
| seedtopic | v3 | contact_4 | 81 | 320 | 3 | 0 | 1 | 1 | 5.264 | 0 | 0.000 | 146.000 | 3287.700 |
| seedtopic | v3 | contact_4 | 82 | 384 | 1 | 0 | 1 | 1 | 4.520 | 0 | 0.000 | 193.000 | 4104.700 |
| seedtopic | v3 | contact_4 | 83 | 272 | 1 | 0 | 1 | 1 | 5.022 | 0 | 0.000 | 218.000 | 4825.300 |
| seedtopic | v3 | contact_4 | 84 | 352 | 2 | 0 | 1 | 1 | 5.912 | 0 | 0.000 | 137.000 | 3144.200 |
| seedtopic | v3 | contact_64 | 80 | 368 | 13 | 1 | 1 | 1 | 15.679 | 0 | 0.077 | 218.000 | 3113.500 |
| seedtopic | v3 | contact_64 | 81 | 320 | 9 | 0 | 1 | 1 | 16.718 | 0 | 0.000 | 149.000 | 2228.100 |
| seedtopic | v3 | contact_64 | 82 | 384 | 8 | 0 | 1 | 1 | 18.362 | 0 | 0.000 | 146.000 | 2137.300 |
| seedtopic | v3 | contact_64 | 83 | 272 | 11 | 1 | 1 | 1 | 12.804 | 0 | 0.091 | 201.000 | 2882.700 |
| seedtopic | v3 | contact_64 | 84 | 352 | 11 | 0 | 1 | 1 | 16.700 | 0 | 0.000 | 146.000 | 2102.600 |
| seedtopic | v3 | depth | 80 | 368 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 175.000 | 3907.300 |
| seedtopic | v3 | depth | 81 | 320 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 163.000 | 3550.500 |
| seedtopic | v3 | depth | 82 | 384 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 147.000 | 3327.100 |
| seedtopic | v3 | depth | 83 | 272 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 201.000 | 4554.500 |
| seedtopic | v3 | depth | 84 | 352 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 136.000 | 3148.000 |
| seedtopic | v3 | expr | 80 | 368 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 204.000 | 4308.200 |
| seedtopic | v3 | expr | 81 | 320 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 123.000 | 2747.700 |
| seedtopic | v3 | expr | 82 | 384 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 183.000 | 3896.900 |
| seedtopic | v3 | expr | 83 | 272 | 0 | 0 | 0 | 0 | nan | 1 | 0.000 | 201.000 | 4484.300 |
| seedtopic | v3 | expr | 84 | 352 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 134.000 | 3063.100 |
| seedtopic | v3 | null | 80 | 368 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 139.000 | 3068.800 |
| seedtopic | v3 | null | 81 | 320 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 157.000 | 3360.200 |
| seedtopic | v3 | null | 82 | 384 | 0 | 0 | 0 | 0 | nan | 1 | 0.000 | 148.000 | 3256.200 |
| seedtopic | v3 | null | 83 | 272 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 197.000 | 4327.800 |
| seedtopic | v3 | null | 84 | 352 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 178.000 | 3762.300 |
| seedtopic | v3 | recvonly_16 | 80 | 368 | 6 | 6 | 0 | 1 | 17.392 | 0 | 1.000 | 155.000 | 2419.700 |
| seedtopic | v3 | recvonly_16 | 81 | 320 | 7 | 7 | 0 | 1 | 10.511 | 0 | 1.000 | 191.000 | 2586.500 |
| seedtopic | v3 | recvonly_16 | 82 | 384 | 3 | 3 | 0 | 1 | 10.859 | 0 | 1.000 | 193.000 | 2636.100 |
| seedtopic | v3 | recvonly_16 | 83 | 272 | 9 | 9 | 0 | 1 | 10.882 | 4 | 1.000 | 176.000 | 2403.700 |
| seedtopic | v3 | recvonly_16 | 84 | 352 | 7 | 7 | 0 | 1 | 13.742 | 0 | 1.000 | 232.000 | 2961.800 |
| seedtopic | v3 | sendonly_16 | 80 | 368 | 0 | 0 | 0 | 0 | 0.797 | 0 | 0.000 | 144.000 | 2146.800 |
| seedtopic | v3 | sendonly_16 | 81 | 320 | 0 | 0 | 0 | 0 | 0.810 | 0 | 0.000 | 130.000 | 1780.700 |
| seedtopic | v3 | sendonly_16 | 82 | 384 | 0 | 0 | 0 | 0 | -0.182 | 1 | 0.000 | 166.000 | 2320.200 |
| seedtopic | v3 | sendonly_16 | 83 | 272 | 0 | 0 | 0 | 0 | -1.088 | 3 | 0.000 | 201.000 | 2629.800 |
| seedtopic | v3 | sendonly_16 | 84 | 352 | 0 | 0 | 0 | 0 | 0.810 | 0 | 0.000 | 192.000 | 2499.300 |