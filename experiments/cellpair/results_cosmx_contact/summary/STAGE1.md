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
- V2 contact_16: contact cell called in 0 of 5 seeds (needed >= 3) -> FAIL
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
| null | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | nan | 38.400 | 0 |
| expr | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | nan | 38.400 | 0 |
| comp | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | nan | 36.800 | 0 |
| depth | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | nan | 38.400 | 0 |
| contact_4 | 5 | 1 | 0.200 | 0.000 | 0.000 | 1 | 2.813 | 38.400 | 0 |
| contact_16 | 5 | 5 | 1.200 | 0.000 | 0.000 | 5 | 5.781 | 38.400 | 0 |
| contact_64 | 5 | 5 | 5.200 | 0.000 | 0.000 | 5 | 7.058 | 38.400 | 0 |
| recvonly_16 | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0.648 | 38.400 | 0 |
| sendonly_16 | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0.920 | 38.400 | 0 |

### seedtopic, rule v3: per scenario

| scenario | seeds | seeds_with_calls | mean_calls | mean_false | mean_fdp | seeds_contact_cell_called | mean_t_contact_cell | mean_tests | seeds_with_C_nc_call |
|---|---|---|---|---|---|---|---|---|---|
| null | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | nan | 38.400 | 0 |
| expr | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | nan | 38.400 | 0 |
| comp | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | nan | 36.800 | 0 |
| depth | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | nan | 38.400 | 1 |
| contact_4 | 5 | 2 | 1.000 | 0.200 | 0.067 | 2 | 3.442 | 38.400 | 0 |
| contact_16 | 5 | 5 | 2.200 | 0.200 | 0.033 | 5 | 6.364 | 38.400 | 0 |
| contact_64 | 5 | 5 | 8.000 | 0.400 | 0.044 | 5 | 8.878 | 38.400 | 0 |
| recvonly_16 | 5 | 5 | 1.800 | 1.800 | 1.000 | 5 | 6.304 | 38.400 | 0 |
| sendonly_16 | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0.692 | 38.400 | 0 |

### seedtopic, rule sender: per scenario

| scenario | seeds | seeds_with_calls | mean_calls | mean_false | mean_fdp | seeds_contact_cell_called | mean_t_contact_cell | mean_tests | seeds_with_C_nc_call |
|---|---|---|---|---|---|---|---|---|---|
| null | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | nan | 38.400 | 1 |
| expr | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | nan | 38.400 | 0 |
| comp | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | nan | 36.800 | 0 |
| depth | 5 | 1 | 0.200 | 0.200 | 0.200 | 0 | nan | 38.400 | 0 |
| contact_4 | 5 | 2 | 0.600 | 0.000 | 0.000 | 2 | 3.217 | 38.400 | 1 |
| contact_16 | 5 | 5 | 2.400 | 0.000 | 0.000 | 5 | 7.872 | 38.400 | 0 |
| contact_64 | 5 | 5 | 6.800 | 0.000 | 0.000 | 5 | 9.059 | 38.400 | 0 |
| recvonly_16 | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0.418 | 38.400 | 0 |
| sendonly_16 | 5 | 5 | 2.200 | 2.200 | 1.000 | 5 | 8.372 | 38.400 | 0 |

### model_free, rule both: per scenario

| scenario | seeds | seeds_with_calls | mean_calls | mean_false | mean_fdp | seeds_contact_cell_called | mean_t_contact_cell | mean_tests | seeds_with_C_nc_call |
|---|---|---|---|---|---|---|---|---|---|
| null | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | nan | 38.400 | 0 |
| expr | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | nan | 38.400 | 0 |
| comp | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | nan | 36.800 | 0 |
| depth | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | nan | 38.400 | 0 |
| contact_4 | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | 1.712 | 38.400 | 0 |
| contact_16 | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | 2.650 | 38.400 | 0 |
| contact_64 | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | 2.833 | 38.400 | 0 |
| recvonly_16 | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0.639 | 38.400 | 0 |
| sendonly_16 | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | 1.011 | 38.400 | 0 |

### model_free, rule v3: per scenario

| scenario | seeds | seeds_with_calls | mean_calls | mean_false | mean_fdp | seeds_contact_cell_called | mean_t_contact_cell | mean_tests | seeds_with_C_nc_call |
|---|---|---|---|---|---|---|---|---|---|
| null | 5 | 1 | 0.200 | 0.200 | 0.200 | 0 | nan | 38.400 | 0 |
| expr | 5 | 1 | 0.200 | 0.200 | 0.200 | 0 | nan | 38.400 | 0 |
| comp | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | nan | 36.800 | 1 |
| depth | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | nan | 38.400 | 0 |
| contact_4 | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | 2.135 | 38.400 | 0 |
| contact_16 | 5 | 1 | 0.200 | 0.000 | 0.000 | 0 | 2.692 | 38.400 | 1 |
| contact_64 | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | 2.928 | 38.400 | 0 |
| recvonly_16 | 5 | 2 | 0.600 | 0.600 | 0.400 | 1 | 2.013 | 38.400 | 1 |
| sendonly_16 | 5 | 1 | 0.200 | 0.200 | 0.200 | 0 | 0.901 | 38.400 | 0 |

### model_free, rule sender: per scenario

| scenario | seeds | seeds_with_calls | mean_calls | mean_false | mean_fdp | seeds_contact_cell_called | mean_t_contact_cell | mean_tests | seeds_with_C_nc_call |
|---|---|---|---|---|---|---|---|---|---|
| null | 5 | 1 | 0.200 | 0.200 | 0.200 | 0 | nan | 38.400 | 0 |
| expr | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | nan | 38.400 | 0 |
| comp | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | nan | 36.800 | 0 |
| depth | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | nan | 38.400 | 0 |
| contact_4 | 5 | 1 | 0.200 | 0.000 | 0.000 | 1 | 2.782 | 38.400 | 0 |
| contact_16 | 5 | 1 | 0.200 | 0.000 | 0.000 | 1 | 3.414 | 38.400 | 0 |
| contact_64 | 5 | 3 | 1.400 | 0.000 | 0.000 | 2 | 4.783 | 38.400 | 0 |
| recvonly_16 | 5 | 0 | 0.000 | 0.000 | 0.000 | 0 | 0.469 | 38.400 | 0 |
| sendonly_16 | 5 | 1 | 0.200 | 0.200 | 0.200 | 1 | 3.123 | 38.400 | 0 |

## Per run

| estimator | rule | scenario | seed | n_tests | n_calls | n_false | true_called | contact_cell_called | t_contact_cell | C_nc_calls | fdp | epochs_run | runtime_s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| model_free | both | comp | 60 | 40 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 1.700 |
| model_free | both | comp | 61 | 40 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 1.700 |
| model_free | both | comp | 62 | 32 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 1.700 |
| model_free | both | comp | 63 | 32 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 1.700 |
| model_free | both | comp | 64 | 40 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 1.600 |
| model_free | both | contact_16 | 60 | 48 | 0 | 0 | 0 | 0 | 3.201 | 0 | 0.000 | nan | 1.700 |
| model_free | both | contact_16 | 61 | 40 | 0 | 0 | 0 | 0 | 2.206 | 0 | 0.000 | nan | 1.600 |
| model_free | both | contact_16 | 62 | 32 | 0 | 0 | 0 | 0 | 3.866 | 0 | 0.000 | nan | 1.600 |
| model_free | both | contact_16 | 63 | 32 | 0 | 0 | 0 | 0 | 2.414 | 0 | 0.000 | nan | 1.700 |
| model_free | both | contact_16 | 64 | 40 | 0 | 0 | 0 | 0 | 1.562 | 0 | 0.000 | nan | 0.900 |
| model_free | both | contact_4 | 60 | 48 | 0 | 0 | 0 | 0 | 3.622 | 0 | 0.000 | nan | 1.700 |
| model_free | both | contact_4 | 61 | 40 | 0 | 0 | 0 | 0 | 0.103 | 0 | 0.000 | nan | 1.700 |
| model_free | both | contact_4 | 62 | 32 | 0 | 0 | 0 | 0 | 3.681 | 0 | 0.000 | nan | 0.800 |
| model_free | both | contact_4 | 63 | 32 | 0 | 0 | 0 | 0 | 0.259 | 0 | 0.000 | nan | 1.700 |
| model_free | both | contact_4 | 64 | 40 | 0 | 0 | 0 | 0 | 0.895 | 0 | 0.000 | nan | 1.700 |
| model_free | both | contact_64 | 60 | 48 | 0 | 0 | 0 | 0 | 3.962 | 0 | 0.000 | nan | 1.200 |
| model_free | both | contact_64 | 61 | 40 | 0 | 0 | 0 | 0 | 3.012 | 0 | 0.000 | nan | 1.300 |
| model_free | both | contact_64 | 62 | 32 | 0 | 0 | 0 | 0 | 3.885 | 0 | 0.000 | nan | 1.600 |
| model_free | both | contact_64 | 63 | 32 | 0 | 0 | 0 | 0 | 0.395 | 0 | 0.000 | nan | 1.600 |
| model_free | both | contact_64 | 64 | 40 | 0 | 0 | 0 | 0 | 2.910 | 0 | 0.000 | nan | 1.600 |
| model_free | both | depth | 60 | 48 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 1.400 |
| model_free | both | depth | 61 | 40 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 1.700 |
| model_free | both | depth | 62 | 32 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 1.700 |
| model_free | both | depth | 63 | 32 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 1.600 |
| model_free | both | depth | 64 | 40 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 0.900 |
| model_free | both | expr | 60 | 48 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 1.700 |
| model_free | both | expr | 61 | 40 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 1.400 |
| model_free | both | expr | 62 | 32 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 0.900 |
| model_free | both | expr | 63 | 32 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 0.900 |
| model_free | both | expr | 64 | 40 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 1.600 |
| model_free | both | null | 60 | 48 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 1.500 |
| model_free | both | null | 61 | 40 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 1.700 |
| model_free | both | null | 62 | 32 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 1.700 |
| model_free | both | null | 63 | 32 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 1.700 |
| model_free | both | null | 64 | 40 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 1.600 |
| model_free | both | recvonly_16 | 60 | 48 | 0 | 0 | 0 | 0 | 0.785 | 0 | 0.000 | nan | 1.600 |
| model_free | both | recvonly_16 | 61 | 40 | 0 | 0 | 0 | 0 | -0.476 | 0 | 0.000 | nan | 1.600 |
| model_free | both | recvonly_16 | 62 | 32 | 0 | 0 | 0 | 0 | 2.311 | 0 | 0.000 | nan | 0.900 |
| model_free | both | recvonly_16 | 63 | 32 | 0 | 0 | 0 | 0 | 0.578 | 0 | 0.000 | nan | 0.800 |
| model_free | both | recvonly_16 | 64 | 40 | 0 | 0 | 0 | 0 | 0.000 | 0 | 0.000 | nan | 1.700 |
| model_free | both | sendonly_16 | 60 | 48 | 0 | 0 | 0 | 0 | 1.377 | 0 | 0.000 | nan | 1.500 |
| model_free | both | sendonly_16 | 61 | 40 | 0 | 0 | 0 | 0 | 1.834 | 0 | 0.000 | nan | 1.600 |
| model_free | both | sendonly_16 | 62 | 32 | 0 | 0 | 0 | 0 | 1.076 | 0 | 0.000 | nan | 1.600 |
| model_free | both | sendonly_16 | 63 | 32 | 0 | 0 | 0 | 0 | 0.000 | 0 | 0.000 | nan | 1.600 |
| model_free | both | sendonly_16 | 64 | 40 | 0 | 0 | 0 | 0 | 0.767 | 0 | 0.000 | nan | 0.800 |
| model_free | sender | comp | 60 | 40 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 1.700 |
| model_free | sender | comp | 61 | 40 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 1.700 |
| model_free | sender | comp | 62 | 32 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 1.700 |
| model_free | sender | comp | 63 | 32 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 1.700 |
| model_free | sender | comp | 64 | 40 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 1.600 |
| model_free | sender | contact_16 | 60 | 48 | 0 | 0 | 0 | 0 | 3.761 | 0 | 0.000 | nan | 1.700 |
| model_free | sender | contact_16 | 61 | 40 | 0 | 0 | 0 | 0 | 2.562 | 0 | 0.000 | nan | 1.600 |
| model_free | sender | contact_16 | 62 | 32 | 1 | 0 | 1 | 1 | 6.399 | 0 | 0.000 | nan | 1.600 |
| model_free | sender | contact_16 | 63 | 32 | 0 | 0 | 0 | 0 | 2.414 | 0 | 0.000 | nan | 1.700 |
| model_free | sender | contact_16 | 64 | 40 | 0 | 0 | 0 | 0 | 1.934 | 0 | 0.000 | nan | 0.900 |
| model_free | sender | contact_4 | 60 | 48 | 0 | 0 | 0 | 0 | 3.622 | 0 | 0.000 | nan | 1.700 |
| model_free | sender | contact_4 | 61 | 40 | 0 | 0 | 0 | 0 | 0.103 | 0 | 0.000 | nan | 1.700 |
| model_free | sender | contact_4 | 62 | 32 | 1 | 0 | 1 | 1 | 4.686 | 0 | 0.000 | nan | 0.800 |
| model_free | sender | contact_4 | 63 | 32 | 0 | 0 | 0 | 0 | 2.665 | 0 | 0.000 | nan | 1.700 |
| model_free | sender | contact_4 | 64 | 40 | 0 | 0 | 0 | 0 | 2.832 | 0 | 0.000 | nan | 1.700 |
| model_free | sender | contact_64 | 60 | 48 | 0 | 0 | 0 | 0 | 4.194 | 0 | 0.000 | nan | 1.200 |
| model_free | sender | contact_64 | 61 | 40 | 1 | 0 | 0 | 0 | 3.311 | 0 | 0.000 | nan | 1.300 |
| model_free | sender | contact_64 | 62 | 32 | 4 | 0 | 1 | 1 | 5.808 | 0 | 0.000 | nan | 1.600 |
| model_free | sender | contact_64 | 63 | 32 | 2 | 0 | 1 | 1 | 7.690 | 0 | 0.000 | nan | 1.600 |
| model_free | sender | contact_64 | 64 | 40 | 0 | 0 | 0 | 0 | 2.910 | 0 | 0.000 | nan | 1.600 |
| model_free | sender | depth | 60 | 48 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 1.400 |
| model_free | sender | depth | 61 | 40 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 1.700 |
| model_free | sender | depth | 62 | 32 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 1.700 |
| model_free | sender | depth | 63 | 32 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 1.600 |
| model_free | sender | depth | 64 | 40 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 0.900 |
| model_free | sender | expr | 60 | 48 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 1.700 |
| model_free | sender | expr | 61 | 40 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 1.400 |
| model_free | sender | expr | 62 | 32 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 0.900 |
| model_free | sender | expr | 63 | 32 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 0.900 |
| model_free | sender | expr | 64 | 40 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 1.600 |
| model_free | sender | null | 60 | 48 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 1.500 |
| model_free | sender | null | 61 | 40 | 1 | 1 | 0 | 0 | nan | 0 | 1.000 | nan | 1.700 |
| model_free | sender | null | 62 | 32 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 1.700 |
| model_free | sender | null | 63 | 32 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 1.700 |
| model_free | sender | null | 64 | 40 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 1.600 |
| model_free | sender | recvonly_16 | 60 | 48 | 0 | 0 | 0 | 0 | 0.785 | 0 | 0.000 | nan | 1.600 |
| model_free | sender | recvonly_16 | 61 | 40 | 0 | 0 | 0 | 0 | -0.722 | 0 | 0.000 | nan | 1.600 |
| model_free | sender | recvonly_16 | 62 | 32 | 0 | 0 | 0 | 0 | 2.311 | 0 | 0.000 | nan | 0.900 |
| model_free | sender | recvonly_16 | 63 | 32 | 0 | 0 | 0 | 0 | 0.578 | 0 | 0.000 | nan | 0.800 |
| model_free | sender | recvonly_16 | 64 | 40 | 0 | 0 | 0 | 0 | -0.605 | 0 | 0.000 | nan | 1.700 |
| model_free | sender | sendonly_16 | 60 | 48 | 0 | 0 | 0 | 0 | 3.475 | 0 | 0.000 | nan | 1.500 |
| model_free | sender | sendonly_16 | 61 | 40 | 0 | 0 | 0 | 0 | 1.834 | 0 | 0.000 | nan | 1.600 |
| model_free | sender | sendonly_16 | 62 | 32 | 1 | 1 | 0 | 1 | 5.485 | 0 | 1.000 | nan | 1.600 |
| model_free | sender | sendonly_16 | 63 | 32 | 0 | 0 | 0 | 0 | 2.083 | 0 | 0.000 | nan | 1.600 |
| model_free | sender | sendonly_16 | 64 | 40 | 0 | 0 | 0 | 0 | 2.735 | 0 | 0.000 | nan | 0.800 |
| model_free | v3 | comp | 60 | 40 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 1.700 |
| model_free | v3 | comp | 61 | 40 | 0 | 0 | 0 | 0 | nan | 1 | 0.000 | nan | 1.700 |
| model_free | v3 | comp | 62 | 32 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 1.700 |
| model_free | v3 | comp | 63 | 32 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 1.700 |
| model_free | v3 | comp | 64 | 40 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 1.600 |
| model_free | v3 | contact_16 | 60 | 48 | 0 | 0 | 0 | 0 | 3.201 | 0 | 0.000 | nan | 1.700 |
| model_free | v3 | contact_16 | 61 | 40 | 1 | 0 | 0 | 0 | 2.206 | 0 | 0.000 | nan | 1.600 |
| model_free | v3 | contact_16 | 62 | 32 | 0 | 0 | 0 | 0 | 3.866 | 2 | 0.000 | nan | 1.600 |
| model_free | v3 | contact_16 | 63 | 32 | 0 | 0 | 0 | 0 | 2.627 | 0 | 0.000 | nan | 1.700 |
| model_free | v3 | contact_16 | 64 | 40 | 0 | 0 | 0 | 0 | 1.562 | 0 | 0.000 | nan | 0.900 |
| model_free | v3 | contact_4 | 60 | 48 | 0 | 0 | 0 | 0 | 3.638 | 0 | 0.000 | nan | 1.700 |
| model_free | v3 | contact_4 | 61 | 40 | 0 | 0 | 0 | 0 | 2.200 | 0 | 0.000 | nan | 1.700 |
| model_free | v3 | contact_4 | 62 | 32 | 0 | 0 | 0 | 0 | 3.681 | 0 | 0.000 | nan | 0.800 |
| model_free | v3 | contact_4 | 63 | 32 | 0 | 0 | 0 | 0 | 0.259 | 0 | 0.000 | nan | 1.700 |
| model_free | v3 | contact_4 | 64 | 40 | 0 | 0 | 0 | 0 | 0.895 | 0 | 0.000 | nan | 1.700 |
| model_free | v3 | contact_64 | 60 | 48 | 0 | 0 | 0 | 0 | 3.962 | 0 | 0.000 | nan | 1.200 |
| model_free | v3 | contact_64 | 61 | 40 | 0 | 0 | 0 | 0 | 3.012 | 0 | 0.000 | nan | 1.300 |
| model_free | v3 | contact_64 | 62 | 32 | 0 | 0 | 0 | 0 | 3.885 | 0 | 0.000 | nan | 1.600 |
| model_free | v3 | contact_64 | 63 | 32 | 0 | 0 | 0 | 0 | 0.395 | 0 | 0.000 | nan | 1.600 |
| model_free | v3 | contact_64 | 64 | 40 | 0 | 0 | 0 | 0 | 3.384 | 0 | 0.000 | nan | 1.600 |
| model_free | v3 | depth | 60 | 48 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 1.400 |
| model_free | v3 | depth | 61 | 40 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 1.700 |
| model_free | v3 | depth | 62 | 32 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 1.700 |
| model_free | v3 | depth | 63 | 32 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 1.600 |
| model_free | v3 | depth | 64 | 40 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 0.900 |
| model_free | v3 | expr | 60 | 48 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 1.700 |
| model_free | v3 | expr | 61 | 40 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 1.400 |
| model_free | v3 | expr | 62 | 32 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 0.900 |
| model_free | v3 | expr | 63 | 32 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 0.900 |
| model_free | v3 | expr | 64 | 40 | 1 | 1 | 0 | 0 | nan | 0 | 1.000 | nan | 1.600 |
| model_free | v3 | null | 60 | 48 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 1.500 |
| model_free | v3 | null | 61 | 40 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 1.700 |
| model_free | v3 | null | 62 | 32 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 1.700 |
| model_free | v3 | null | 63 | 32 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | nan | 1.700 |
| model_free | v3 | null | 64 | 40 | 1 | 1 | 0 | 0 | nan | 0 | 1.000 | nan | 1.600 |
| model_free | v3 | recvonly_16 | 60 | 48 | 0 | 0 | 0 | 0 | 1.310 | 0 | 0.000 | nan | 1.600 |
| model_free | v3 | recvonly_16 | 61 | 40 | 1 | 1 | 0 | 0 | -0.476 | 0 | 1.000 | nan | 1.600 |
| model_free | v3 | recvonly_16 | 62 | 32 | 2 | 2 | 0 | 1 | 4.653 | 0 | 1.000 | nan | 0.900 |
| model_free | v3 | recvonly_16 | 63 | 32 | 0 | 0 | 0 | 0 | 3.516 | 1 | 0.000 | nan | 0.800 |
| model_free | v3 | recvonly_16 | 64 | 40 | 0 | 0 | 0 | 0 | 1.064 | 0 | 0.000 | nan | 1.700 |
| model_free | v3 | sendonly_16 | 60 | 48 | 0 | 0 | 0 | 0 | 1.377 | 0 | 0.000 | nan | 1.500 |
| model_free | v3 | sendonly_16 | 61 | 40 | 0 | 0 | 0 | 0 | 1.860 | 0 | 0.000 | nan | 1.600 |
| model_free | v3 | sendonly_16 | 62 | 32 | 0 | 0 | 0 | 0 | 1.076 | 0 | 0.000 | nan | 1.600 |
| model_free | v3 | sendonly_16 | 63 | 32 | 0 | 0 | 0 | 0 | -0.579 | 0 | 0.000 | nan | 1.600 |
| model_free | v3 | sendonly_16 | 64 | 40 | 1 | 1 | 0 | 0 | 0.767 | 0 | 1.000 | nan | 0.800 |
| seedtopic | both | comp | 60 | 40 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 141.000 | 457.400 |
| seedtopic | both | comp | 61 | 40 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 185.000 | 606.000 |
| seedtopic | both | comp | 62 | 32 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 174.000 | 575.300 |
| seedtopic | both | comp | 63 | 32 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 199.000 | 639.800 |
| seedtopic | both | comp | 64 | 40 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 135.000 | 425.900 |
| seedtopic | both | contact_16 | 60 | 48 | 1 | 0 | 1 | 1 | 6.033 | 0 | 0.000 | 153.000 | 548.700 |
| seedtopic | both | contact_16 | 61 | 40 | 1 | 0 | 1 | 1 | 5.343 | 0 | 0.000 | 194.000 | 634.400 |
| seedtopic | both | contact_16 | 62 | 32 | 2 | 0 | 1 | 1 | 5.251 | 0 | 0.000 | 150.000 | 508.800 |
| seedtopic | both | contact_16 | 63 | 32 | 1 | 0 | 1 | 1 | 6.506 | 0 | 0.000 | 127.000 | 472.800 |
| seedtopic | both | contact_16 | 64 | 40 | 1 | 0 | 1 | 1 | 5.770 | 0 | 0.000 | 150.000 | 533.500 |
| seedtopic | both | contact_4 | 60 | 48 | 0 | 0 | 0 | 0 | 1.650 | 0 | 0.000 | 159.000 | 562.300 |
| seedtopic | both | contact_4 | 61 | 40 | 1 | 0 | 1 | 1 | 4.304 | 0 | 0.000 | 149.000 | 532.000 |
| seedtopic | both | contact_4 | 62 | 32 | 0 | 0 | 0 | 0 | 3.518 | 0 | 0.000 | 124.000 | 452.400 |
| seedtopic | both | contact_4 | 63 | 32 | 0 | 0 | 0 | 0 | 1.443 | 0 | 0.000 | 155.000 | 543.900 |
| seedtopic | both | contact_4 | 64 | 40 | 0 | 0 | 0 | 0 | 3.152 | 0 | 0.000 | 144.000 | 514.200 |
| seedtopic | both | contact_64 | 60 | 48 | 5 | 0 | 1 | 1 | 6.387 | 0 | 0.000 | 158.000 | 427.400 |
| seedtopic | both | contact_64 | 61 | 40 | 5 | 0 | 1 | 1 | 6.694 | 0 | 0.000 | 188.000 | 475.700 |
| seedtopic | both | contact_64 | 62 | 32 | 4 | 0 | 1 | 1 | 6.758 | 0 | 0.000 | 135.000 | 386.100 |
| seedtopic | both | contact_64 | 63 | 32 | 6 | 0 | 1 | 1 | 7.065 | 0 | 0.000 | 156.000 | 507.700 |
| seedtopic | both | contact_64 | 64 | 40 | 6 | 0 | 1 | 1 | 8.390 | 0 | 0.000 | 128.000 | 413.100 |
| seedtopic | both | depth | 60 | 48 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 186.000 | 639.900 |
| seedtopic | both | depth | 61 | 40 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 170.000 | 588.500 |
| seedtopic | both | depth | 62 | 32 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 166.000 | 559.100 |
| seedtopic | both | depth | 63 | 32 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 140.000 | 475.200 |
| seedtopic | both | depth | 64 | 40 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 190.000 | 647.000 |
| seedtopic | both | expr | 60 | 48 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 180.000 | 536.100 |
| seedtopic | both | expr | 61 | 40 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 193.000 | 586.600 |
| seedtopic | both | expr | 62 | 32 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 183.000 | 546.600 |
| seedtopic | both | expr | 63 | 32 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 238.000 | 721.400 |
| seedtopic | both | expr | 64 | 40 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 141.000 | 396.300 |
| seedtopic | both | null | 60 | 48 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 249.000 | 704.100 |
| seedtopic | both | null | 61 | 40 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 216.000 | 612.400 |
| seedtopic | both | null | 62 | 32 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 183.000 | 483.100 |
| seedtopic | both | null | 63 | 32 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 124.000 | 269.000 |
| seedtopic | both | null | 64 | 40 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 218.000 | 598.300 |
| seedtopic | both | recvonly_16 | 60 | 48 | 0 | 0 | 0 | 0 | 0.000 | 0 | 0.000 | 208.000 | 499.700 |
| seedtopic | both | recvonly_16 | 61 | 40 | 0 | 0 | 0 | 0 | 1.021 | 0 | 0.000 | 201.000 | 474.400 |
| seedtopic | both | recvonly_16 | 62 | 32 | 0 | 0 | 0 | 0 | 1.011 | 0 | 0.000 | 156.000 | 378.200 |
| seedtopic | both | recvonly_16 | 63 | 32 | 0 | 0 | 0 | 0 | 0.000 | 0 | 0.000 | 153.000 | 349.300 |
| seedtopic | both | recvonly_16 | 64 | 40 | 0 | 0 | 0 | 0 | 1.209 | 0 | 0.000 | 149.000 | 414.900 |
| seedtopic | both | sendonly_16 | 60 | 48 | 0 | 0 | 0 | 0 | 1.273 | 0 | 0.000 | 193.000 | 436.500 |
| seedtopic | both | sendonly_16 | 61 | 40 | 0 | 0 | 0 | 0 | 0.949 | 0 | 0.000 | 166.000 | 396.300 |
| seedtopic | both | sendonly_16 | 62 | 32 | 0 | 0 | 0 | 0 | 0.835 | 0 | 0.000 | 182.000 | 378.100 |
| seedtopic | both | sendonly_16 | 63 | 32 | 0 | 0 | 0 | 0 | 0.000 | 0 | 0.000 | 187.000 | 359.800 |
| seedtopic | both | sendonly_16 | 64 | 40 | 0 | 0 | 0 | 0 | 1.545 | 0 | 0.000 | 176.000 | 431.200 |
| seedtopic | sender | comp | 60 | 40 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 141.000 | 457.400 |
| seedtopic | sender | comp | 61 | 40 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 185.000 | 606.000 |
| seedtopic | sender | comp | 62 | 32 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 174.000 | 575.300 |
| seedtopic | sender | comp | 63 | 32 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 199.000 | 639.800 |
| seedtopic | sender | comp | 64 | 40 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 135.000 | 425.900 |
| seedtopic | sender | contact_16 | 60 | 48 | 3 | 0 | 1 | 1 | 6.033 | 0 | 0.000 | 153.000 | 548.700 |
| seedtopic | sender | contact_16 | 61 | 40 | 3 | 0 | 1 | 1 | 8.315 | 0 | 0.000 | 194.000 | 634.400 |
| seedtopic | sender | contact_16 | 62 | 32 | 4 | 0 | 1 | 1 | 7.295 | 0 | 0.000 | 150.000 | 508.800 |
| seedtopic | sender | contact_16 | 63 | 32 | 1 | 0 | 1 | 1 | 6.692 | 0 | 0.000 | 127.000 | 472.800 |
| seedtopic | sender | contact_16 | 64 | 40 | 1 | 0 | 1 | 1 | 11.024 | 0 | 0.000 | 150.000 | 533.500 |
| seedtopic | sender | contact_4 | 60 | 48 | 0 | 0 | 0 | 0 | 1.650 | 1 | 0.000 | 159.000 | 562.300 |
| seedtopic | sender | contact_4 | 61 | 40 | 1 | 0 | 1 | 1 | 4.304 | 0 | 0.000 | 149.000 | 532.000 |
| seedtopic | sender | contact_4 | 62 | 32 | 0 | 0 | 0 | 0 | 3.518 | 0 | 0.000 | 124.000 | 452.400 |
| seedtopic | sender | contact_4 | 63 | 32 | 0 | 0 | 0 | 0 | 1.547 | 0 | 0.000 | 155.000 | 543.900 |
| seedtopic | sender | contact_4 | 64 | 40 | 2 | 0 | 1 | 1 | 5.067 | 0 | 0.000 | 144.000 | 514.200 |
| seedtopic | sender | contact_64 | 60 | 48 | 7 | 0 | 1 | 1 | 6.387 | 0 | 0.000 | 158.000 | 427.400 |
| seedtopic | sender | contact_64 | 61 | 40 | 7 | 0 | 1 | 1 | 8.543 | 0 | 0.000 | 188.000 | 475.700 |
| seedtopic | sender | contact_64 | 62 | 32 | 4 | 0 | 1 | 1 | 9.850 | 0 | 0.000 | 135.000 | 386.100 |
| seedtopic | sender | contact_64 | 63 | 32 | 8 | 0 | 1 | 1 | 12.129 | 0 | 0.000 | 156.000 | 507.700 |
| seedtopic | sender | contact_64 | 64 | 40 | 8 | 0 | 1 | 1 | 8.390 | 0 | 0.000 | 128.000 | 413.100 |
| seedtopic | sender | depth | 60 | 48 | 1 | 1 | 0 | 0 | nan | 0 | 1.000 | 186.000 | 639.900 |
| seedtopic | sender | depth | 61 | 40 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 170.000 | 588.500 |
| seedtopic | sender | depth | 62 | 32 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 166.000 | 559.100 |
| seedtopic | sender | depth | 63 | 32 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 140.000 | 475.200 |
| seedtopic | sender | depth | 64 | 40 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 190.000 | 647.000 |
| seedtopic | sender | expr | 60 | 48 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 180.000 | 536.100 |
| seedtopic | sender | expr | 61 | 40 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 193.000 | 586.600 |
| seedtopic | sender | expr | 62 | 32 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 183.000 | 546.600 |
| seedtopic | sender | expr | 63 | 32 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 238.000 | 721.400 |
| seedtopic | sender | expr | 64 | 40 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 141.000 | 396.300 |
| seedtopic | sender | null | 60 | 48 | 0 | 0 | 0 | 0 | nan | 1 | 0.000 | 249.000 | 704.100 |
| seedtopic | sender | null | 61 | 40 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 216.000 | 612.400 |
| seedtopic | sender | null | 62 | 32 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 183.000 | 483.100 |
| seedtopic | sender | null | 63 | 32 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 124.000 | 269.000 |
| seedtopic | sender | null | 64 | 40 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 218.000 | 598.300 |
| seedtopic | sender | recvonly_16 | 60 | 48 | 0 | 0 | 0 | 0 | -0.283 | 0 | 0.000 | 208.000 | 499.700 |
| seedtopic | sender | recvonly_16 | 61 | 40 | 0 | 0 | 0 | 0 | 1.021 | 0 | 0.000 | 201.000 | 474.400 |
| seedtopic | sender | recvonly_16 | 62 | 32 | 0 | 0 | 0 | 0 | 1.011 | 0 | 0.000 | 156.000 | 378.200 |
| seedtopic | sender | recvonly_16 | 63 | 32 | 0 | 0 | 0 | 0 | -0.865 | 0 | 0.000 | 153.000 | 349.300 |
| seedtopic | sender | recvonly_16 | 64 | 40 | 0 | 0 | 0 | 0 | 1.209 | 0 | 0.000 | 149.000 | 414.900 |
| seedtopic | sender | sendonly_16 | 60 | 48 | 1 | 1 | 0 | 1 | 6.027 | 0 | 1.000 | 193.000 | 436.500 |
| seedtopic | sender | sendonly_16 | 61 | 40 | 3 | 3 | 0 | 1 | 9.979 | 0 | 1.000 | 166.000 | 396.300 |
| seedtopic | sender | sendonly_16 | 62 | 32 | 4 | 4 | 0 | 1 | 6.738 | 0 | 1.000 | 182.000 | 378.100 |
| seedtopic | sender | sendonly_16 | 63 | 32 | 2 | 2 | 0 | 1 | 7.230 | 0 | 1.000 | 187.000 | 359.800 |
| seedtopic | sender | sendonly_16 | 64 | 40 | 1 | 1 | 0 | 1 | 11.884 | 0 | 1.000 | 176.000 | 431.200 |
| seedtopic | v3 | comp | 60 | 40 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 141.000 | 457.400 |
| seedtopic | v3 | comp | 61 | 40 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 185.000 | 606.000 |
| seedtopic | v3 | comp | 62 | 32 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 174.000 | 575.300 |
| seedtopic | v3 | comp | 63 | 32 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 199.000 | 639.800 |
| seedtopic | v3 | comp | 64 | 40 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 135.000 | 425.900 |
| seedtopic | v3 | contact_16 | 60 | 48 | 1 | 0 | 1 | 1 | 8.947 | 0 | 0.000 | 153.000 | 548.700 |
| seedtopic | v3 | contact_16 | 61 | 40 | 2 | 0 | 1 | 1 | 5.343 | 0 | 0.000 | 194.000 | 634.400 |
| seedtopic | v3 | contact_16 | 62 | 32 | 6 | 1 | 1 | 1 | 5.251 | 0 | 0.167 | 150.000 | 508.800 |
| seedtopic | v3 | contact_16 | 63 | 32 | 1 | 0 | 1 | 1 | 6.506 | 0 | 0.000 | 127.000 | 472.800 |
| seedtopic | v3 | contact_16 | 64 | 40 | 1 | 0 | 1 | 1 | 5.770 | 0 | 0.000 | 150.000 | 533.500 |
| seedtopic | v3 | contact_4 | 60 | 48 | 0 | 0 | 0 | 0 | 3.714 | 0 | 0.000 | 159.000 | 562.300 |
| seedtopic | v3 | contact_4 | 61 | 40 | 3 | 1 | 1 | 1 | 4.726 | 0 | 0.333 | 149.000 | 532.000 |
| seedtopic | v3 | contact_4 | 62 | 32 | 2 | 0 | 1 | 1 | 4.175 | 0 | 0.000 | 124.000 | 452.400 |
| seedtopic | v3 | contact_4 | 63 | 32 | 0 | 0 | 0 | 0 | 1.443 | 0 | 0.000 | 155.000 | 543.900 |
| seedtopic | v3 | contact_4 | 64 | 40 | 0 | 0 | 0 | 0 | 3.152 | 0 | 0.000 | 144.000 | 514.200 |
| seedtopic | v3 | contact_64 | 60 | 48 | 6 | 0 | 1 | 1 | 11.589 | 0 | 0.000 | 158.000 | 427.400 |
| seedtopic | v3 | contact_64 | 61 | 40 | 9 | 2 | 1 | 1 | 6.694 | 0 | 0.222 | 188.000 | 475.700 |
| seedtopic | v3 | contact_64 | 62 | 32 | 12 | 0 | 1 | 1 | 6.758 | 0 | 0.000 | 135.000 | 386.100 |
| seedtopic | v3 | contact_64 | 63 | 32 | 6 | 0 | 1 | 1 | 7.065 | 0 | 0.000 | 156.000 | 507.700 |
| seedtopic | v3 | contact_64 | 64 | 40 | 7 | 0 | 1 | 1 | 12.284 | 0 | 0.000 | 128.000 | 413.100 |
| seedtopic | v3 | depth | 60 | 48 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 186.000 | 639.900 |
| seedtopic | v3 | depth | 61 | 40 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 170.000 | 588.500 |
| seedtopic | v3 | depth | 62 | 32 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 166.000 | 559.100 |
| seedtopic | v3 | depth | 63 | 32 | 0 | 0 | 0 | 0 | nan | 1 | 0.000 | 140.000 | 475.200 |
| seedtopic | v3 | depth | 64 | 40 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 190.000 | 647.000 |
| seedtopic | v3 | expr | 60 | 48 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 180.000 | 536.100 |
| seedtopic | v3 | expr | 61 | 40 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 193.000 | 586.600 |
| seedtopic | v3 | expr | 62 | 32 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 183.000 | 546.600 |
| seedtopic | v3 | expr | 63 | 32 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 238.000 | 721.400 |
| seedtopic | v3 | expr | 64 | 40 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 141.000 | 396.300 |
| seedtopic | v3 | null | 60 | 48 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 249.000 | 704.100 |
| seedtopic | v3 | null | 61 | 40 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 216.000 | 612.400 |
| seedtopic | v3 | null | 62 | 32 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 183.000 | 483.100 |
| seedtopic | v3 | null | 63 | 32 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 124.000 | 269.000 |
| seedtopic | v3 | null | 64 | 40 | 0 | 0 | 0 | 0 | nan | 0 | 0.000 | 218.000 | 598.300 |
| seedtopic | v3 | recvonly_16 | 60 | 48 | 2 | 2 | 0 | 1 | 6.702 | 0 | 1.000 | 208.000 | 499.700 |
| seedtopic | v3 | recvonly_16 | 61 | 40 | 2 | 2 | 0 | 1 | 6.027 | 0 | 1.000 | 201.000 | 474.400 |
| seedtopic | v3 | recvonly_16 | 62 | 32 | 3 | 3 | 0 | 1 | 4.840 | 0 | 1.000 | 156.000 | 378.200 |
| seedtopic | v3 | recvonly_16 | 63 | 32 | 1 | 1 | 0 | 1 | 6.148 | 0 | 1.000 | 153.000 | 349.300 |
| seedtopic | v3 | recvonly_16 | 64 | 40 | 1 | 1 | 0 | 1 | 7.804 | 0 | 1.000 | 149.000 | 414.900 |
| seedtopic | v3 | sendonly_16 | 60 | 48 | 0 | 0 | 0 | 0 | 1.273 | 0 | 0.000 | 193.000 | 436.500 |
| seedtopic | v3 | sendonly_16 | 61 | 40 | 0 | 0 | 0 | 0 | 0.949 | 0 | 0.000 | 166.000 | 396.300 |
| seedtopic | v3 | sendonly_16 | 62 | 32 | 0 | 0 | 0 | 0 | 0.835 | 0 | 0.000 | 182.000 | 378.100 |
| seedtopic | v3 | sendonly_16 | 63 | 32 | 0 | 0 | 0 | 0 | -1.142 | 0 | 0.000 | 187.000 | 359.800 |
| seedtopic | v3 | sendonly_16 | 64 | 40 | 0 | 0 | 0 | 0 | 1.545 | 0 | 0.000 | 176.000 | 431.200 |