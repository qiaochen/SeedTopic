# Receiver-response CCC (SeedTopic target topics), stage 1: simulation

30 of 30 runs

## seedtopic: usable True (complete True, futile False)

| criterion | value | runs | pass | reachable |
|---|---|---|---|---|
| V3_perm_null | 0.000 | 5 | True | True |
| V1_null_null | 1.000 | 5 | True | True |
| V3_perm_niche_field | 0.000 | 5 | True | True |
| V1_null_niche_field | 0.000 | 5 | True | True |
| V3_perm_intrinsic_state | 1.000 | 5 | True | True |
| V1_null_intrinsic_state | 0.000 | 5 | True | True |
| V3_perm_spillover | 0.000 | 5 | True | True |
| V1_null_spillover | 1.000 | 5 | True | True |
| V3_perm_signal_med | 0.000 | 5 | True | True |
| V1_fdp_signal_med | 0.000 | 5 | True | True |
| V2_power | 0.867 | 5 | True | True |
| V3_perm_signal_strong | 0.000 | 5 | True | True |
| V1_fdp_signal_strong | 0.000 | 5 | True | True |

## model_free: usable True (complete True, futile False)

| criterion | value | runs | pass | reachable |
|---|---|---|---|---|
| V3_perm_null | 0.000 | 5 | True | True |
| V1_null_null | 0.000 | 5 | True | True |
| V3_perm_niche_field | 0.000 | 5 | True | True |
| V1_null_niche_field | 0.000 | 5 | True | True |
| V3_perm_intrinsic_state | 0.000 | 5 | True | True |
| V1_null_intrinsic_state | 0.000 | 5 | True | True |
| V3_perm_spillover | 0.000 | 5 | True | True |
| V1_null_spillover | 1.000 | 5 | True | True |
| V3_perm_signal_med | 1.000 | 5 | True | True |
| V1_fdp_signal_med | 0.000 | 5 | True | True |
| V2_power | 0.933 | 5 | True | True |
| V3_perm_signal_strong | 0.000 | 5 | True | True |
| V1_fdp_signal_strong | 0.050 | 5 | True | True |

## Every run

| scenario | seed | estimator | n_tests | n_calls | n_false | fdp | n_true | n_true_tested | n_true_called | power | perm_calls |
|---|---|---|---|---|---|---|---|---|---|---|---|
| intrinsic_state | 120 | model_free | 167 | 0 | 0 | 0.000 | 0 | 0 | 0 | NA | 0 |
| intrinsic_state | 121 | model_free | 118 | 0 | 0 | 0.000 | 0 | 0 | 0 | NA | 0 |
| intrinsic_state | 122 | model_free | 155 | 0 | 0 | 0.000 | 0 | 0 | 0 | NA | 0 |
| intrinsic_state | 123 | model_free | 142 | 0 | 0 | 0.000 | 0 | 0 | 0 | NA | 0 |
| intrinsic_state | 124 | model_free | 109 | 0 | 0 | 0.000 | 0 | 0 | 0 | NA | 0 |
| intrinsic_state | 120 | seedtopic | 167 | 0 | 0 | 0.000 | 0 | 0 | 0 | NA | 0 |
| intrinsic_state | 121 | seedtopic | 118 | 0 | 0 | 0.000 | 0 | 0 | 0 | NA | 0 |
| intrinsic_state | 122 | seedtopic | 155 | 0 | 0 | 0.000 | 0 | 0 | 0 | NA | 1 |
| intrinsic_state | 123 | seedtopic | 142 | 0 | 0 | 0.000 | 0 | 0 | 0 | NA | 0 |
| intrinsic_state | 124 | seedtopic | 109 | 0 | 0 | 0.000 | 0 | 0 | 0 | NA | 0 |
| niche_field | 120 | model_free | 166 | 0 | 0 | 0.000 | 0 | 0 | 0 | NA | 0 |
| niche_field | 121 | model_free | 117 | 0 | 0 | 0.000 | 0 | 0 | 0 | NA | 0 |
| niche_field | 122 | model_free | 154 | 0 | 0 | 0.000 | 0 | 0 | 0 | NA | 0 |
| niche_field | 123 | model_free | 141 | 0 | 0 | 0.000 | 0 | 0 | 0 | NA | 0 |
| niche_field | 124 | model_free | 109 | 0 | 0 | 0.000 | 0 | 0 | 0 | NA | 0 |
| niche_field | 120 | seedtopic | 166 | 0 | 0 | 0.000 | 0 | 0 | 0 | NA | 0 |
| niche_field | 121 | seedtopic | 117 | 0 | 0 | 0.000 | 0 | 0 | 0 | NA | 0 |
| niche_field | 122 | seedtopic | 154 | 0 | 0 | 0.000 | 0 | 0 | 0 | NA | 0 |
| niche_field | 123 | seedtopic | 141 | 0 | 0 | 0.000 | 0 | 0 | 0 | NA | 0 |
| niche_field | 124 | seedtopic | 109 | 0 | 0 | 0.000 | 0 | 0 | 0 | NA | 0 |
| null | 120 | model_free | 168 | 0 | 0 | 0.000 | 0 | 0 | 0 | NA | 0 |
| null | 121 | model_free | 118 | 0 | 0 | 0.000 | 0 | 0 | 0 | NA | 0 |
| null | 122 | model_free | 155 | 0 | 0 | 0.000 | 0 | 0 | 0 | NA | 0 |
| null | 123 | model_free | 141 | 0 | 0 | 0.000 | 0 | 0 | 0 | NA | 0 |
| null | 124 | model_free | 109 | 0 | 0 | 0.000 | 0 | 0 | 0 | NA | 0 |
| null | 120 | seedtopic | 168 | 0 | 0 | 0.000 | 0 | 0 | 0 | NA | 0 |
| null | 121 | seedtopic | 118 | 0 | 0 | 0.000 | 0 | 0 | 0 | NA | 0 |
| null | 122 | seedtopic | 155 | 1 | 1 | 1.000 | 0 | 0 | 0 | NA | 0 |
| null | 123 | seedtopic | 141 | 0 | 0 | 0.000 | 0 | 0 | 0 | NA | 0 |
| null | 124 | seedtopic | 109 | 0 | 0 | 0.000 | 0 | 0 | 0 | NA | 0 |
| signal_med | 120 | model_free | 168 | 3 | 0 | 0.000 | 3 | 3 | 3 | 1.000 | 1 |
| signal_med | 121 | model_free | 118 | 3 | 0 | 0.000 | 3 | 3 | 3 | 1.000 | 0 |
| signal_med | 122 | model_free | 155 | 3 | 0 | 0.000 | 3 | 3 | 3 | 1.000 | 0 |
| signal_med | 123 | model_free | 141 | 3 | 0 | 0.000 | 3 | 3 | 3 | 1.000 | 0 |
| signal_med | 124 | model_free | 109 | 2 | 0 | 0.000 | 3 | 3 | 2 | 0.667 | 0 |
| signal_med | 120 | seedtopic | 168 | 3 | 0 | 0.000 | 3 | 3 | 3 | 1.000 | 0 |
| signal_med | 121 | seedtopic | 118 | 3 | 0 | 0.000 | 3 | 3 | 3 | 1.000 | 0 |
| signal_med | 122 | seedtopic | 155 | 2 | 0 | 0.000 | 3 | 3 | 2 | 0.667 | 0 |
| signal_med | 123 | seedtopic | 141 | 3 | 0 | 0.000 | 3 | 3 | 3 | 1.000 | 0 |
| signal_med | 124 | seedtopic | 109 | 2 | 0 | 0.000 | 3 | 3 | 2 | 0.667 | 0 |
| signal_strong | 120 | model_free | 168 | 3 | 0 | 0.000 | 3 | 3 | 3 | 1.000 | 0 |
| signal_strong | 121 | model_free | 118 | 3 | 0 | 0.000 | 3 | 3 | 3 | 1.000 | 0 |
| signal_strong | 122 | model_free | 155 | 4 | 1 | 0.250 | 3 | 3 | 3 | 1.000 | 0 |
| signal_strong | 123 | model_free | 141 | 3 | 0 | 0.000 | 3 | 3 | 3 | 1.000 | 0 |
| signal_strong | 124 | model_free | 109 | 3 | 0 | 0.000 | 3 | 3 | 3 | 1.000 | 0 |
| signal_strong | 120 | seedtopic | 168 | 3 | 0 | 0.000 | 3 | 3 | 3 | 1.000 | 0 |
| signal_strong | 121 | seedtopic | 118 | 3 | 0 | 0.000 | 3 | 3 | 3 | 1.000 | 0 |
| signal_strong | 122 | seedtopic | 155 | 3 | 0 | 0.000 | 3 | 3 | 3 | 1.000 | 0 |
| signal_strong | 123 | seedtopic | 141 | 3 | 0 | 0.000 | 3 | 3 | 3 | 1.000 | 0 |
| signal_strong | 124 | seedtopic | 109 | 3 | 0 | 0.000 | 3 | 3 | 3 | 1.000 | 0 |
| spillover | 120 | model_free | 175 | 0 | 0 | 0.000 | 0 | 0 | 0 | NA | 0 |
| spillover | 121 | model_free | 127 | 1 | 1 | 1.000 | 0 | 0 | 0 | NA | 0 |
| spillover | 122 | model_free | 167 | 0 | 0 | 0.000 | 0 | 0 | 0 | NA | 0 |
| spillover | 123 | model_free | 150 | 0 | 0 | 0.000 | 0 | 0 | 0 | NA | 0 |
| spillover | 124 | model_free | 117 | 0 | 0 | 0.000 | 0 | 0 | 0 | NA | 0 |
| spillover | 120 | seedtopic | 175 | 0 | 0 | 0.000 | 0 | 0 | 0 | NA | 0 |
| spillover | 121 | seedtopic | 127 | 0 | 0 | 0.000 | 0 | 0 | 0 | NA | 0 |
| spillover | 122 | seedtopic | 167 | 1 | 1 | 1.000 | 0 | 0 | 0 | NA | 0 |
| spillover | 123 | seedtopic | 150 | 0 | 0 | 0.000 | 0 | 0 | 0 | NA | 0 |
| spillover | 124 | seedtopic | 117 | 0 | 0 | 0.000 | 0 | 0 | 0 | NA | 0 |
