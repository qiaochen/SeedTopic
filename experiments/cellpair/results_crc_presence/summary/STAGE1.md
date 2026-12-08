# Presence of contact-specific co-activity, stage 1: simulation

35 of 35 runs

## seedtopic: usable True (complete True, futile False)

| criterion | value | runs | pass | reachable |
|---|---|---|---|---|
| P1_fdp_null | 0.000 | 5 | True | True |
| P4_nc_null | 0.000 | 5 | True | True |
| P1_null_false_seeds | 0.000 | 5 | True | True |
| P1_fdp_expr | 0.000 | 5 | True | True |
| P4_nc_expr | 0.000 | 5 | True | True |
| P1_fdp_comp | 0.000 | 5 | True | True |
| P4_nc_comp | 0.000 | 5 | True | True |
| P1_fdp_depth | 0.000 | 5 | True | True |
| P4_nc_depth | 0.000 | 5 | True | True |
| P1_fdp_contact_16 | 0.000 | 5 | True | True |
| P4_nc_contact_16 | 0.000 | 5 | True | True |
| P2_power | 5.000 | 5 | True | True |
| P1_fdp_recvonly_16 | 0.000 | 5 | True | True |
| P4_nc_recvonly_16 | 0.000 | 5 | True | True |
| P3_trap_recvonly_16 | 0.000 | 5 | True | True |
| P1_fdp_sendonly_16 | 0.000 | 5 | True | True |
| P4_nc_sendonly_16 | 0.000 | 5 | True | True |
| P3_trap_sendonly_16 | 0.000 | 5 | True | True |

## model_free: usable True (complete True, futile False)

| criterion | value | runs | pass | reachable |
|---|---|---|---|---|
| P1_fdp_null | 0.000 | 5 | True | True |
| P4_nc_null | 0.000 | 5 | True | True |
| P1_null_false_seeds | 0.000 | 5 | True | True |
| P1_fdp_expr | 0.000 | 5 | True | True |
| P4_nc_expr | 0.000 | 5 | True | True |
| P1_fdp_comp | 0.000 | 5 | True | True |
| P4_nc_comp | 0.000 | 5 | True | True |
| P1_fdp_depth | 0.000 | 5 | True | True |
| P4_nc_depth | 0.000 | 5 | True | True |
| P1_fdp_contact_16 | 0.000 | 5 | True | True |
| P4_nc_contact_16 | 0.000 | 5 | True | True |
| P2_power | 3.000 | 5 | True | True |
| P1_fdp_recvonly_16 | 0.000 | 5 | True | True |
| P4_nc_recvonly_16 | 0.000 | 5 | True | True |
| P3_trap_recvonly_16 | 0.000 | 5 | True | True |
| P1_fdp_sendonly_16 | 0.000 | 5 | True | True |
| P4_nc_sendonly_16 | 0.000 | 5 | True | True |
| P3_trap_sendonly_16 | 0.000 | 5 | True | True |

## Every run

| scenario | seed | estimator | rule | n_tests | n_calls | n_false | fdp | n_true | n_true_tested | n_true_called | contact_called | t_contact_cell | trap_called | C_nc_calls |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| comp | 100 | model_free | both | 1328 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| comp | 101 | model_free | both | 1232 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| comp | 102 | model_free | both | 1232 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| comp | 103 | model_free | both | 1280 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| comp | 104 | model_free | both | 1232 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| comp | 100 | model_free | receiver | 1328 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| comp | 101 | model_free | receiver | 1232 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| comp | 102 | model_free | receiver | 1232 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 1 |
| comp | 103 | model_free | receiver | 1280 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| comp | 104 | model_free | receiver | 1232 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| comp | 100 | model_free | sender | 1328 | 1 | 1 | 1.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| comp | 101 | model_free | sender | 1232 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| comp | 102 | model_free | sender | 1232 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| comp | 103 | model_free | sender | 1280 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| comp | 104 | model_free | sender | 1232 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| comp | 100 | seedtopic | both | 1328 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| comp | 101 | seedtopic | both | 1232 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| comp | 102 | seedtopic | both | 1232 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| comp | 103 | seedtopic | both | 1280 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| comp | 104 | seedtopic | both | 1232 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| comp | 100 | seedtopic | receiver | 1328 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| comp | 101 | seedtopic | receiver | 1232 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| comp | 102 | seedtopic | receiver | 1232 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| comp | 103 | seedtopic | receiver | 1280 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| comp | 104 | seedtopic | receiver | 1232 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| comp | 100 | seedtopic | sender | 1328 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| comp | 101 | seedtopic | sender | 1232 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| comp | 102 | seedtopic | sender | 1232 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| comp | 103 | seedtopic | sender | 1280 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| comp | 104 | seedtopic | sender | 1232 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| contact_16 | 100 | model_free | both | 1312 | 1 | 0 | 0.000 | 4 | 4 | 1 | 1 | 6.278 | 0 | 0 |
| contact_16 | 101 | model_free | both | 1208 | 1 | 0 | 0.000 | 4 | 4 | 1 | 1 | 6.777 | 0 | 0 |
| contact_16 | 102 | model_free | both | 1224 | 1 | 0 | 0.000 | 4 | 4 | 1 | 1 | 4.659 | 0 | 0 |
| contact_16 | 103 | model_free | both | 1256 | 0 | 0 | 0.000 | 4 | 4 | 0 | 0 | 4.157 | 0 | 0 |
| contact_16 | 104 | model_free | both | 1208 | 0 | 0 | 0.000 | 4 | 4 | 0 | 0 | 3.590 | 0 | 0 |
| contact_16 | 100 | model_free | receiver | 1312 | 1 | 0 | 0.000 | 4 | 4 | 1 | 1 | 6.278 | 0 | 0 |
| contact_16 | 101 | model_free | receiver | 1208 | 1 | 0 | 0.000 | 4 | 4 | 1 | 1 | 6.777 | 0 | 0 |
| contact_16 | 102 | model_free | receiver | 1224 | 1 | 0 | 0.000 | 4 | 4 | 1 | 1 | 5.260 | 0 | 0 |
| contact_16 | 103 | model_free | receiver | 1256 | 0 | 0 | 0.000 | 4 | 4 | 0 | 0 | 4.157 | 0 | 0 |
| contact_16 | 104 | model_free | receiver | 1208 | 0 | 0 | 0.000 | 4 | 4 | 0 | 0 | 3.590 | 0 | 0 |
| contact_16 | 100 | model_free | sender | 1312 | 1 | 0 | 0.000 | 4 | 4 | 1 | 1 | 6.835 | 0 | 0 |
| contact_16 | 101 | model_free | sender | 1208 | 1 | 0 | 0.000 | 4 | 4 | 1 | 1 | 8.306 | 0 | 0 |
| contact_16 | 102 | model_free | sender | 1224 | 1 | 0 | 0.000 | 4 | 4 | 1 | 1 | 4.659 | 0 | 0 |
| contact_16 | 103 | model_free | sender | 1256 | 1 | 0 | 0.000 | 4 | 4 | 1 | 1 | 6.182 | 0 | 0 |
| contact_16 | 104 | model_free | sender | 1208 | 1 | 0 | 0.000 | 4 | 4 | 1 | 1 | 4.645 | 0 | 0 |
| contact_16 | 100 | seedtopic | both | 1312 | 1 | 0 | 0.000 | 4 | 4 | 1 | 1 | 6.883 | 0 | 0 |
| contact_16 | 101 | seedtopic | both | 1208 | 1 | 0 | 0.000 | 4 | 4 | 1 | 1 | 7.991 | 0 | 0 |
| contact_16 | 102 | seedtopic | both | 1224 | 1 | 0 | 0.000 | 4 | 4 | 1 | 1 | 6.551 | 0 | 0 |
| contact_16 | 103 | seedtopic | both | 1256 | 1 | 0 | 0.000 | 4 | 4 | 1 | 1 | 6.257 | 0 | 0 |
| contact_16 | 104 | seedtopic | both | 1208 | 1 | 0 | 0.000 | 4 | 4 | 1 | 1 | 7.513 | 0 | 0 |
| contact_16 | 100 | seedtopic | receiver | 1312 | 1 | 0 | 0.000 | 4 | 4 | 1 | 1 | 6.883 | 0 | 0 |
| contact_16 | 101 | seedtopic | receiver | 1208 | 1 | 0 | 0.000 | 4 | 4 | 1 | 1 | 7.991 | 0 | 0 |
| contact_16 | 102 | seedtopic | receiver | 1224 | 1 | 0 | 0.000 | 4 | 4 | 1 | 1 | 6.551 | 0 | 0 |
| contact_16 | 103 | seedtopic | receiver | 1256 | 1 | 0 | 0.000 | 4 | 4 | 1 | 1 | 6.257 | 0 | 0 |
| contact_16 | 104 | seedtopic | receiver | 1208 | 1 | 0 | 0.000 | 4 | 4 | 1 | 1 | 7.513 | 0 | 0 |
| contact_16 | 100 | seedtopic | sender | 1312 | 1 | 0 | 0.000 | 4 | 4 | 1 | 1 | 8.691 | 0 | 0 |
| contact_16 | 101 | seedtopic | sender | 1208 | 1 | 0 | 0.000 | 4 | 4 | 1 | 1 | 8.716 | 0 | 0 |
| contact_16 | 102 | seedtopic | sender | 1224 | 3 | 2 | 0.667 | 4 | 4 | 1 | 1 | 8.088 | 0 | 0 |
| contact_16 | 103 | seedtopic | sender | 1256 | 1 | 0 | 0.000 | 4 | 4 | 1 | 1 | 7.059 | 0 | 0 |
| contact_16 | 104 | seedtopic | sender | 1208 | 1 | 0 | 0.000 | 4 | 4 | 1 | 1 | 8.139 | 0 | 0 |
| depth | 100 | model_free | both | 1312 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| depth | 101 | model_free | both | 1208 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| depth | 102 | model_free | both | 1224 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| depth | 103 | model_free | both | 1256 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| depth | 104 | model_free | both | 1208 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| depth | 100 | model_free | receiver | 1312 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| depth | 101 | model_free | receiver | 1208 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| depth | 102 | model_free | receiver | 1224 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| depth | 103 | model_free | receiver | 1256 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| depth | 104 | model_free | receiver | 1208 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| depth | 100 | model_free | sender | 1312 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| depth | 101 | model_free | sender | 1208 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| depth | 102 | model_free | sender | 1224 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| depth | 103 | model_free | sender | 1256 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| depth | 104 | model_free | sender | 1208 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| depth | 100 | seedtopic | both | 1312 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| depth | 101 | seedtopic | both | 1208 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| depth | 102 | seedtopic | both | 1224 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| depth | 103 | seedtopic | both | 1256 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| depth | 104 | seedtopic | both | 1208 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| depth | 100 | seedtopic | receiver | 1312 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| depth | 101 | seedtopic | receiver | 1208 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| depth | 102 | seedtopic | receiver | 1224 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| depth | 103 | seedtopic | receiver | 1256 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| depth | 104 | seedtopic | receiver | 1208 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| depth | 100 | seedtopic | sender | 1312 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| depth | 101 | seedtopic | sender | 1208 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| depth | 102 | seedtopic | sender | 1224 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| depth | 103 | seedtopic | sender | 1256 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| depth | 104 | seedtopic | sender | 1208 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| expr | 100 | model_free | both | 1312 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| expr | 101 | model_free | both | 1208 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| expr | 102 | model_free | both | 1224 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| expr | 103 | model_free | both | 1256 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| expr | 104 | model_free | both | 1208 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| expr | 100 | model_free | receiver | 1312 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| expr | 101 | model_free | receiver | 1208 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| expr | 102 | model_free | receiver | 1224 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| expr | 103 | model_free | receiver | 1256 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| expr | 104 | model_free | receiver | 1208 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| expr | 100 | model_free | sender | 1312 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| expr | 101 | model_free | sender | 1208 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| expr | 102 | model_free | sender | 1224 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| expr | 103 | model_free | sender | 1256 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| expr | 104 | model_free | sender | 1208 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| expr | 100 | seedtopic | both | 1312 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| expr | 101 | seedtopic | both | 1208 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| expr | 102 | seedtopic | both | 1224 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| expr | 103 | seedtopic | both | 1256 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| expr | 104 | seedtopic | both | 1208 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| expr | 100 | seedtopic | receiver | 1312 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| expr | 101 | seedtopic | receiver | 1208 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| expr | 102 | seedtopic | receiver | 1224 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| expr | 103 | seedtopic | receiver | 1256 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| expr | 104 | seedtopic | receiver | 1208 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| expr | 100 | seedtopic | sender | 1312 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| expr | 101 | seedtopic | sender | 1208 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| expr | 102 | seedtopic | sender | 1224 | 1 | 0 | 0.000 | 3 | 3 | 1 | 0 | NA | 0 | 1 |
| expr | 103 | seedtopic | sender | 1256 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| expr | 104 | seedtopic | sender | 1208 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| null | 100 | model_free | both | 1312 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| null | 101 | model_free | both | 1208 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| null | 102 | model_free | both | 1224 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| null | 103 | model_free | both | 1256 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| null | 104 | model_free | both | 1208 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| null | 100 | model_free | receiver | 1312 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| null | 101 | model_free | receiver | 1208 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| null | 102 | model_free | receiver | 1224 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| null | 103 | model_free | receiver | 1256 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| null | 104 | model_free | receiver | 1208 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| null | 100 | model_free | sender | 1312 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| null | 101 | model_free | sender | 1208 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| null | 102 | model_free | sender | 1224 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| null | 103 | model_free | sender | 1256 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| null | 104 | model_free | sender | 1208 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| null | 100 | seedtopic | both | 1312 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| null | 101 | seedtopic | both | 1208 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| null | 102 | seedtopic | both | 1224 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| null | 103 | seedtopic | both | 1256 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| null | 104 | seedtopic | both | 1208 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| null | 100 | seedtopic | receiver | 1312 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| null | 101 | seedtopic | receiver | 1208 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| null | 102 | seedtopic | receiver | 1224 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 1 |
| null | 103 | seedtopic | receiver | 1256 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| null | 104 | seedtopic | receiver | 1208 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| null | 100 | seedtopic | sender | 1312 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| null | 101 | seedtopic | sender | 1208 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| null | 102 | seedtopic | sender | 1224 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 1 |
| null | 103 | seedtopic | sender | 1256 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| null | 104 | seedtopic | sender | 1208 | 1 | 1 | 1.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| recvonly_16 | 100 | model_free | both | 1312 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| recvonly_16 | 101 | model_free | both | 1208 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| recvonly_16 | 102 | model_free | both | 1224 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| recvonly_16 | 103 | model_free | both | 1256 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| recvonly_16 | 104 | model_free | both | 1208 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| recvonly_16 | 100 | model_free | receiver | 1312 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| recvonly_16 | 101 | model_free | receiver | 1208 | 1 | 1 | 1.000 | 3 | 3 | 0 | 0 | NA | 1 | 0 |
| recvonly_16 | 102 | model_free | receiver | 1224 | 1 | 1 | 1.000 | 3 | 3 | 0 | 0 | NA | 1 | 0 |
| recvonly_16 | 103 | model_free | receiver | 1256 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 1 |
| recvonly_16 | 104 | model_free | receiver | 1208 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| recvonly_16 | 100 | model_free | sender | 1312 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| recvonly_16 | 101 | model_free | sender | 1208 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| recvonly_16 | 102 | model_free | sender | 1224 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| recvonly_16 | 103 | model_free | sender | 1256 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| recvonly_16 | 104 | model_free | sender | 1208 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| recvonly_16 | 100 | seedtopic | both | 1312 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| recvonly_16 | 101 | seedtopic | both | 1208 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| recvonly_16 | 102 | seedtopic | both | 1224 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| recvonly_16 | 103 | seedtopic | both | 1256 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| recvonly_16 | 104 | seedtopic | both | 1208 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| recvonly_16 | 100 | seedtopic | receiver | 1312 | 2 | 2 | 1.000 | 3 | 3 | 0 | 0 | NA | 1 | 0 |
| recvonly_16 | 101 | seedtopic | receiver | 1208 | 2 | 2 | 1.000 | 3 | 3 | 0 | 0 | NA | 1 | 0 |
| recvonly_16 | 102 | seedtopic | receiver | 1224 | 3 | 3 | 1.000 | 3 | 3 | 0 | 0 | NA | 1 | 0 |
| recvonly_16 | 103 | seedtopic | receiver | 1256 | 1 | 1 | 1.000 | 3 | 3 | 0 | 0 | NA | 1 | 0 |
| recvonly_16 | 104 | seedtopic | receiver | 1208 | 1 | 1 | 1.000 | 3 | 3 | 0 | 0 | NA | 1 | 0 |
| recvonly_16 | 100 | seedtopic | sender | 1312 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| recvonly_16 | 101 | seedtopic | sender | 1208 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| recvonly_16 | 102 | seedtopic | sender | 1224 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| recvonly_16 | 103 | seedtopic | sender | 1256 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| recvonly_16 | 104 | seedtopic | sender | 1208 | 1 | 1 | 1.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| sendonly_16 | 100 | model_free | both | 1312 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| sendonly_16 | 101 | model_free | both | 1208 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| sendonly_16 | 102 | model_free | both | 1224 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| sendonly_16 | 103 | model_free | both | 1256 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| sendonly_16 | 104 | model_free | both | 1208 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| sendonly_16 | 100 | model_free | receiver | 1312 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| sendonly_16 | 101 | model_free | receiver | 1208 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| sendonly_16 | 102 | model_free | receiver | 1224 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| sendonly_16 | 103 | model_free | receiver | 1256 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| sendonly_16 | 104 | model_free | receiver | 1208 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| sendonly_16 | 100 | model_free | sender | 1312 | 1 | 1 | 1.000 | 3 | 3 | 0 | 0 | NA | 1 | 0 |
| sendonly_16 | 101 | model_free | sender | 1208 | 1 | 1 | 1.000 | 3 | 3 | 0 | 0 | NA | 1 | 0 |
| sendonly_16 | 102 | model_free | sender | 1224 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| sendonly_16 | 103 | model_free | sender | 1256 | 1 | 1 | 1.000 | 3 | 3 | 0 | 0 | NA | 1 | 0 |
| sendonly_16 | 104 | model_free | sender | 1208 | 1 | 1 | 1.000 | 3 | 3 | 0 | 0 | NA | 1 | 0 |
| sendonly_16 | 100 | seedtopic | both | 1312 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| sendonly_16 | 101 | seedtopic | both | 1208 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| sendonly_16 | 102 | seedtopic | both | 1224 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| sendonly_16 | 103 | seedtopic | both | 1256 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| sendonly_16 | 104 | seedtopic | both | 1208 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| sendonly_16 | 100 | seedtopic | receiver | 1312 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| sendonly_16 | 101 | seedtopic | receiver | 1208 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| sendonly_16 | 102 | seedtopic | receiver | 1224 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| sendonly_16 | 103 | seedtopic | receiver | 1256 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| sendonly_16 | 104 | seedtopic | receiver | 1208 | 0 | 0 | 0.000 | 3 | 3 | 0 | 0 | NA | 0 | 0 |
| sendonly_16 | 100 | seedtopic | sender | 1312 | 1 | 1 | 1.000 | 3 | 3 | 0 | 0 | NA | 1 | 0 |
| sendonly_16 | 101 | seedtopic | sender | 1208 | 1 | 1 | 1.000 | 3 | 3 | 0 | 0 | NA | 1 | 0 |
| sendonly_16 | 102 | seedtopic | sender | 1224 | 2 | 2 | 1.000 | 3 | 3 | 0 | 0 | NA | 1 | 0 |
| sendonly_16 | 103 | seedtopic | sender | 1256 | 1 | 1 | 1.000 | 3 | 3 | 0 | 0 | NA | 1 | 0 |
| sendonly_16 | 104 | seedtopic | sender | 1208 | 1 | 1 | 1.000 | 3 | 3 | 0 | 0 | NA | 1 | 0 |
