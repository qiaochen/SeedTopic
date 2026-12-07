# Both-ends call rule, stage 2: real data

## crc_wtx_fov (git 55f02d61db919b11961e3ecc2743ddddfb74b1ed, estimators ['seedtopic'])

### Calls per rule

| estimator | rule | component | tests | calls |
|---|---|---|---|---|
| seedtopic | both | C | 600 | 0 |
| seedtopic | both | C_nc | 600 | 0 |
| seedtopic | sender | C | 600 | 2 |
| seedtopic | sender | C_nc | 600 | 0 |
| seedtopic | v3 | C | 600 | 4 |
| seedtopic | v3 | C_nc | 600 | 0 |

### Calls by the both-ends rule

none

### Every v3 call (receiver side) with its sender side and both-ends result

| estimator | niche_name | sender | receiver | program | t_receiver_side | q_v3 | call_v3 | t_sender_side | q_sender | call_sender | p_both | q_both | call_both |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| seedtopic | CRC | epi_prolif | epi_prolif | CCL | 3.946 | 0.018 | True | -0.841 | 1.000 | False | 1.000 | 1.000 | False |
| seedtopic | CRC | epi_prolif | epi_prolif | FGF | 3.972 | 0.018 | True | -1.706 | 1.000 | False | 1.000 | 1.000 | False |
| seedtopic | CRC | epi_prolif | epi_prolif | NECTIN | 5.251 | 0.000 | True | -2.276 | 0.328 | False | 1.000 | 1.000 | False |
| seedtopic | CRC | epi_prolif | epi_prolif | THBS | 3.980 | 0.018 | True | -2.838 | 0.148 | False | 1.000 | 1.000 | False |

### Negative-control calls

none

### Patient check of both-rule calls (leave one patient out)

none
