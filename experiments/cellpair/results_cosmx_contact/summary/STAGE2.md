# Both-ends call rule, stage 2: real data

## cosmx_nsclc_niche (git 66cfd31f079e40999028f4c0cbd44aa95cbe7d45, estimators ['seedtopic'])

### Calls per rule

| estimator | rule | component | tests | calls |
|---|---|---|---|---|
| seedtopic | both | C | 800 | 0 |
| seedtopic | both | C_nc | 800 | 0 |
| seedtopic | sender | C | 800 | 0 |
| seedtopic | sender | C_nc | 800 | 0 |
| seedtopic | v3 | C | 800 | 2 |
| seedtopic | v3 | C_nc | 800 | 0 |

### Calls by the both-ends rule

none

### Every v3 call (receiver side) with its sender side and both-ends result

| estimator | niche_name | sender | receiver | program | t_receiver_side | q_v3 | call_v3 | t_sender_side | q_sender | call_sender | p_both | q_both | call_both |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| seedtopic | neutrophils | neutrophil | tumor | CCL | -4.563 | 0.046 | True | -0.708 | 0.853 | False | 0.485 | 1.000 | False |
| seedtopic | stroma | fibroblast | tumor | CCL | 9.369 | 0.046 | True | 0.607 | 0.885 | False | 0.566 | 1.000 | False |

### Negative-control calls

none

### Patient check of both-rule calls (leave one patient out)

none
