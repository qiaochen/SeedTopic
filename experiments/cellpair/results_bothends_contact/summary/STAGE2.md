# Both-ends call rule, stage 2: xenium_pf

## TNiche (git eb06645a73ae1b7ade410503f1b2a1a6aa710090, estimators ['seedtopic', 'model_free'])

### Calls per rule

| estimator | rule | component | tests | calls |
|---|---|---|---|---|
| model_free | both | C | 809 | 0 |
| model_free | both | C_nc | 808 | 0 |
| model_free | sender | C | 825 | 57 |
| model_free | sender | C_nc | 825 | 0 |
| model_free | v3 | C | 818 | 0 |
| model_free | v3 | C_nc | 821 | 0 |
| seedtopic | both | C | 848 | 0 |
| seedtopic | both | C_nc | 848 | 0 |
| seedtopic | sender | C | 848 | 328 |
| seedtopic | sender | C_nc | 848 | 0 |
| seedtopic | v3 | C | 848 | 14 |
| seedtopic | v3 | C_nc | 848 | 0 |

### Calls by the both-ends rule

none

### Every v3 call (receiver side) with its sender side and both-ends result

| estimator | niche_name | sender | receiver | program | t_receiver_side | q_v3 | call_v3 | t_sender_side | q_sender | call_sender | p_both | q_both | call_both |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| seedtopic | T12 | Capillary | Capillary | CCL | 4.275 | 0.026 | True | -0.265 | 0.877 | False | 1.000 | 1.000 | False |
| seedtopic | T12 | Capillary | Capillary | CXCL | 6.824 | 0.001 | True | 0.832 | 0.557 | False | 0.415 | 1.000 | False |
| seedtopic | T12 | Capillary | Venous | CCL | 5.308 | 0.005 | True | 0.444 | 0.778 | False | 0.661 | 1.000 | False |
| seedtopic | T12 | Capillary | Venous | CXCL | 4.966 | 0.009 | True | -1.435 | 0.276 | False | 1.000 | 1.000 | False |
| seedtopic | T12 | SMCs/Pericytes | Venous | CCL | 4.488 | 0.026 | True | 2.860 | 0.031 | True | 0.011 | 1.000 | False |
| seedtopic | T12 | SMCs/Pericytes | Venous | CD86 | 4.463 | 0.026 | True | -0.224 | 0.893 | False | 1.000 | 1.000 | False |
| seedtopic | T12 | SMCs/Pericytes | Venous | CEACAM | 4.361 | 0.027 | True | -0.839 | 0.557 | False | 1.000 | 1.000 | False |
| seedtopic | T12 | SMCs/Pericytes | Venous | COLLAGEN | -4.523 | 0.026 | True | -1.450 | 0.276 | False | 0.165 | 1.000 | False |
| seedtopic | T12 | SMCs/Pericytes | Venous | CXCL | 4.336 | 0.027 | True | 2.757 | 0.037 | True | 0.013 | 1.000 | False |
| seedtopic | T12 | Venous | Capillary | CXCL | 4.915 | 0.009 | True | -4.154 | 0.002 | True | 1.000 | 1.000 | False |
| seedtopic | T12 | Venous | Venous | CCL | 6.116 | 0.002 | True | -0.232 | 0.892 | False | 1.000 | 1.000 | False |
| seedtopic | T12 | Venous | Venous | CXCL | 6.728 | 0.001 | True | -4.017 | 0.003 | True | 1.000 | 1.000 | False |
| seedtopic | T12 | Venous | Venous | FN1 | -4.642 | 0.019 | True | 0.247 | 0.886 | False | 1.000 | 1.000 | False |
| seedtopic | T3 | AT2 | AT2 | CEACAM | 4.775 | 0.009 | True | 3.362 | 0.009 | True | 0.003 | 1.000 | False |

### Negative-control calls

none

## CNiche (git eb06645a73ae1b7ade410503f1b2a1a6aa710090, estimators ['seedtopic', 'model_free'])

### Calls per rule

| estimator | rule | component | tests | calls |
|---|---|---|---|---|
| model_free | both | C | 2068 | 0 |
| model_free | both | C_nc | 2061 | 0 |
| model_free | sender | C | 2092 | 0 |
| model_free | sender | C_nc | 2087 | 0 |
| model_free | v3 | C | 2106 | 0 |
| model_free | v3 | C_nc | 2106 | 0 |
| seedtopic | both | C | 2152 | 0 |
| seedtopic | both | C_nc | 2152 | 0 |
| seedtopic | sender | C | 2152 | 0 |
| seedtopic | sender | C_nc | 2152 | 0 |
| seedtopic | v3 | C | 2152 | 0 |
| seedtopic | v3 | C_nc | 2152 | 0 |

### Calls by the both-ends rule

none

### Every v3 call (receiver side) with its sender side and both-ends result

none

### Negative-control calls

none
