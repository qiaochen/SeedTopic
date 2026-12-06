# TNiche follow-up: denominators and sender dose-response (descriptive)

## 6. Each call with three look-alike denominators

| niche | sender | receiver | program | null_local_n | null_local_mean | null_local_t | null_local_p | null_local2_n | null_local2_mean | null_local2_t | null_local2_p | mean_of_two_n | mean_of_two_mean | mean_of_two_t | mean_of_two_p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T12 | Capillary | Capillary | CCL | 21 | 0.020 | 5.097 | 0.000 | 21 | 0.022 | 5.143 | 0.000 | 21 | 0.021 | 5.856 | 0.000 |
| T12 | Capillary | Capillary | CXCL | 21 | 0.055 | 6.970 | 0.000 | 21 | 0.059 | 5.945 | 0.000 | 21 | 0.057 | 7.131 | 0.000 |
| T12 | Capillary | Venous | CCL | 24 | 0.030 | 5.594 | 0.000 | 24 | 0.023 | 4.161 | 0.000 | 24 | 0.026 | 5.730 | 0.000 |
| T12 | Capillary | Venous | CXCL | 24 | 0.061 | 5.095 | 0.000 | 24 | 0.052 | 4.143 | 0.000 | 24 | 0.057 | 5.150 | 0.000 |
| T12 | SMCs/Pericytes | Venous | COLLAGEN | 18 | -0.052 | -5.131 | 0.000 | 18 | -0.023 | -2.058 | 0.055 | 18 | -0.038 | -4.047 | 0.001 |
| T12 | SMCs/Pericytes | Venous | CCL | 18 | 0.041 | 4.994 | 0.000 | 18 | 0.020 | 2.838 | 0.011 | 18 | 0.030 | 4.389 | 0.000 |
| T12 | SMCs/Pericytes | Venous | CXCL | 18 | 0.079 | 4.705 | 0.000 | 18 | 0.041 | 2.689 | 0.016 | 18 | 0.060 | 3.987 | 0.001 |
| T12 | SMCs/Pericytes | Venous | CD86 | 18 | 0.018 | 5.976 | 0.000 | 18 | 0.008 | 1.732 | 0.101 | 18 | 0.013 | 3.973 | 0.001 |
| T12 | Venous | Capillary | CXCL | 23 | 0.053 | 4.731 | 0.000 | 23 | 0.044 | 3.206 | 0.004 | 23 | 0.048 | 5.065 | 0.000 |
| T12 | Venous | Venous | CCL | 20 | 0.023 | 5.945 | 0.000 | 20 | 0.025 | 6.396 | 0.000 | 20 | 0.024 | 7.698 | 0.000 |
| T12 | Venous | Venous | CXCL | 20 | 0.063 | 6.612 | 0.000 | 20 | 0.067 | 4.935 | 0.000 | 20 | 0.065 | 6.624 | 0.000 |
| T3 | AT2 | AT2 | CEACAM | 25 | 0.043 | 5.132 | 0.000 | 25 | 0.021 | 1.858 | 0.076 | 25 | 0.032 | 4.057 | 0.000 |
| T3 | AT2 | Transitional AT2 | CEACAM | 18 | 0.033 | 4.367 | 0.000 | 18 | 0.012 | 1.758 | 0.097 | 18 | 0.023 | 4.054 | 0.001 |

## 7. Sender dose-response: receiver program-receptor contact excess, senders expressing the program ligands minus senders not expressing them (in the niche)

| niche | sender | receiver | program | ligands | receptors | n | share_senders_expressing | mean_diff_expressing_minus_not | t | p |
|---|---|---|---|---|---|---|---|---|---|---|
| T12 | Capillary | Capillary | CCL | CCL18,CCL2,CCL21,CCL5 | ACKR1,CCR7 | 12 | 0.249 | -0.213 | -2.744 | 0.019 |
| T12 | Capillary | Capillary | CXCL | CXCL13,CXCL9 | ACKR1 | 1 | 0.061 | nan | nan | nan |
| T12 | Capillary | Venous | CCL | CCL18,CCL2,CCL21,CCL5 | ACKR1,CCR7 | 20 | 0.239 | 0.016 | 0.315 | 0.756 |
| T12 | Capillary | Venous | CXCL | CXCL13,CXCL9 | ACKR1 | 2 | 0.053 | nan | nan | nan |
| T12 | SMCs/Pericytes | Venous | COLLAGEN | COL1A1,COL1A2,COL4A3 | CD44,ITGA3_ITGB1 | 9 | 0.810 | -0.014 | -0.143 | 0.890 |
| T12 | SMCs/Pericytes | Venous | CCL | CCL18,CCL2,CCL21,CCL5 | ACKR1,CCR7 | 16 | 0.287 | 0.039 | 0.918 | 0.373 |
| T12 | SMCs/Pericytes | Venous | CXCL | CXCL13,CXCL9 | ACKR1 | 0 | nan | nan | nan | nan |
| T12 | SMCs/Pericytes | Venous | CD86 | CD86 | CD28,CTLA4 | 0 | nan | nan | nan | nan |
| T12 | Venous | Capillary | CXCL | CXCL13,CXCL9 | ACKR1 | 3 | 0.028 | nan | nan | nan |
| T12 | Venous | Venous | CCL | CCL18,CCL2,CCL21,CCL5 | ACKR1,CCR7 | 25 | 0.188 | -0.003 | -0.176 | 0.862 |
| T12 | Venous | Venous | CXCL | CXCL13,CXCL9 | ACKR1 | 20 | 0.025 | -0.021 | -0.532 | 0.601 |
| T3 | AT2 | AT2 | CEACAM | CD8A,CEACAM5 | CEACAM5,CEACAM6 | 21 | 0.247 | 0.102 | 2.804 | 0.011 |
| T3 | AT2 | Transitional AT2 | CEACAM | CD8A,CEACAM5 | CEACAM5,CEACAM6 | 13 | 0.321 | 0.043 | 1.840 | 0.091 |

## Sender ligand expression (per 10,000 library)

| niche | sender | program | ligand | mean_in_niche | mean_in_reference | share_expressing_in_niche |
|---|---|---|---|---|---|---|
| T12 | Capillary | CCL | CCL18 | 14.319 | 10.551 | 0.079 |
| T12 | Capillary | CCL | CCL2 | 43.763 | 47.615 | 0.150 |
| T12 | Capillary | CCL | CCL21 | 4.472 | 1.265 | 0.024 |
| T12 | Capillary | CCL | CCL5 | 1.442 | 2.133 | 0.009 |
| T12 | Capillary | CXCL | CXCL13 | 2.360 | 1.621 | 0.012 |
| T12 | Capillary | CXCL | CXCL9 | 4.799 | 4.809 | 0.026 |
| T12 | SMCs/Pericytes | COLLAGEN | COL1A1 | 217.592 | 213.207 | 0.544 |
| T12 | SMCs/Pericytes | COLLAGEN | COL1A2 | 463.728 | 516.915 | 0.810 |
| T12 | SMCs/Pericytes | COLLAGEN | COL4A3 | 1.394 | 1.398 | 0.010 |
| T12 | SMCs/Pericytes | CCL | CCL18 | 9.720 | 7.995 | 0.047 |
| T12 | SMCs/Pericytes | CCL | CCL2 | 58.441 | 31.094 | 0.176 |
| T12 | SMCs/Pericytes | CCL | CCL21 | 14.424 | 4.461 | 0.071 |
| T12 | SMCs/Pericytes | CCL | CCL5 | 1.167 | 2.138 | 0.008 |
| T12 | SMCs/Pericytes | CXCL | CXCL13 | 2.099 | 3.601 | 0.013 |
| T12 | SMCs/Pericytes | CXCL | CXCL9 | 2.496 | 5.475 | 0.011 |
| T12 | SMCs/Pericytes | CD86 | CD86 | 1.628 | 2.513 | 0.010 |
| T12 | Venous | CXCL | CXCL13 | 1.485 | 2.208 | 0.010 |
| T12 | Venous | CXCL | CXCL9 | 3.308 | 6.165 | 0.016 |
| T12 | Venous | CCL | CCL18 | 8.199 | 9.967 | 0.049 |
| T12 | Venous | CCL | CCL2 | 29.271 | 35.215 | 0.113 |
| T12 | Venous | CCL | CCL21 | 4.715 | 3.132 | 0.029 |
| T12 | Venous | CCL | CCL5 | 1.687 | 1.250 | 0.012 |
| T3 | AT2 | CEACAM | CD8A | 2.809 | 2.050 | 0.016 |
| T3 | AT2 | CEACAM | CEACAM5 | 50.606 | 13.595 | 0.249 |