# Presence of contact-specific co-activity, stage 2: crc_wtx

git 74788fe94d2f02f2a2d1a1c3ccd1e1bd8e3868c6, estimators ['seedtopic', 'model_free']

## Calls per rule

| estimator | rule | component | tests | calls |
|---|---|---|---|---|
| model_free | both | C | 2080 | 0 |
| model_free | both | C_nc | 2080 | 0 |
| model_free | receiver | C | 2080 | 0 |
| model_free | receiver | C_nc | 2080 | 0 |
| model_free | sender | C | 2080 | 1 |
| model_free | sender | C_nc | 2080 | 0 |
| seedtopic | both | C | 2080 | 0 |
| seedtopic | both | C_nc | 2080 | 0 |
| seedtopic | receiver | C | 2080 | 65 |
| seedtopic | receiver | C_nc | 2080 | 0 |
| seedtopic | sender | C | 2080 | 128 |
| seedtopic | sender | C_nc | 2080 | 0 |

## Calls by rule both

none

## Calls by rule receiver

| estimator | component | sender | receiver | program | t | effect | n_units | n_patients | n_pos | q |
|---|---|---|---|---|---|---|---|---|---|---|
| seedtopic | C | CAF | epi_prolif | COLLAGEN | 6.372 | 0.021 | 94.000 | 7.000 | 6.000 | 0.000 |
| seedtopic | C | CAF | epi_prolif | ADGRG | 4.906 | 0.018 | 94.000 | 7.000 | 7.000 | 0.002 |
| seedtopic | C | macrophage | epi_prolif | MHC-II | 5.085 | 0.031 | 55.000 | 6.000 | 6.000 | 0.002 |
| seedtopic | C | T_CD4 | epi_prolif | LAMININ | 5.144 | 0.007 | 30.000 | 6.000 | 6.000 | 0.002 |
| seedtopic | C | T_CD4 | epi_prolif | ANGPTL | 5.074 | 0.007 | 30.000 | 6.000 | 5.000 | 0.002 |
| seedtopic | C | epi_prolif | epi_fetal | CCL | 4.413 | 0.005 | 123.000 | 7.000 | 7.000 | 0.002 |
| seedtopic | C | epi_prolif | epi_fetal | CXCL | 4.407 | 0.005 | 123.000 | 7.000 | 7.000 | 0.002 |
| seedtopic | C | epi_prolif | epi_stem | CCL | 4.494 | 0.003 | 158.000 | 7.000 | 7.000 | 0.002 |
| seedtopic | C | epi_prolif | epi_stem | LAMININ | 4.491 | 0.002 | 158.000 | 7.000 | 6.000 | 0.002 |
| seedtopic | C | epi_prolif | epi_stem | FGF | 4.479 | 0.002 | 158.000 | 7.000 | 6.000 | 0.002 |
| seedtopic | C | epi_prolif | epi_stem | SerotoninDopamin | 4.335 | 0.002 | 158.000 | 7.000 | 7.000 | 0.002 |
| seedtopic | C | epi_prolif | epi_stem | CXCL | 4.298 | 0.002 | 158.000 | 7.000 | 7.000 | 0.003 |
| seedtopic | C | epi_entero | epi_fetal | CCL | 4.361 | 0.006 | 78.000 | 7.000 | 7.000 | 0.003 |
| seedtopic | C | epi_prolif | epi_stem | ANGPTL | 4.244 | 0.002 | 158.000 | 7.000 | 7.000 | 0.003 |
| seedtopic | C | plasma | epi_entero | ADGRG | 4.695 | 0.016 | 36.000 | 7.000 | 7.000 | 0.003 |
| seedtopic | C | T_CD4 | epi_prolif | CXCL | 4.711 | 0.011 | 30.000 | 6.000 | 6.000 | 0.004 |
| seedtopic | C | plasma | epi_prolif | MHC-II | 4.620 | 0.020 | 33.000 | 7.000 | 7.000 | 0.004 |
| seedtopic | C | epi_prolif | epi_stem | Prostaglandin | 3.977 | 0.002 | 158.000 | 7.000 | 6.000 | 0.006 |
| seedtopic | C | plasma | epi_entero | CCL | 4.380 | 0.011 | 36.000 | 7.000 | 7.000 | 0.006 |
| seedtopic | C | epi_prolif | epi_stem | ADGRG | 3.931 | 0.003 | 158.000 | 7.000 | 7.000 | 0.006 |
| seedtopic | C | epi_stem | epi_secretory | THBS | 4.064 | 0.004 | 72.000 | 7.000 | 6.000 | 0.006 |
| seedtopic | C | T_CD4 | epi_prolif | CCL | 4.367 | 0.011 | 30.000 | 6.000 | 6.000 | 0.007 |
| seedtopic | C | plasma | epi_entero | MHC-I | 4.263 | 0.015 | 36.000 | 7.000 | 7.000 | 0.007 |
| seedtopic | C | plasma | epi_entero | FGF | 4.210 | 0.009 | 36.000 | 7.000 | 7.000 | 0.007 |
| seedtopic | C | T_CD4 | epi_prolif | FGF | 4.285 | 0.008 | 30.000 | 6.000 | 5.000 | 0.008 |
| seedtopic | C | epi_entero | epi_fetal | LAMININ | 3.887 | 0.005 | 78.000 | 7.000 | 7.000 | 0.009 |
| seedtopic | C | T_CD4 | epi_prolif | MHC-II | 4.204 | 0.019 | 30.000 | 6.000 | 5.000 | 0.009 |
| seedtopic | C | epi_entero | epi_fetal | FGF | 3.830 | 0.006 | 78.000 | 7.000 | 7.000 | 0.010 |
| seedtopic | C | plasma | epi_entero | CXCL | 4.023 | 0.010 | 36.000 | 7.000 | 7.000 | 0.010 |
| seedtopic | C | plasma | epi_entero | Prostaglandin | 4.029 | 0.010 | 36.000 | 7.000 | 7.000 | 0.010 |
| seedtopic | C | epi_entero | epi_fetal | SerotoninDopamin | 3.746 | 0.005 | 78.000 | 7.000 | 6.000 | 0.012 |
| seedtopic | C | epi_entero | epi_fetal | CXCL | 3.731 | 0.006 | 78.000 | 7.000 | 7.000 | 0.012 |
| seedtopic | C | epi_stem | epi_secretory | PTN | 3.739 | 0.004 | 72.000 | 7.000 | 6.000 | 0.012 |
| seedtopic | C | epi_prolif | epi_fetal | FGF | 3.624 | 0.004 | 123.000 | 7.000 | 7.000 | 0.012 |
| seedtopic | C | macrophage | CAF | APP | 3.687 | 0.024 | 76.000 | 7.000 | 6.000 | 0.012 |
| seedtopic | C | macrophage | plasma | APP | 3.814 | 0.048 | 44.000 | 7.000 | 7.000 | 0.012 |
| seedtopic | C | epi_prolif | epi_fetal | Prostaglandin | 3.570 | 0.004 | 123.000 | 7.000 | 7.000 | 0.014 |
| seedtopic | C | epi_prolif | epi_fetal | SerotoninDopamin | 3.577 | 0.004 | 123.000 | 7.000 | 7.000 | 0.014 |
| seedtopic | C | fibroblast | epi_prolif | ADGRG | 3.744 | 0.017 | 46.000 | 7.000 | 6.000 | 0.014 |
| seedtopic | C | plasma | epi_prolif | CXCL | 3.858 | 0.007 | 33.000 | 7.000 | 7.000 | 0.014 |
| seedtopic | C | CAF | epi_stem | COLLAGEN | 3.868 | 0.031 | 26.000 | 6.000 | 5.000 | 0.018 |
| seedtopic | C | plasma | epi_prolif | Prostaglandin | 3.734 | 0.007 | 33.000 | 7.000 | 6.000 | 0.018 |
| seedtopic | C | epi_fetal | epi_fetal | CEACAM | 3.418 | 0.011 | 144.000 | 7.000 | 7.000 | 0.019 |
| seedtopic | C | epi_prolif | epi_stem | PTN | 3.412 | 0.002 | 158.000 | 7.000 | 7.000 | 0.019 |
| seedtopic | C | fibroblast | epi_prolif | COLLAGEN | 3.582 | 0.011 | 46.000 | 7.000 | 7.000 | 0.019 |
| seedtopic | C | epi_entero | epi_fetal | ANGPTL | 3.443 | 0.005 | 78.000 | 7.000 | 7.000 | 0.021 |
| seedtopic | C | plasma | epi_entero | LAMININ | 3.623 | 0.007 | 36.000 | 7.000 | 7.000 | 0.021 |
| seedtopic | C | epi_fetal | epi_prolif | CEACAM | 3.300 | 0.015 | 118.000 | 7.000 | 7.000 | 0.028 |
| seedtopic | C | epi_prolif | epi_fetal | LAMININ | 3.291 | 0.003 | 123.000 | 7.000 | 7.000 | 0.028 |
| seedtopic | C | epi_secretory | epi_prolif | CEACAM | 3.259 | 0.012 | 167.000 | 7.000 | 6.000 | 0.028 |
| seedtopic | C | plasma | epi_entero | COLLAGEN | 3.487 | 0.012 | 36.000 | 7.000 | 7.000 | 0.028 |
| seedtopic | C | plasma | epi_entero | ANGPTL | 3.474 | 0.006 | 36.000 | 7.000 | 7.000 | 0.028 |
| seedtopic | C | plasma | epi_prolif | CCL | 3.483 | 0.008 | 33.000 | 7.000 | 7.000 | 0.029 |
| seedtopic | C | T_CD4 | epi_prolif | SerotoninDopamin | 3.488 | 0.005 | 30.000 | 6.000 | 6.000 | 0.029 |
| seedtopic | C | epi_entero | epi_fetal | Prostaglandin | 3.288 | 0.005 | 78.000 | 7.000 | 7.000 | 0.029 |
| seedtopic | C | plasma | epi_entero | MHC-II | 3.431 | 0.017 | 36.000 | 7.000 | 6.000 | 0.029 |
| seedtopic | C | epi_entero | epi_fetal | MHC-II | 3.243 | 0.009 | 78.000 | 7.000 | 7.000 | 0.032 |
| seedtopic | C | T_CD8 | epi_prolif | CXCL | 3.406 | 0.008 | 31.000 | 6.000 | 6.000 | 0.034 |
| seedtopic | C | epi_EE | epi_EE | MK | 3.201 | 0.002 | 85.000 | 6.000 | 5.000 | 0.034 |
| seedtopic | C | epi_stem | epi_secretory | ANGPTL | 3.216 | 0.002 | 72.000 | 7.000 | 7.000 | 0.034 |
| seedtopic | C | T_CD4 | epi_prolif | MHC-I | 3.316 | 0.013 | 30.000 | 6.000 | 5.000 | 0.042 |
| seedtopic | C | T_CD4 | epi_prolif | COLLAGEN | 3.303 | 0.014 | 30.000 | 6.000 | 6.000 | 0.043 |
| seedtopic | C | epi_prolif | epi_fetal | ANGPTL | 3.069 | 0.003 | 123.000 | 7.000 | 7.000 | 0.043 |
| seedtopic | C | epi_stem | epi_secretory | FGF | 3.118 | 0.003 | 72.000 | 7.000 | 6.000 | 0.043 |
| seedtopic | C | epi_prolif | epi_stem | NECTIN | 3.028 | 0.002 | 158.000 | 7.000 | 6.000 | 0.046 |

## Calls by rule sender

| estimator | component | sender | receiver | program | t | effect | n_units | n_patients | n_pos | q |
|---|---|---|---|---|---|---|---|---|---|---|
| seedtopic | C | epi_prolif | CAF | COLLAGEN | 9.955 | 0.076 | 81.000 | 7.000 | 7.000 | 0.000 |
| seedtopic | C | epi_prolif | CAF | ADGRG | 9.334 | 0.055 | 81.000 | 7.000 | 7.000 | 0.000 |
| seedtopic | C | epi_prolif | epi_entero | CCL | 6.566 | 0.011 | 133.000 | 7.000 | 7.000 | 0.000 |
| seedtopic | C | CAF | macrophage | MHC-II | 6.828 | 0.049 | 78.000 | 7.000 | 6.000 | 0.000 |
| seedtopic | C | epi_prolif | epi_entero | CXCL | 6.347 | 0.011 | 133.000 | 7.000 | 7.000 | 0.000 |
| seedtopic | C | epi_prolif | epi_entero | FGF | 5.991 | 0.010 | 133.000 | 7.000 | 7.000 | 0.000 |
| seedtopic | C | epi_prolif | epi_entero | LAMININ | 5.954 | 0.010 | 133.000 | 7.000 | 6.000 | 0.000 |
| seedtopic | C | epi_prolif | epi_entero | ANGPTL | 5.889 | 0.010 | 133.000 | 7.000 | 7.000 | 0.000 |
| seedtopic | C | CAF | CAF | COLLAGEN | 5.684 | 0.021 | 125.000 | 7.000 | 6.000 | 0.000 |
| seedtopic | C | epi_prolif | epi_entero | CEACAM | 5.680 | 0.022 | 133.000 | 7.000 | 7.000 | 0.000 |
| seedtopic | C | epi_prolif | epi_entero | NECTIN | 5.577 | 0.010 | 133.000 | 7.000 | 6.000 | 0.000 |
| seedtopic | C | epi_prolif | epi_entero | Prostaglandin | 5.502 | 0.009 | 133.000 | 7.000 | 6.000 | 0.000 |
| seedtopic | C | epi_prolif | epi_entero | THBS | 5.510 | 0.009 | 133.000 | 7.000 | 7.000 | 0.000 |
| seedtopic | C | epi_prolif | epi_secretory | MHC-I | 5.471 | 0.011 | 166.000 | 7.000 | 6.000 | 0.000 |
| seedtopic | C | epi_prolif | epi_stem | MHC-I | 5.316 | 0.009 | 158.000 | 7.000 | 6.000 | 0.000 |
| seedtopic | C | epi_prolif | epi_stem | FN1 | 5.325 | 0.015 | 158.000 | 7.000 | 7.000 | 0.000 |
| seedtopic | C | epi_prolif | CAF | MHC-II | 5.346 | 0.031 | 81.000 | 7.000 | 6.000 | 0.000 |
| seedtopic | C | epi_prolif | epi_entero | SerotoninDopamin | 5.160 | 0.009 | 133.000 | 7.000 | 6.000 | 0.000 |
| seedtopic | C | epi_entero | epi_entero | MHC-I | 5.077 | 0.007 | 178.000 | 7.000 | 7.000 | 0.000 |
| seedtopic | C | epi_fetal | epi_fetal | MHC-I | 4.861 | 0.009 | 144.000 | 7.000 | 7.000 | 0.000 |
| seedtopic | C | epi_prolif | macrophage | MHC-II | 5.453 | 0.087 | 39.000 | 6.000 | 6.000 | 0.000 |
| seedtopic | C | epi_prolif | fibroblast | ADGRG | 5.278 | 0.022 | 44.000 | 7.000 | 7.000 | 0.000 |
| model_free | C | epi_prolif | CAF | COLLAGEN | 5.560 | 0.530 | 81.000 | 7.000 | 7.000 | 0.000 |
| seedtopic | C | epi_prolif | epi_entero | MHC-I | 4.593 | 0.011 | 133.000 | 7.000 | 7.000 | 0.000 |
| seedtopic | C | epi_prolif | epi_secretory | APP | 4.512 | 0.014 | 166.000 | 7.000 | 7.000 | 0.001 |
| seedtopic | C | epi_stem | epi_entero | SerotoninDopamin | 4.570 | 0.016 | 63.000 | 7.000 | 6.000 | 0.001 |
| seedtopic | C | epi_prolif | epi_entero | PTN | 4.327 | 0.007 | 133.000 | 7.000 | 6.000 | 0.001 |
| seedtopic | C | CAF | fibroblast | CCL | 4.380 | 0.012 | 83.000 | 7.000 | 6.000 | 0.001 |
| seedtopic | C | CAF | fibroblast | Prostaglandin | 4.365 | 0.012 | 83.000 | 7.000 | 7.000 | 0.001 |
| seedtopic | C | epi_entero | plasma | ADGRG | 4.598 | 0.020 | 42.000 | 7.000 | 7.000 | 0.001 |
| seedtopic | C | CAF | epi_prolif | MIF | 4.260 | 0.046 | 94.000 | 7.000 | 6.000 | 0.002 |
| seedtopic | C | epi_stem | epi_entero | NECTIN | 4.368 | 0.016 | 63.000 | 7.000 | 6.000 | 0.002 |
| seedtopic | C | epi_prolif | T_CD4 | CXCL | 4.776 | 0.021 | 29.000 | 6.000 | 5.000 | 0.002 |
| seedtopic | C | CAF | fibroblast | THBS | 4.249 | 0.011 | 83.000 | 7.000 | 7.000 | 0.002 |
| seedtopic | C | epi_prolif | T_CD4 | ADGRG | 4.717 | 0.034 | 29.000 | 6.000 | 6.000 | 0.002 |
| seedtopic | C | plasma | macrophage | MHC-II | 4.432 | 0.058 | 46.000 | 7.000 | 6.000 | 0.002 |
| seedtopic | C | epi_entero | plasma | COLLAGEN | 4.450 | 0.019 | 42.000 | 7.000 | 7.000 | 0.002 |
| seedtopic | C | CAF | fibroblast | NECTIN | 4.191 | 0.012 | 83.000 | 7.000 | 7.000 | 0.002 |
| seedtopic | C | CAF | fibroblast | FGF | 4.188 | 0.011 | 83.000 | 7.000 | 6.000 | 0.002 |
| seedtopic | C | CAF | fibroblast | SerotoninDopamin | 4.112 | 0.011 | 83.000 | 7.000 | 6.000 | 0.002 |
| seedtopic | C | epi_prolif | CAF | THBS | 4.122 | 0.014 | 81.000 | 7.000 | 7.000 | 0.002 |
| seedtopic | C | CAF | fibroblast | ANGPTL | 4.095 | 0.010 | 83.000 | 7.000 | 7.000 | 0.002 |
| seedtopic | C | epi_prolif | T_CD4 | FGF | 4.437 | 0.019 | 29.000 | 6.000 | 5.000 | 0.003 |
| seedtopic | C | epi_prolif | T_CD4 | ANGPTL | 4.437 | 0.019 | 29.000 | 6.000 | 5.000 | 0.003 |
| seedtopic | C | epi_prolif | epi_entero | FN1 | 3.947 | 0.011 | 133.000 | 7.000 | 6.000 | 0.003 |
| seedtopic | C | epi_prolif | T_CD4 | THBS | 4.390 | 0.017 | 29.000 | 6.000 | 5.000 | 0.003 |
| seedtopic | C | CAF | T_CD4 | CCL | 4.007 | 0.011 | 70.000 | 6.000 | 5.000 | 0.003 |
| seedtopic | C | CAF | fibroblast | PTN | 3.922 | 0.011 | 83.000 | 7.000 | 7.000 | 0.004 |
| seedtopic | C | fibroblast | epi_prolif | COLLAGEN | 4.066 | 0.020 | 46.000 | 7.000 | 6.000 | 0.004 |
| seedtopic | C | CAF | fibroblast | CXCL | 3.895 | 0.011 | 83.000 | 7.000 | 6.000 | 0.004 |
| seedtopic | C | epi_prolif | epi_secretory | CEACAM | 3.802 | 0.012 | 166.000 | 7.000 | 6.000 | 0.004 |
| seedtopic | C | epi_prolif | fibroblast | COLLAGEN | 4.020 | 0.018 | 44.000 | 7.000 | 6.000 | 0.005 |
| seedtopic | C | epi_prolif | epi_entero | MK | 3.780 | 0.007 | 133.000 | 7.000 | 6.000 | 0.005 |
| seedtopic | C | CAF | T_CD4 | ANGPTL | 3.854 | 0.009 | 70.000 | 6.000 | 5.000 | 0.005 |
| seedtopic | C | CAF | fibroblast | LAMININ | 3.823 | 0.009 | 83.000 | 7.000 | 7.000 | 0.005 |
| seedtopic | C | CAF | T_CD4 | FGF | 3.828 | 0.010 | 70.000 | 6.000 | 5.000 | 0.005 |
| seedtopic | C | epi_prolif | T_CD4 | NECTIN | 4.133 | 0.019 | 29.000 | 6.000 | 5.000 | 0.005 |
| seedtopic | C | epi_prolif | epi_stem | MHC-II | 3.687 | 0.006 | 158.000 | 7.000 | 6.000 | 0.006 |
| seedtopic | C | macrophage | CAF | COLLAGEN | 3.754 | 0.016 | 76.000 | 7.000 | 6.000 | 0.006 |
| seedtopic | C | epi_prolif | T_CD8 | FGF | 4.007 | 0.016 | 31.000 | 6.000 | 6.000 | 0.007 |
| seedtopic | C | CAF | T_CD4 | SerotoninDopamin | 3.690 | 0.009 | 70.000 | 6.000 | 5.000 | 0.008 |
| seedtopic | C | epi_entero | epi_entero | CEACAM | 3.557 | 0.009 | 178.000 | 7.000 | 7.000 | 0.008 |
| seedtopic | C | CAF | T_CD4 | CEACAM | 3.649 | 0.014 | 70.000 | 6.000 | 5.000 | 0.009 |
| seedtopic | C | epi_prolif | CAF | SerotoninDopamin | 3.615 | 0.012 | 81.000 | 7.000 | 6.000 | 0.009 |
| seedtopic | C | epi_prolif | T_CD8 | LAMININ | 3.890 | 0.014 | 31.000 | 6.000 | 6.000 | 0.009 |
| seedtopic | C | epi_prolif | T_CD8 | ANGPTL | 3.875 | 0.016 | 31.000 | 6.000 | 6.000 | 0.009 |
| seedtopic | C | CAF | fibroblast | MK | 3.582 | 0.011 | 83.000 | 7.000 | 7.000 | 0.009 |
| seedtopic | C | CAF | epi_stem | MIF | 3.931 | 0.075 | 26.000 | 6.000 | 5.000 | 0.009 |
| seedtopic | C | CAF | T_CD4 | MK | 3.582 | 0.011 | 70.000 | 6.000 | 5.000 | 0.009 |
| seedtopic | C | CAF | T_CD4 | LAMININ | 3.579 | 0.009 | 70.000 | 6.000 | 5.000 | 0.009 |
| seedtopic | C | epi_prolif | CAF | FGF | 3.554 | 0.011 | 81.000 | 7.000 | 6.000 | 0.009 |
| seedtopic | C | epi_prolif | T_CD8 | SerotoninDopamin | 3.826 | 0.015 | 31.000 | 6.000 | 5.000 | 0.009 |
| seedtopic | C | epi_prolif | CAF | ANGPTL | 3.541 | 0.011 | 81.000 | 7.000 | 6.000 | 0.010 |
| seedtopic | C | CAF | T_CD4 | MHC-I | 3.459 | 0.010 | 70.000 | 6.000 | 5.000 | 0.013 |
| seedtopic | C | epi_prolif | T_CD8 | PTN | 3.667 | 0.015 | 31.000 | 6.000 | 5.000 | 0.013 |
| seedtopic | C | B | B | Prostaglandin | 3.545 | 0.004 | 41.000 | 6.000 | 6.000 | 0.014 |
| seedtopic | C | CAF | T_CD4 | NECTIN | 3.432 | 0.010 | 70.000 | 6.000 | 5.000 | 0.014 |
| seedtopic | C | CAF | fibroblast | MHC-I | 3.412 | 0.011 | 83.000 | 7.000 | 7.000 | 0.014 |
| seedtopic | C | epi_prolif | macrophage | ADGRG | 3.562 | 0.026 | 39.000 | 6.000 | 6.000 | 0.014 |
| seedtopic | C | epi_entero | plasma | FN1 | 3.526 | 0.013 | 42.000 | 7.000 | 6.000 | 0.014 |
| seedtopic | C | epi_prolif | CAF | PTN | 3.394 | 0.011 | 81.000 | 7.000 | 7.000 | 0.014 |
| seedtopic | C | epi_entero | plasma | SerotoninDopamin | 3.510 | 0.009 | 42.000 | 7.000 | 7.000 | 0.014 |
| seedtopic | C | epi_prolif | CAF | LAMININ | 3.373 | 0.010 | 81.000 | 7.000 | 7.000 | 0.015 |
| seedtopic | C | CAF | T_CD4 | Prostaglandin | 3.360 | 0.010 | 70.000 | 6.000 | 5.000 | 0.016 |
| seedtopic | C | B | B | THBS | 3.431 | 0.003 | 41.000 | 6.000 | 5.000 | 0.017 |
| seedtopic | C | epi_prolif | T_CD8 | CXCL | 3.504 | 0.016 | 31.000 | 6.000 | 6.000 | 0.018 |
| seedtopic | C | epi_stem | CAF | MHC-II | 3.713 | 0.064 | 20.000 | 6.000 | 6.000 | 0.018 |
| seedtopic | C | epi_prolif | T_CD8 | THBS | 3.453 | 0.016 | 31.000 | 6.000 | 6.000 | 0.020 |
| seedtopic | C | B | B | CXCL | 3.347 | 0.004 | 41.000 | 6.000 | 6.000 | 0.021 |
| seedtopic | C | epi_prolif | T_CD8 | Prostaglandin | 3.433 | 0.013 | 31.000 | 6.000 | 6.000 | 0.021 |
| seedtopic | C | epi_stem | epi_fetal | MHC-I | 3.296 | 0.016 | 53.000 | 6.000 | 5.000 | 0.021 |
| seedtopic | C | epi_secretory | epi_EE | FGF | 3.218 | 0.003 | 86.000 | 6.000 | 5.000 | 0.021 |
| seedtopic | C | CAF | DC | LAMININ | 3.365 | 0.014 | 34.000 | 6.000 | 5.000 | 0.022 |
| seedtopic | C | epi_secretory | epi_EE | CCL | 3.194 | 0.003 | 86.000 | 6.000 | 5.000 | 0.022 |
| seedtopic | C | epi_prolif | fibroblast | THBS | 3.263 | 0.006 | 44.000 | 7.000 | 6.000 | 0.024 |
| seedtopic | C | epi_secretory | epi_EE | CXCL | 3.149 | 0.003 | 86.000 | 6.000 | 5.000 | 0.024 |
| seedtopic | C | epi_secretory | epi_EE | SerotoninDopamin | 3.154 | 0.003 | 86.000 | 6.000 | 5.000 | 0.024 |
| seedtopic | C | fibroblast | SMC_myofib | THBS | 3.169 | 0.007 | 71.000 | 6.000 | 5.000 | 0.024 |
| seedtopic | C | macrophage | epi_prolif | MIF | 3.202 | 0.035 | 55.000 | 6.000 | 5.000 | 0.024 |
| seedtopic | C | epi_prolif | CAF | Prostaglandin | 3.125 | 0.009 | 81.000 | 7.000 | 6.000 | 0.026 |
| seedtopic | C | epi_prolif | T_CD8 | CCL | 3.301 | 0.014 | 31.000 | 6.000 | 6.000 | 0.026 |
| seedtopic | C | epi_stem | CAF | ADGRG | 3.450 | 0.065 | 20.000 | 6.000 | 5.000 | 0.028 |
| seedtopic | C | epi_prolif | T_CD8 | NECTIN | 3.186 | 0.012 | 31.000 | 6.000 | 6.000 | 0.034 |
| seedtopic | C | epi_prolif | fibroblast | SerotoninDopamin | 3.106 | 0.007 | 44.000 | 7.000 | 6.000 | 0.034 |
| seedtopic | C | B | B | ANGPTL | 3.099 | 0.003 | 41.000 | 6.000 | 6.000 | 0.035 |
| seedtopic | C | epi_fetal | epi_entero | Prostaglandin | 3.001 | 0.005 | 83.000 | 7.000 | 6.000 | 0.035 |
| seedtopic | C | epi_secretory | epi_EE | Prostaglandin | 3.002 | 0.003 | 86.000 | 6.000 | 5.000 | 0.035 |
| seedtopic | C | T_CD4 | B | MK | 3.145 | 0.005 | 32.000 | 7.000 | 7.000 | 0.035 |
| seedtopic | C | B | B | LAMININ | 3.080 | 0.002 | 41.000 | 6.000 | 6.000 | 0.036 |
| seedtopic | C | epi_entero | plasma | ANGPTL | 3.070 | 0.008 | 42.000 | 7.000 | 7.000 | 0.036 |
| seedtopic | C | plasma | epi_prolif | MHC-II | 3.116 | 0.044 | 33.000 | 7.000 | 7.000 | 0.036 |
| seedtopic | C | epi_entero | plasma | FGF | 3.038 | 0.008 | 42.000 | 7.000 | 6.000 | 0.038 |
| seedtopic | C | plasma | plasma | SerotoninDopamin | 2.892 | 0.001 | 291.000 | 7.000 | 7.000 | 0.038 |
| seedtopic | C | B | B | PTN | 3.039 | 0.003 | 41.000 | 6.000 | 5.000 | 0.038 |
| seedtopic | C | CAF | DC | CXCL | 3.063 | 0.016 | 34.000 | 6.000 | 6.000 | 0.040 |
| seedtopic | C | CAF | T_CD4 | CXCL | 2.935 | 0.009 | 70.000 | 6.000 | 6.000 | 0.041 |
| seedtopic | C | plasma | T_CD4 | CCL | 2.919 | 0.004 | 78.000 | 7.000 | 6.000 | 0.041 |
| seedtopic | C | epi_secretory | epi_EE | LAMININ | 2.904 | 0.003 | 86.000 | 6.000 | 5.000 | 0.042 |
| seedtopic | C | epi_secretory | epi_EE | ANGPTL | 2.899 | 0.003 | 86.000 | 6.000 | 5.000 | 0.042 |
| seedtopic | C | epi_secretory | epi_EE | PTN | 2.884 | 0.002 | 86.000 | 6.000 | 5.000 | 0.044 |
| seedtopic | C | CAF | DC | SerotoninDopamin | 2.994 | 0.015 | 34.000 | 6.000 | 5.000 | 0.045 |
| seedtopic | C | CAF | DC | ANGPTL | 2.986 | 0.015 | 34.000 | 6.000 | 5.000 | 0.045 |
| seedtopic | C | epi_entero | plasma | NECTIN | 2.948 | 0.007 | 42.000 | 7.000 | 7.000 | 0.045 |
| seedtopic | C | epi_prolif | macrophage | COLLAGEN | 2.956 | 0.029 | 39.000 | 6.000 | 6.000 | 0.045 |
| seedtopic | C | epi_stem | epi_entero | CEACAM | 2.885 | 0.019 | 63.000 | 7.000 | 6.000 | 0.045 |
| seedtopic | C | epi_prolif | T_CD4 | CCL | 3.001 | 0.014 | 29.000 | 6.000 | 5.000 | 0.047 |
| seedtopic | C | epi_prolif | CAF | NECTIN | 2.842 | 0.009 | 81.000 | 7.000 | 6.000 | 0.047 |
| seedtopic | C | epi_stem | epi_entero | MHC-I | 2.858 | 0.010 | 63.000 | 7.000 | 7.000 | 0.047 |
| seedtopic | C | plasma | DC | MHC-II | 2.914 | 0.037 | 37.000 | 6.000 | 5.000 | 0.050 |

## Patient check, spillover flag and known biology of both-rule calls

none

Findings (both-rule call, patient check holds, no spillover flag): 0
