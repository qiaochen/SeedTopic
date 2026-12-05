# Where in a tissue is a cell-type pair communicating more? Locate-then-test with SeedTopic

Branch `feat/ccc-extensions`, `experiments/cellpair/`. Status as of 2026-12-06.

## Summary

- **Validated method** (`tile_contact_study.py`): a checkerboard split of the cells, a region
  located on one colour from the real SeedTopic score, and a touching-vs-look-alike contrast
  tested on the other colour. It passed its pre-registered simulation validation (stage 1, seeds
  40-44) for SeedTopic, calling the planted contact_16 hotspot in 5 of 5 seeds within the
  false-call limits. The model-free score did not pass (contact_16 called in 0 of 5).
- **Real data** (`tile_contact_real.py`, xenium_pf, 26 disease vs 9 control patients): 0 calls
  for any question, and the negative control also made 0 calls. At the validated sensitivity, no
  within-slide contact hotspot is detected in this dataset.
- **Power improvement attempt** (`multidecoy_contact_study.py`): averaging two look-alike draws
  in the denominator looked promising on exploratory seed 20. The pre-registered validation on
  seeds 45-49 stopped for futility, because the weakest planted signal (contact_4) was not called
  in any seed. contact_4 is below what this design detects with 26 patients.
- Two earlier designs were stopped for futility and explain the final design. Count splitting
  leaked persistent cell traits into the test (`split_contact_study.py`), and the residual locator
  cancelled the sender's signal (exploratory).

## 1. Problem and design

**Question.** For each patient, ordered cell-type pair (sender s, receiver r) and
ligand–receptor program d, is there a region of the slide where s→r contacts carry more of
program d than look-alike contacts do, compared with the rest of the slide? Is that consistent
across disease patients (H), and does it differ from controls (DvC)?

**Scores.** Edges are the 6 nearest-neighbour contacts of each cell. SeedTopic (canonical
hyperparameters, one fit on the real edge documents) gives each edge a program share, theta.
Each real edge s→r has a *look-alike* edge s→r′, where r′ is a random cell of r's type in the same
spatial block (`null_local`). A second independent draw (`null_local2`) serves as the negative
control.

**Contrast.** For a set of edges, C = log(mean real score + eps) − log(mean look-alike score + eps).
Delta = C(region) − C(rest of the slide), per patient, (s, r, d).

**Checkerboard split** (why: section 2). Each patient is tiled into squares of side 8 × the
median edge length, the same blocks the look-alikes are drawn in. Cells are coloured
(ix + iy) mod 2, and an edge is usable if all its cells share a colour (~85% of edges). The region
is located on one colour and tested on the other, then the colours are swapped and the two
results averaged. The test colour's cells never influence the region, so selection cannot bias
the test.

**Locator** (why: section 2). The real score of each locate-colour edge, averaged over its
100 nearest locate-colour edges of the same type pair. The region is the top 5% (at least 50
edges), carried to the test colour with the same cutoff.

**Questions and calls.** H: one-sample t over the 26 disease patients. DvC: Welch t, 26 disease
vs 9 controls. BH per question and component; call at q < 0.05.

**Simulation** (`niche_study.NicheSim` with `comm_niche_study.pathology()`): 35 patients
(26 disease with graded pathology, 9 controls), 30,000 cells each, 18 types, 8 programs.
Background programs 0–2 are planted in patches in every patient. Scenarios:
- **Traps** (no true hotspot; any call outside the background programs is false): null; expr
  (sender ligand raised in the niche); comp (cell-type composition shift); depth (library size
  raised in the niche).
- **Contact** (true hotspot): contact_4, contact_16, contact_64. Fibroblast → plasmablast,
  program 3, contacts inside a planted niche, rate scaled by pathology.

**Criteria** (pre-registered; H, per estimator):
- V1: in each trap, at most 1 of 5 seeds with any false call; in each contact scenario, mean
  false-discovery proportion (FDP) ≤ 0.10.
- V2: contact_16 true cell called in ≥ 3 of 5 seeds.
- Background programs and their spillover cells (same program, sharing the sender or receiver
  type) count as neither true nor false for H, and as false for DvC.

## 2. How the design was reached (exploratory work on seed 20, stopped studies)

| Step | Finding | Consequence |
|---|---|---|
| `split_contact_study.py` (count splitting: locate on half the counts, test on the other half), stage 1 stopped at 30 of 35 runs | contact_16 called in 0 of 3 seeds (SeedTopic t 3.77, 4.35, 2.51), and false comp calls (t 8.8) | Count splitting makes the Poisson noise independent, but not the cells: cells chosen on half 1 keep their traits in half 2 |
| `explore_tile_split.py` | A checkerboard split of the *cells* removed the leak | Checkerboard design |
| `explore_tile_full.py` | With the checkerboard, one full-count fit suffices. Oracle region (planted niche): contact_16 t 9.93 (SeedTopic) vs 5.15 (model_free) | Located region gave only t 2.3–3.9 with the real − look-alike residual locator |
| `explore_locate_diag.py` | The oracle on test-colour edges still gave t 9.63, so localisation was the loss. The look-alike shares the sender, so the residual cancels the sender's raised ligand | Locate on the real score alone: region purity rose from 0.38–0.57 to 0.84–0.97 |
| Setting rule (stated before the expr / depth / contact_4 fits were seen) | Among k ∈ {25, 50, 100} × frac ∈ {0.05, 0.1}, only k 100 had no false H call in all 8 seed-20 runs; frac 0.05 gave the highest contact_16 t (6.71) | k 100, frac 0.05 |

## 3. Stage 1 of the validated method (`tile_contact_study.py`, seeds 40–44, 35 of 35 runs)

Jobs 5971929–5971934, git `4bec90f`. Full output: `results_tile_contact/summary/STAGE1.md`.

**Verdicts**

| Criterion | SeedTopic | model_free |
|---|---|---|
| V1 null: seeds with a false call | 1 of 5, PASS | 1 of 5, PASS |
| V1 expr | 0 of 5, PASS | 0 of 5, PASS |
| V1 comp | 1 of 5, PASS | 1 of 5, PASS |
| V1 depth | 0 of 5, PASS | 1 of 5, PASS |
| V1 contact_4: mean FDP | 0.000, PASS | 0.000, PASS |
| V1 contact_16 | 0.090, PASS | 0.000, PASS |
| V1 contact_64 | 0.040, PASS | 0.000, PASS |
| V2 contact_16: seeds called | 5 of 5, PASS | 0 of 5, FAIL |
| Interpretable on real data | **yes** | no |

**Per run.** Calls / false are for H on component C. "True t (q)" is the planted cell's H
statistic. NC is the number of negative-control (C_nc) H calls. DvC calls / false and DvC t are
descriptive. Purity / recall describe the located region in disease patients for the true cell.

| Estimator | Scenario | Seed | H calls / false | H true t (q) | H NC calls | DvC calls / false | DvC true t | Purity | Recall |
|---|---|---|---|---|---|---|---|---|---|
| seedtopic | null | 40 | 3 / 0 | – | 0 | 0 / 0 | – | – | – |
| seedtopic | null | 41 | 3 / 1 | – | 0 | 0 / 0 | – | – | – |
| seedtopic | null | 42 | 3 / 0 | – | 1 | 0 / 0 | – | – | – |
| seedtopic | null | 43 | 2 / 0 | – | 0 | 0 / 0 | – | – | – |
| seedtopic | null | 44 | 2 / 0 | – | 0 | 0 / 0 | – | – | – |
| seedtopic | expr | 40 | 3 / 0 | – | 0 | 0 / 0 | – | – | – |
| seedtopic | expr | 41 | 2 / 0 | – | 0 | 0 / 0 | – | – | – |
| seedtopic | expr | 42 | 4 / 0 | – | 0 | 0 / 0 | – | – | – |
| seedtopic | expr | 43 | 3 / 0 | – | 0 | 0 / 0 | – | – | – |
| seedtopic | expr | 44 | 2 / 0 | – | 0 | 1 / 1 | – | – | – |
| seedtopic | comp | 40 | 4 / 0 | – | 1 | 0 / 0 | – | – | – |
| seedtopic | comp | 41 | 5 / 2 | – | 0 | 0 / 0 | – | – | – |
| seedtopic | comp | 42 | 2 / 0 | – | 0 | 0 / 0 | – | – | – |
| seedtopic | comp | 43 | 3 / 0 | – | 0 | 0 / 0 | – | – | – |
| seedtopic | comp | 44 | 2 / 0 | – | 2 | 0 / 0 | – | – | – |
| seedtopic | depth | 40 | 4 / 0 | – | 1 | 1 / 1 | – | – | – |
| seedtopic | depth | 41 | 2 / 0 | – | 0 | 0 / 0 | – | – | – |
| seedtopic | depth | 42 | 3 / 0 | – | 0 | 1 / 1 | – | – | – |
| seedtopic | depth | 43 | 3 / 0 | – | 0 | 0 / 0 | – | – | – |
| seedtopic | depth | 44 | 3 / 0 | – | 0 | 0 / 0 | – | – | – |
| seedtopic | contact_4 | 40 | 3 / 0 | 3.63 (0.28) | 0 | 0 / 0 | 2.42 | 0.76 | 0.34 |
| seedtopic | contact_4 | 41 | 2 / 0 | 3.11 (0.46) | 0 | 0 / 0 | 1.29 | 0.86 | 0.36 |
| seedtopic | contact_4 | 42 | 3 / 0 | 3.23 (0.45) | 0 | 0 / 0 | 0.65 | 0.85 | 0.33 |
| seedtopic | contact_4 | 43 | 3 / 0 | 1.75 (0.88) | 0 | 0 / 0 | 2.40 | 0.74 | 0.38 |
| seedtopic | contact_4 | 44 | 3 / 0 | 1.81 (0.98) | 0 | 0 / 0 | 1.65 | 0.91 | 0.41 |
| seedtopic | contact_16 | 40 | 4 / 0 | 7.33 (7.4e-05) | 0 | 0 / 0 | 4.17 | 1.00 | 0.47 |
| seedtopic | contact_16 | 41 | 4 / 1 | 6.29 (0.00061) | 0 | 0 / 0 | 4.09 | 0.98 | 0.45 |
| seedtopic | contact_16 | 42 | 5 / 0 | 7.23 (8.8e-05) | 0 | 1 / 0 | 5.39 | 1.00 | 0.43 |
| seedtopic | contact_16 | 43 | 3 / 0 | 6.41 (0.00069) | 0 | 0 / 0 | 4.73 | 1.00 | 0.54 |
| seedtopic | contact_16 | 44 | 5 / 1 | 6.38 (0.00074) | 0 | 0 / 0 | 4.61 | 1.00 | 0.48 |
| seedtopic | contact_64 | 40 | 4 / 0 | 10.37 (2e-07) | 0 | 2 / 1 | 7.86 | 1.00 | 0.50 |
| seedtopic | contact_64 | 41 | 3 / 0 | 8.58 (4.2e-06) | 0 | 2 / 1 | 6.64 | 1.00 | 0.48 |
| seedtopic | contact_64 | 42 | 5 / 1 | 11.27 (1.8e-08) | 0 | 1 / 0 | 9.47 | 1.00 | 0.43 |
| seedtopic | contact_64 | 43 | 4 / 0 | 8.70 (3.3e-06) | 0 | 1 / 0 | 7.87 | 1.00 | 0.58 |
| seedtopic | contact_64 | 44 | 4 / 0 | 9.05 (1.5e-06) | 0 | 2 / 1 | 8.18 | 1.00 | 0.50 |
| model_free | null | 40 | 2 / 0 | – | 0 | 0 / 0 | – | – | – |
| model_free | null | 41 | 0 / 0 | – | 0 | 0 / 0 | – | – | – |
| model_free | null | 42 | 2 / 0 | – | 0 | 0 / 0 | – | – | – |
| model_free | null | 43 | 1 / 1 | – | 0 | 0 / 0 | – | – | – |
| model_free | null | 44 | 3 / 0 | – | 0 | 1 / 1 | – | – | – |
| model_free | expr | 40 | 2 / 0 | – | 0 | 0 / 0 | – | – | – |
| model_free | expr | 41 | 1 / 0 | – | 0 | 0 / 0 | – | – | – |
| model_free | expr | 42 | 1 / 0 | – | 0 | 0 / 0 | – | – | – |
| model_free | expr | 43 | 0 / 0 | – | 0 | 0 / 0 | – | – | – |
| model_free | expr | 44 | 2 / 0 | – | 0 | 1 / 1 | – | – | – |
| model_free | comp | 40 | 1 / 0 | – | 0 | 0 / 0 | – | – | – |
| model_free | comp | 41 | 1 / 0 | – | 0 | 0 / 0 | – | – | – |
| model_free | comp | 42 | 1 / 0 | – | 0 | 0 / 0 | – | – | – |
| model_free | comp | 43 | 0 / 0 | – | 0 | 0 / 0 | – | – | – |
| model_free | comp | 44 | 3 / 1 | – | 0 | 0 / 0 | – | – | – |
| model_free | depth | 40 | 3 / 1 | – | 0 | 0 / 0 | – | – | – |
| model_free | depth | 41 | 1 / 0 | – | 0 | 0 / 0 | – | – | – |
| model_free | depth | 42 | 2 / 0 | – | 0 | 0 / 0 | – | – | – |
| model_free | depth | 43 | 1 / 0 | – | 0 | 0 / 0 | – | – | – |
| model_free | depth | 44 | 1 / 0 | – | 0 | 0 / 0 | – | – | – |
| model_free | contact_4 | 40 | 2 / 0 | 1.17 (0.95) | 1 | 0 / 0 | 2.30 | 0.52 | 0.17 |
| model_free | contact_4 | 41 | 0 / 0 | 1.17 (0.87) | 1 | 0 / 0 | 1.05 | 0.56 | 0.25 |
| model_free | contact_4 | 42 | 1 / 0 | 2.10 (0.91) | 0 | 0 / 0 | -0.10 | 0.79 | 0.31 |
| model_free | contact_4 | 43 | 0 / 0 | -0.42 (0.98) | 0 | 0 / 0 | 1.00 | 0.47 | 0.30 |
| model_free | contact_4 | 44 | 3 / 0 | 1.42 (0.95) | 0 | 0 / 0 | 1.69 | 0.73 | 0.37 |
| model_free | contact_16 | 40 | 3 / 0 | 3.17 (0.71) | 0 | 0 / 0 | 2.72 | 1.00 | 0.48 |
| model_free | contact_16 | 41 | 0 / 0 | 1.13 (0.91) | 0 | 0 / 0 | 0.95 | 0.97 | 0.47 |
| model_free | contact_16 | 42 | 3 / 0 | 3.74 (0.2) | 0 | 0 / 0 | 1.08 | 1.00 | 0.43 |
| model_free | contact_16 | 43 | 2 / 0 | 3.46 (0.26) | 0 | 0 / 0 | 1.82 | 0.94 | 0.54 |
| model_free | contact_16 | 44 | 0 / 0 | 3.83 (0.44) | 0 | 0 / 0 | 2.92 | 1.00 | 0.50 |
| model_free | contact_64 | 40 | 2 / 0 | 3.59 (0.61) | 0 | 0 / 0 | 2.70 | 1.00 | 0.51 |
| model_free | contact_64 | 41 | 1 / 0 | 2.37 (0.91) | 0 | 0 / 0 | 1.55 | 0.99 | 0.49 |
| model_free | contact_64 | 42 | 2 / 0 | 2.66 (0.87) | 0 | 0 / 0 | -0.10 | 1.00 | 0.44 |
| model_free | contact_64 | 43 | 2 / 0 | 4.89 (0.033) | 0 | 0 / 0 | 1.78 | 1.00 | 0.64 |
| model_free | contact_64 | 44 | 3 / 0 | 4.77 (0.03) | 0 | 1 / 1 | 2.92 | 1.00 | 0.50 |

## 4. Real data: xenium_pf (`tile_contact_real.py`)

Job 5974290, git `f4be739`. Input: 1,110,995 cells, 45 slides, 26 disease patients (35 slides)
and 9 control patients (10 slides), 47 cell types, 8 programs (`seeds_F1.json`). Tiling and the
locator are run per slide, because slides of one patient share coordinates. A patient's Delta is
the mean over that patient's slides. SeedTopic early-stopped at 254 of 800 epochs (size rule),
and 84.4% of edges were usable.

| Question, component | Tests | Calls |
|---|---|---|
| H, C | 1888 | 0 |
| H, C_nc (negative control) | 1885 | 0 |
| DvC, C | 509 | 0 |
| DvC, C_nc (negative control) | 510 | 0 |

Smallest p-values (none called):

| Question | Component | Sender | Receiver | Program | Patients | Effect | t | p | q |
|---|---|---|---|---|---|---|---|---|---|
| H | C | Monocytes/MDMs | SMCs/Pericytes | MHC-II | 8 | -0.0220 | -6.45 | 0.00035 | 0.37 |
| H | C | Activated Fibrotic FBs | Venous | MHC-II | 12 | 0.0212 | 5.00 | 0.00041 | 0.37 |
| H | C | Interstitial Macrophages | CD8+ T-cells | CCL | 22 | 0.0126 | 4.00 | 0.00064 | 0.37 |
| H | C | Alveolar FBs | B cells | SPP1 | 17 | -0.0429 | -4.14 | 0.00078 | 0.37 |
| H | C | Plasma | CD8+ T-cells | CEACAM | 16 | 0.0260 | 3.72 | 0.0021 | 0.75 |
| H | C_nc | CD4+ T-cells | Venous | CXCL | 23 | -0.0328 | -4.00 | 0.00061 | 0.84 |
| H | C_nc | Activated Fibrotic FBs | Interstitial Macrophages | FN1 | 18 | -0.0092 | -3.97 | 0.00099 | 0.84 |
| H | C_nc | CD4+ T-cells | Alveolar FBs | CCL | 26 | -0.0111 | -3.49 | 0.0018 | 0.84 |
| H | C_nc | Alveolar FBs | CD8+ T-cells | COLLAGEN | 26 | 0.0102 | 3.44 | 0.0020 | 0.84 |
| H | C_nc | Goblet | Basal | CXCL | 10 | 0.0223 | 3.71 | 0.0049 | 0.84 |
| DvC | C | Capillary | Alveolar FBs | CD86 | 33 | 0.0274 | 3.52 | 0.0018 | 0.43 |
| DvC | C | AT1 | Alveolar FBs | CEACAM | 20 | -0.0322 | -3.97 | 0.0023 | 0.43 |
| DvC | C | Capillary | Neutrophils | FN1 | 20 | 0.0274 | 3.53 | 0.0025 | 0.43 |
| DvC | C | AT2 | Capillary | MHC-II | 28 | -0.0359 | -3.19 | 0.0037 | 0.47 |
| DvC | C | Alveolar FBs | SMCs/Pericytes | COLLAGEN | 35 | 0.0155 | 3.06 | 0.0060 | 0.62 |
| DvC | C_nc | Interstitial Macrophages | Monocytes/MDMs | FN1 | 27 | 0.0318 | 3.87 | 0.0011 | 0.36 |
| DvC | C_nc | Venous | Alveolar FBs | CXCL | 33 | 0.0452 | 3.66 | 0.0023 | 0.36 |
| DvC | C_nc | Interstitial Macrophages | Interstitial Macrophages | FN1 | 35 | 0.0290 | 3.34 | 0.0025 | 0.36 |
| DvC | C_nc | AT1 | Capillary | FN1 | 21 | -0.0394 | -3.44 | 0.0028 | 0.36 |
| DvC | C_nc | Alveolar FBs | AT2 | FN1 | 33 | -0.0205 | -2.82 | 0.0091 | 0.74 |

**Interpretation.** Because the negative control is clean, this is an interpretable null: no
cell-type pair shows a consistent within-slide contact hotspot across the 26 disease patients
at the sensitivity validated in simulation. In simulation, the planted contact_16 hotspot
(mean true-cell Delta 0.016–0.022) was called in 5 of 5 seeds, and contact_4 (Delta
0.004–0.008) in 0 of 5. Hotspots weaker than contact_16 could exist and go undetected. The
other available datasets cannot support H, which needs at least 6 patients in the tested group:
hcc_pd1 has 4 responders and 3 non-responders, vhd_crc 3 and 2, cosmx_nsclc 5 patients, and
seqfish and slideseqv2 one sample each.

## 5. Power improvement attempt: more look-alike draws

### 5.1 Exploratory (seed 20 only)

`explore_power.py` (job 5975989) used the existing fit with two draws. It also tested filtering
the hypothesis family to the top-M cells by mean real share. That filter ranked the planted cell
334th–1109th of ~1320, so it dropped the true cell, and it was abandoned.

`explore_multidecoy.py` (job 5979516) used one fit with four draws, comparing denominators that
average 1, 2 or 4 draws. In this table, NC is the negative control built from further draws
(1 vs 1 or 2 vs 2; it isn't available for 4 draws). Bold marks a call the 1-draw setting does not
make.

| Scenario | Question | 1 draw | 2 draws | 4 draws |
|---|---|---|---|---|
| contact_4 | H true t (q) | 3.06 (0.571) | **4.87 (0.0178)** | **5.59 (0.0036)** |
| contact_4 | DvC true t (q) | 1.87 (0.976) | 3.65 (0.421) | 3.77 (0.619) |
| contact_16 | H true t (q) | 6.47 (5.9e-4) | 6.89 (2.1e-4) | 7.63 (3.7e-5) |
| contact_16 | DvC true t (q) | 4.56 (0.111) | **5.59 (0.0042)** | **6.28 (6.5e-4)** |
| contact_64 | H true t (q) | 9.67 (4.1e-7) | 9.72 (3.8e-7) | 8.95 (1.9e-6) |
| contact_64 | DvC true t (q) | 6.68 (0.0012) | 7.62 (1.5e-5) | 7.56 (1.2e-5) |
| null | H / DvC calls, false, NC | 2,0,0 / 0,0,0 | 3,0,0 / 1,1,0 | 3,0,– / 0,0,– |
| expr | H / DvC | 2,0,0 / 0,0,0 | 3,0,0 / 0,0,0 | 3,0,– / 0,0,– |
| comp | H / DvC | 3,0,0 / 0,0,0 | 4,0,0 / 0,0,0 | 5,1,– / 0,0,– |
| depth | H / DvC | 3,0,0 / 0,0,0 | 3,0,0 / 0,0,0 | 3,0,– / 0,0,– |
| contact_4 | H / DvC | 2,0,0 / 0,0,0 | 4,0,0 / 1,1,0 | 4,0,– / 0,0,– |
| contact_16 | H / DvC | 3,0,0 / 0,0,0 | 3,0,0 / 1,0,0 | 3,0,– / 1,0,– |
| contact_64 | H / DvC | 3,0,0 / 2,0,1 | 3,0,0 / 2,0,1 | 4,0,– / 2,0,– |

### 5.2 Pre-registered validation (`multidecoy_contact_study.py`, seeds 45–49): stopped for futility

Design: the same as section 3, but the denominator is the mean of draws 0 and 1, and the negative
control is the mean of draws 2 and 3 against it. The 1-draw contrasts from the same fit are
reported for a paired comparison. Criteria: V1 and V2 as before; V3, contact_4 true cell called
in ≥ 3 of 5 seeds; V4, at most 1 of 5 seeds with a negative-control H call per scenario. The
futility rule counted V1–V4.

Jobs 5980627–5980631, git `74951aa`; stopped at 27 of 35 runs (commit `f9b9006`). V3 closed
for both estimators: 0 of 3 contact_4 seeds called, so at most 2 of 5 were possible. model_free
also closed V2 (0 of 3). For SeedTopic, V1, V2 and V4 were all still open at the stop. The
futility rule included V3, so whether the 2-draw method is calibrated is *unresolved*, not
refuted. Finished runs are in `_backups/multidecoy_contact_stage1_partial_27runs/`.

Why seed 20 misled: contact_4 had a 1-draw t of 3.06–3.78 on seed 20. On seeds 40–44 it was
1.75–3.63, and on seeds 45, 46 and 49 it was 0.11–1.39. Choosing a power lever on one
exploratory seed overestimated its gain.

**Per run** (2 draws = primary arm; 1 draw = same fit, descriptive). Calls / false; true t (q);
NC = negative-control calls.

| Estimator | Scenario | Seed | 2 draws H calls / false | 2 draws H true t (q) | 2 draws H NC | 2 draws DvC calls / false | 2 draws DvC true t | 2 draws DvC NC | 1 draw H calls / false | 1 draw H true t (q) | 1 draw H NC | 1 draw DvC calls / false | 1 draw DvC true t | 1 draw DvC NC | Purity | Recall |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| seedtopic | null | 45 | 2 / 0 | – | 0 | 0 / 0 | – | 0 | 2 / 0 | – | 0 | 0 / 0 | – | 0 | – | – |
| seedtopic | null | 46 | 3 / 0 | – | 0 | 0 / 0 | – | 0 | 3 / 0 | – | 0 | 0 / 0 | – | 0 | – | – |
| seedtopic | null | 47 | 2 / 0 | – | 0 | 0 / 0 | – | 0 | 2 / 0 | – | 0 | 0 / 0 | – | 0 | – | – |
| seedtopic | null | 48 | 3 / 0 | – | 0 | 0 / 0 | – | 0 | 3 / 0 | – | 0 | 0 / 0 | – | 0 | – | – |
| seedtopic | null | 49 | 3 / 0 | – | 0 | 0 / 0 | – | 0 | 3 / 0 | – | 0 | 0 / 0 | – | 0 | – | – |
| seedtopic | expr | 45 | 4 / 1 | – | 0 | 0 / 0 | – | 0 | 2 / 0 | – | 0 | 0 / 0 | – | 0 | – | – |
| seedtopic | expr | 46 | 3 / 0 | – | 0 | 0 / 0 | – | 0 | 4 / 1 | – | 0 | 0 / 0 | – | 0 | – | – |
| seedtopic | expr | 47 | 2 / 0 | – | 0 | 0 / 0 | – | 0 | 2 / 0 | – | 0 | 0 / 0 | – | 0 | – | – |
| seedtopic | expr | 48 | 3 / 0 | – | 0 | 0 / 0 | – | 0 | 3 / 0 | – | 0 | 0 / 0 | – | 0 | – | – |
| seedtopic | expr | 49 | 4 / 0 | – | 0 | 0 / 0 | – | 0 | 4 / 0 | – | 0 | 0 / 0 | – | 0 | – | – |
| seedtopic | comp | 45 | 2 / 0 | – | 0 | 1 / 1 | – | 0 | 3 / 0 | – | 0 | 1 / 1 | – | 0 | – | – |
| seedtopic | comp | 46 | 3 / 0 | – | 0 | 0 / 0 | – | 0 | 3 / 0 | – | 0 | 0 / 0 | – | 0 | – | – |
| seedtopic | comp | 47 | 4 / 1 | – | 0 | 0 / 0 | – | 0 | 3 / 0 | – | 0 | 0 / 0 | – | 0 | – | – |
| seedtopic | comp | 48 | 3 / 0 | – | 0 | 0 / 0 | – | 0 | 3 / 0 | – | 0 | 0 / 0 | – | 0 | – | – |
| seedtopic | comp | 49 | 3 / 0 | – | 0 | 1 / 1 | – | 0 | 3 / 0 | – | 0 | 0 / 0 | – | 0 | – | – |
| seedtopic | depth | 45 | 3 / 0 | – | 0 | 0 / 0 | – | 0 | 3 / 0 | – | 0 | 0 / 0 | – | 0 | – | – |
| seedtopic | depth | 46 | 6 / 3 | – | 0 | 0 / 0 | – | 0 | 3 / 0 | – | 0 | 0 / 0 | – | 1 | – | – |
| seedtopic | depth | 47 | 3 / 0 | – | 0 | 0 / 0 | – | 0 | 4 / 1 | – | 0 | 0 / 0 | – | 1 | – | – |
| seedtopic | depth | 48 | 2 / 0 | – | 0 | 0 / 0 | – | 0 | 2 / 0 | – | 0 | 0 / 0 | – | 0 | – | – |
| seedtopic | depth | 49 | 3 / 0 | – | 0 | 0 / 0 | – | 0 | 3 / 0 | – | 0 | 0 / 0 | – | 0 | – | – |
| seedtopic | contact_4 | 45 | 3 / 0 | 0.52 (0.98) | 0 | 0 / 0 | 1.12 | 0 | 3 / 0 | 0.11 (0.99) | 0 | 0 / 0 | 0.62 | 0 | 0.77 | 0.35 |
| seedtopic | contact_4 | 46 | 3 / 0 | 1.60 (0.99) | 0 | 0 / 0 | 1.48 | 0 | 3 / 0 | 1.22 (0.97) | 0 | 0 / 0 | 1.12 | 0 | 0.90 | 0.32 |
| seedtopic | contact_4 | 49 | 3 / 0 | 1.34 (0.95) | 0 | 0 / 0 | 0.35 | 0 | 3 / 0 | 1.39 (0.93) | 0 | 0 / 0 | 0.54 | 0 | 0.72 | 0.29 |
| seedtopic | contact_16 | 46 | 4 / 0 | 6.04 (0.00085) | 0 | 0 / 0 | 3.95 | 0 | 4 / 0 | 6.27 (0.00048) | 0 | 0 / 0 | 4.18 | 1 | 1.00 | 0.42 |
| seedtopic | contact_16 | 47 | 5 / 0 | 4.97 (0.013) | 0 | 0 / 0 | 3.61 | 0 | 2 / 0 | 4.44 (0.069) | 0 | 0 / 0 | 4.09 | 0 | 0.97 | 0.45 |
| seedtopic | contact_16 | 49 | 4 / 0 | 7.41 (6.1e-05) | 0 | 1 / 1 | 4.40 | 1 | 4 / 0 | 6.35 (0.00081) | 0 | 0 / 0 | 3.98 | 0 | 1.00 | 0.49 |
| seedtopic | contact_64 | 45 | 5 / 0 | 11.94 (1.1e-08) | 0 | 2 / 1 | 9.80 | 0 | 4 / 0 | 9.64 (8.8e-07) | 0 | 2 / 1 | 8.63 | 0 | 1.00 | 0.48 |
| model_free | null | 45 | 2 / 0 | – | 0 | 0 / 0 | – | 0 | 2 / 0 | – | 0 | 0 / 0 | – | 0 | – | – |
| model_free | null | 46 | 1 / 0 | – | 0 | 0 / 0 | – | 0 | 1 / 0 | – | 0 | 0 / 0 | – | 0 | – | – |
| model_free | null | 47 | 1 / 0 | – | 0 | 0 / 0 | – | 0 | 0 / 0 | – | 0 | 0 / 0 | – | 0 | – | – |
| model_free | null | 48 | 2 / 0 | – | 0 | 0 / 0 | – | 0 | 0 / 0 | – | 0 | 0 / 0 | – | 0 | – | – |
| model_free | null | 49 | 3 / 0 | – | 0 | 0 / 0 | – | 0 | 1 / 0 | – | 0 | 0 / 0 | – | 1 | – | – |
| model_free | expr | 45 | 3 / 0 | – | 0 | 0 / 0 | – | 0 | 2 / 0 | – | 0 | 0 / 0 | – | 0 | – | – |
| model_free | expr | 46 | 3 / 0 | – | 0 | 0 / 0 | – | 0 | 1 / 0 | – | 0 | 0 / 0 | – | 0 | – | – |
| model_free | expr | 47 | 1 / 0 | – | 0 | 0 / 0 | – | 0 | 0 / 0 | – | 0 | 0 / 0 | – | 0 | – | – |
| model_free | expr | 48 | 2 / 0 | – | 0 | 0 / 0 | – | 0 | 0 / 0 | – | 0 | 0 / 0 | – | 0 | – | – |
| model_free | expr | 49 | 3 / 0 | – | 0 | 1 / 1 | – | 0 | 0 / 0 | – | 0 | 0 / 0 | – | 0 | – | – |
| model_free | comp | 45 | 3 / 0 | – | 0 | 0 / 0 | – | 0 | 3 / 0 | – | 0 | 0 / 0 | – | 1 | – | – |
| model_free | comp | 46 | 1 / 0 | – | 0 | 0 / 0 | – | 0 | 3 / 1 | – | 0 | 0 / 0 | – | 0 | – | – |
| model_free | comp | 47 | 1 / 0 | – | 0 | 0 / 0 | – | 0 | 1 / 0 | – | 0 | 0 / 0 | – | 0 | – | – |
| model_free | comp | 48 | 2 / 0 | – | 0 | 0 / 0 | – | 0 | 2 / 0 | – | 0 | 0 / 0 | – | 0 | – | – |
| model_free | comp | 49 | 3 / 0 | – | 0 | 0 / 0 | – | 0 | 0 / 0 | – | 0 | 0 / 0 | – | 0 | – | – |
| model_free | depth | 45 | 3 / 0 | – | 0 | 0 / 0 | – | 0 | 3 / 0 | – | 0 | 0 / 0 | – | 0 | – | – |
| model_free | depth | 46 | 4 / 1 | – | 0 | 0 / 0 | – | 0 | 2 / 0 | – | 0 | 0 / 0 | – | 0 | – | – |
| model_free | depth | 47 | 1 / 0 | – | 0 | 0 / 0 | – | 0 | 0 / 0 | – | 0 | 0 / 0 | – | 0 | – | – |
| model_free | depth | 48 | 0 / 0 | – | 0 | 0 / 0 | – | 0 | 0 / 0 | – | 0 | 0 / 0 | – | 0 | – | – |
| model_free | depth | 49 | 3 / 0 | – | 0 | 0 / 0 | – | 0 | 2 / 0 | – | 0 | 0 / 0 | – | 0 | – | – |
| model_free | contact_4 | 45 | 3 / 0 | -0.10 (0.99) | 0 | 0 / 0 | -1.51 | 0 | 3 / 0 | 0.07 (0.99) | 0 | 0 / 0 | -1.45 | 0 | 0.74 | 0.36 |
| model_free | contact_4 | 46 | 2 / 0 | 3.19 (0.82) | 0 | 0 / 0 | 2.26 | 0 | 2 / 0 | 1.88 (0.85) | 0 | 0 / 0 | 1.70 | 0 | 0.70 | 0.27 |
| model_free | contact_4 | 49 | 4 / 1 | 0.57 (0.95) | 0 | 0 / 0 | 1.26 | 0 | 2 / 0 | 1.04 (0.93) | 0 | 0 / 0 | 1.03 | 1 | 0.66 | 0.27 |
| model_free | contact_16 | 46 | 3 / 0 | 3.03 (0.89) | 0 | 0 / 0 | 2.41 | 0 | 2 / 0 | 2.78 (0.77) | 0 | 0 / 0 | 2.15 | 0 | 1.00 | 0.39 |
| model_free | contact_16 | 47 | 1 / 0 | 2.51 (0.84) | 0 | 0 / 0 | 3.17 | 0 | 1 / 0 | 1.68 (0.89) | 0 | 0 / 0 | 2.71 | 0 | 0.97 | 0.47 |
| model_free | contact_16 | 49 | 3 / 0 | 2.97 (0.57) | 0 | 0 / 0 | 1.95 | 0 | 4 / 1 | 2.71 (0.79) | 0 | 0 / 0 | 1.72 | 0 | 0.97 | 0.46 |
| model_free | contact_64 | 45 | 3 / 0 | 2.73 (0.85) | 0 | 0 / 0 | -0.57 | 0 | 4 / 1 | 2.70 (0.95) | 0 | 0 / 0 | -0.88 | 0 | 1.00 | 0.49 |

Not run (killed by the futility stop): contact_4 s47, s48; contact_16 s45, s48; contact_64
s46–s49.

## 6. Limitations and lessons

- **Detection limit.** contact_4 (true-cell Delta ~0.004–0.008, a quarter of contact_16's
  0.016–0.022) is not detected with 26 disease patients by any variant tried. Real hotspots of
  that size would be missed.
- **Single-seed tuning overstates gains.** The two-draw gain on seed 20 did not reproduce. Future
  levers should be screened on more than one exploratory seed before pre-registration.
- **Futility rules should mirror the decision.** The two-draw study's futility rule counted the
  power criterion (V3), even though usability on real data needed only V1, V2 and V4. That stopped
  the study before its calibration could be judged. Future pre-registrations should state
  futility over the criteria that gate the decision.
- **SeedTopic vs model-free.** Across every stage, the SeedTopic program share located and
  detected the planted hotspot (contact_16 H t 6.3–7.3 on seeds 40–44); the library-normalised
  model-free score did not (t 1.1–3.8). With the oracle region, SeedTopic's t was about twice
  model_free's (9.93 vs 5.15).
- **Scope.** Simulation is one planted pair and program in one tissue geometry (crops of
  xenium_pf coordinates). Real data covers one dataset; the others lack enough patients per
  group.

## Files

| Item | Path |
|---|---|
| Validated method, stage 1 | `tile_contact_study.py`, `summarize_tile_contact.py`, `results_tile_contact/summary/STAGE1.md` |
| Real data | `tile_contact_real.py`, `results_tile_contact_real/xenium_pf/` |
| Two-draw study (stopped) | `multidecoy_contact_study.py`, `summarize_multidecoy_contact.py`, `results_multidecoy_contact/summary/STAGE1.md`, `_backups/multidecoy_contact_stage1_partial_27runs/` |
| Count-splitting study (stopped) | `split_contact_study.py`, `_backups/split_contact_stage1_partial_30runs/` |
| Exploratory (seed 20) | `explore_tile_split.py`, `explore_tile_full.py`, `explore_locate_diag.py`, `explore_power.py`, `explore_multidecoy.py`; logs in `results_explore_split/` |
| Tests | `tests_ext/test_tile_contact_study.py`, `tests_ext/test_tile_contact_real.py`, `tests_ext/test_multidecoy_contact_study.py` |
