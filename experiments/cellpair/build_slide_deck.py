"""Build a self-contained, human-readable HTML slide deck reporting the SeedTopic Cell-Pair
Communication Topics + Harmonics CSNs + FineST Visium HD study.

Embeds all 4 real-data figures as base64 data URIs and includes custom inline SVG diagrams
for the framework, generative model, simplex de-compositionalization, and positioning.

Output:
  experiments/cellpair/results_cellpair_harmonics/SeedTopic_CellPair_CCC_Deck.html
"""
from __future__ import annotations

import base64
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE / "results_cellpair_harmonics"
FIG = RES / "figures"
OUT = RES / "SeedTopic_CellPair_CCC_Deck.html"


def b64_img(name: str) -> str:
    data = (FIG / name).read_bytes()
    return "data:image/png;base64," + base64.b64encode(data).decode("ascii")


def build_deck() -> str:
    img1 = b64_img("fig1_crc_harmonics_csn_validation.png")
    img2 = b64_img("fig2_xenium_pf_replication.png")
    img3 = b64_img("fig3_finest_visium_hd.png")
    img4 = b64_img("fig4_crc_spatial_csn_maps.png")

    html = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>SeedTopic Cell-Pair Communication Topics &amp; Harmonics CSNs — Project Report</title>
<style>
  :root {{
    --bg: #f6f8fb;
    --card: #ffffff;
    --ink: #162233;
    --muted: #52637a;
    --accent: #1d5fa7;
    --accent2: #0f8a6d;
    --warn: #c4511c;
    --red: #c0392b;
    --purple: #6b46c1;
    --border: #dce4ef;
    --soft: #eef4fb;
  }}
  * {{ box-sizing: border-box; }}
  html, body {{
    margin: 0; padding: 0; height: 100%; width: 100%;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    background: #101824; color: var(--ink); overflow: hidden;
  }}
  .deck {{
    position: relative; width: 100vw; height: 100vh;
    display: flex; align-items: center; justify-content: center;
  }}
  .slide {{
    display: none;
    width: min(1320px, 96vw);
    height: min(760px, 93vh);
    background: var(--bg);
    border-radius: 14px;
    box-shadow: 0 24px 64px rgba(0,0,0,0.45);
    padding: 32px 42px 44px 42px;
    flex-direction: column;
    overflow: hidden;
    position: relative;
  }}
  .slide.active {{ display: flex; }}
  .slide.title-slide {{
    background: linear-gradient(135deg, #0d2340 0%, #173e6e 55%, #125f6d 100%);
    color: #ffffff;
    justify-content: space-between;
  }}
  .header {{
    display: flex; justify-content: space-between; align-items: baseline;
    border-bottom: 2px solid var(--border); padding-bottom: 10px; margin-bottom: 16px;
  }}
  .header h2 {{
    margin: 0; font-size: 24px; color: var(--ink); letter-spacing: -0.3px;
  }}
  .tag {{
    font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.8px;
    padding: 4px 10px; border-radius: 999px; background: var(--soft); color: var(--accent);
    border: 1px solid #c7daf3;
  }}
  .tag.green {{ background: #e6f6f1; color: var(--accent2); border-color: #b5e4d6; }}
  .tag.orange {{ background: #fdf0e8; color: var(--warn); border-color: #f4cfb8; }}
  .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 18px; flex: 1; min-height: 0; }}
  .grid-3 {{ display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 16px; flex: 1; min-height: 0; }}
  .grid-12 {{ display: grid; grid-template-columns: 0.92fr 1.28fr; gap: 18px; flex: 1; min-height: 0; }}
  .card {{
    background: var(--card); border: 1px solid var(--border); border-radius: 10px;
    padding: 14px 16px; display: flex; flex-direction: column; min-height: 0;
  }}
  .card h3 {{ margin: 0 0 8px 0; font-size: 14.5px; color: var(--accent); }}
  .card.green h3 {{ color: var(--accent2); }}
  .card.warn h3 {{ color: var(--warn); }}
  .card.purple h3 {{ color: var(--purple); }}
  .card p, .card li {{ font-size: 12.6px; line-height: 1.44; margin: 0 0 6px 0; color: var(--ink); }}
  .card ul {{ margin: 0; padding-left: 18px; }}
  .kpi-row {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-top: 14px; }}
  .kpi {{
    background: rgba(255,255,255,0.11); border: 1px solid rgba(255,255,255,0.22);
    border-radius: 10px; padding: 14px 16px;
  }}
  .kpi .num {{ font-size: 28px; font-weight: 800; color: #7ef2d4; line-height: 1.1; }}
  .kpi .lbl {{ font-size: 12px; color: #dbe9f8; margin-top: 4px; line-height: 1.3; }}
  .kpi-light {{
    background: var(--card); border: 1px solid var(--border); border-left: 4px solid var(--accent);
    border-radius: 8px; padding: 10px 12px;
  }}
  .kpi-light.green {{ border-left-color: var(--accent2); }}
  .kpi-light.orange {{ border-left-color: var(--warn); }}
  .kpi-light .num {{ font-size: 20px; font-weight: 800; color: var(--ink); }}
  .kpi-light .lbl {{ font-size: 11.3px; color: var(--muted); }}
  .fig-box {{
    background: #fff; border: 1px solid var(--border); border-radius: 10px;
    padding: 8px; display: flex; align-items: center; justify-content: center;
    min-height: 0; flex: 1; overflow: hidden;
  }}
  .fig-box img {{ max-width: 100%; max-height: 100%; object-fit: contain; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 11.4px; }}
  th, td {{ padding: 5px 7px; border-bottom: 1px solid var(--border); text-align: left; }}
  th {{ background: var(--soft); color: var(--ink); font-weight: 700; }}
  tr.hl {{ background: #e8f5ee; font-weight: 600; }}
  code {{
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 11.5px; background: #edf2f8; padding: 1px 5px; border-radius: 4px; color: #153e75;
  }}
  .formula {{
    background: #f2f6fc; border-left: 3px solid var(--accent);
    padding: 8px 12px; border-radius: 6px; font-family: ui-monospace, Menlo, monospace;
    font-size: 12px; color: #122b4a; margin: 6px 0;
  }}
  .footer {{
    position: absolute; bottom: 12px; left: 42px; right: 42px;
    display: flex; justify-content: space-between; align-items: center;
    font-size: 11px; color: var(--muted);
  }}
  .title-slide .footer {{ color: rgba(255,255,255,0.72); }}
  .nav {{
    position: fixed; bottom: 14px; right: 20px; z-index: 100;
    display: flex; gap: 8px; align-items: center;
    background: rgba(16,24,36,0.82); padding: 6px 10px; border-radius: 999px;
    border: 1px solid rgba(255,255,255,0.18); color: #fff; font-size: 12px;
  }}
  .nav button {{
    background: rgba(255,255,255,0.14); color: #fff; border: none; border-radius: 999px;
    padding: 4px 11px; cursor: pointer; font-weight: 600; font-size: 12px;
  }}
  .nav button:hover {{ background: rgba(255,255,255,0.28); }}
  .pill {{
    display: inline-block; padding: 2px 7px; border-radius: 999px; font-size: 10.5px; font-weight: 700;
  }}
  .pill.ok {{ background: #dcf5e8; color: #0c6b4e; }}
  .pill.warn {{ background: #fdebd8; color: #a84300; }}
  .pill.info {{ background: #dfeefe; color: #144d8f; }}
  @media print {{
    html, body {{ overflow: visible; background: #fff; }}
    .nav {{ display: none; }}
    .deck {{ display: block; width: auto; height: auto; }}
    .slide {{ display: flex !important; page-break-after: always; width: 100%; height: 100vh; box-shadow: none; border-radius: 0; }}
  }}
</style>
</head>
<body>
<div class="deck" id="deck">

<!-- ==================== SLIDE 1: TITLE ==================== -->
<section class="slide title-slide active">
  <div style="display:flex; justify-content:space-between; align-items:center;">
    <span class="tag" style="background:rgba(255,255,255,0.15); color:#fff; border-color:rgba(255,255,255,0.3);">SeedTopic &times; Cell-Cell Communication</span>
    <span style="font-size:12px; color:#b9d4f2;">Project Summary &amp; Scientific Position &bull; Dec 2026</span>
  </div>
  <div style="margin:auto 0;">
    <h1 style="font-size:40px; line-height:1.15; margin:0 0 14px 0; font-weight:800; letter-spacing:-0.8px;">
      SeedTopic Cell-Pair Communication Topics<br/>
      <span style="color:#7ef2d4;">&amp; Harmonics Condition-Specific Niches</span>
    </h1>
    <p style="font-size:17px; line-height:1.5; color:#d8e8fa; max-width:940px; margin:0 0 24px 0;">
      Extending canonical SeedTopic from single cells to <strong>directional spatial cell pairs</strong>
      (<code>[L<sub>i</sub> ; R<sub>j</sub>]</code>), de-compositionalizing topic rates to eliminate simplex closure,
      integrating <strong>Harmonics</strong> for condition-specific communication niches, and benchmarking
      <strong>FineST</strong> super-resolution imputation across <strong>4 real spatial transcriptomics tracks</strong>
      (1.78M cells / spots).
    </p>
    <div class="kpi-row">
      <div class="kpi">
        <div class="num">105 vs 1</div>
        <div class="lbl">Positive LOPO-validated CRC sender&rarr;receiver pairs (<code>seedtopic_rate</code> vs <code>model_free</code>)</div>
      </div>
      <div class="kpi">
        <div class="num">5 / 5 CSNs</div>
        <div class="lbl">CRC Harmonics niches independently confirmed by NicheNet targets at <code>p &le; 0.0048</code></div>
      </div>
      <div class="kpi">
        <div class="num">710 vs 355</div>
        <div class="lbl">Positive LOPO-validated pulmonary fibrosis pairs on 1.11M-cell <code>xenium_pf</code> (35 pts)</div>
      </div>
      <div class="kpi">
        <div class="num">0.69 &rarr; 0.92</div>
        <div class="lbl">FineST 8&mu;m imputation lift on SeedTopic pair-matrix Pearson <em>r</em> vs measured 8&mu;m GT</div>
      </div>
    </div>
  </div>
  <div class="footer">
    <span>Canonical SeedTopic (unchanged core model) &bull; Commits <code>a605d6e</code>, <code>d49aee6</code>, <code>8c08449</code>, <code>ea6c5b6</code></span>
    <span>Slide 1 / 9 &bull; Use &larr; / &rarr; keys</span>
  </div>
</section>

<!-- ==================== SLIDE 2: WHY THIS PROBLEM IS HARD ==================== -->
<section class="slide">
  <div class="header">
    <h2>1. The Challenge: Why Previous CCC Approaches Failed &amp; What We Learned</h2>
    <span class="tag orange">Problem Diagnosis</span>
  </div>
  <div class="grid-2">
    <div class="card">
      <h3>Three Failure Modes We Diagnosed Empirically</h3>
      <svg viewBox="0 0 540 310" width="100%" style="margin:6px 0;">
        <!-- Box 1 -->
        <rect x="8" y="8" width="524" height="86" rx="8" fill="#fff5f5" stroke="#e3a0a0" stroke-width="1.4"/>
        <circle cx="34" cy="51" r="16" fill="#c0392b"/><text x="34" y="56" text-anchor="middle" fill="#fff" font-size="14" font-weight="700">1</text>
        <text x="64" y="30" fill="#8b1e16" font-size="13.5" font-weight="700">Raw Single-Cell LR Products (model_free) Suffer Extreme Sparsity</text>
        <text x="64" y="50" fill="#3b495a" font-size="11.5">At single-cell / 8&mu;m resolution, multiplying sparse L_i &times; R_j collapses signal-to-noise:</text>
        <text x="64" y="68" fill="#3b495a" font-size="11.5">&bull; Only 1/920 sender&rarr;receiver call in CRC; spatial Pearson collapses to 0.020 on FineST 8&mu;m.</text>
        <!-- Box 2 -->
        <rect x="8" y="108" width="524" height="88" rx="8" fill="#fff9ed" stroke="#e6c07b" stroke-width="1.4"/>
        <circle cx="34" cy="152" r="16" fill="#c4511c"/><text x="34" y="157" text-anchor="middle" fill="#fff" font-size="14" font-weight="700">2</text>
        <text x="64" y="130" fill="#8a380c" font-size="13.5" font-weight="700">1-Hop Local-Contact Nulls &amp; Receiver-Response E&times;R Were Over-Constrained</text>
        <text x="64" y="150" fill="#3b495a" font-size="11.5">&bull; 28.5&mu;m block-shuffled null subtracts real paracrine/ECM signalling (50&ndash;200&mu;m) &rarr; 0 calls.</text>
        <text x="64" y="168" fill="#3b495a" font-size="11.5">&bull; Single-cell E&times;R target effects (~0.01&ndash;0.02 SD) are ~10&times; below 7-patient detection limit.</text>
        <!-- Box 3 -->
        <rect x="8" y="210" width="524" height="90" rx="8" fill="#eef4fb" stroke="#9ec0e8" stroke-width="1.4"/>
        <circle cx="34" cy="255" r="16" fill="#1d5fa7"/><text x="34" y="260" text-anchor="middle" fill="#fff" font-size="14" font-weight="700">3</text>
        <text x="64" y="232" fill="#14457b" font-size="13.5" font-weight="700">Simplex Closure (&Sigma;&theta;=1) &amp; Smooth-Profile JSD Scale in Harmonics</text>
        <text x="64" y="252" fill="#3b495a" font-size="11.5">&bull; When MIF surges (+0.84 logFC) in CRC, &Sigma;&theta;=1 pushes 14 other pathways falsely negative.</text>
        <text x="64" y="270" fill="#3b495a" font-size="11.5">&bull; Raw 40-dim topic mixtures have median JSD&sup2;=0.054 &lt; Harmonics default 0.1 &rarr; 0 CSNs.</text>
      </svg>
    </div>
    <div class="card green">
      <h3>How Our Final Framework Solves All Three</h3>
      <ul style="margin-top:4px;">
        <li><strong>Condition-differential &amp; niche-level CCC (no destructive 1-hop subtraction):</strong> Compare <code>Disease/Tumor</code> vs <code>Control/Normal</code> tissue paired/unpaired across biological patients with Smyth/limma empirical-Bayes moderation and leave-one-patient-out (LOPO) replication.</li>
        <li><strong>SeedTopic NB denoising on directional cell-pair documents:</strong> Canonical SeedTopic pools evidence across all ligands &amp; receptors in each CellChat pathway, raising sensitivity <strong>2&times;&ndash;100&times;</strong> at the sender&rarr;receiver level.</li>
        <li><strong>De-compositionalizing the simplex:</strong>
          <ul>
            <li><code>seedtopic_rate = &theta;<sub>e,d</sub> &middot; edge_lr_rate<sub>e</sub></code> (NB expected pathway rate) removes simplex closure when total LR activity rises (<code>crc_wtx</code>, <code>xenium_pf</code>).</li>
            <li><code>seedtopic_mclr</code> (median-centered log-ratio) handles cohorts with mega-abundant parenchymal LR shifts (<code>hcc_pd1</code> liver <code>ApoA</code>).</li>
          </ul>
        </li>
        <li><strong>Power-sharpening (<code>p = 3</code>) per-cell communication profiles:</strong> Raises median pairwise JSD&sup2; from <code>0.054 &rarr; 0.421</code>, unlocking Harmonics' canonical <code>threshold = 0.1</code> to discover <strong>5/5 NicheNet-validated CRC communication niches</strong>.</li>
      </ul>
      <div class="kpi-light green" style="margin-top:auto;">
        <div class="num" style="font-size:15px;">Core Principle Preserved</div>
        <div class="lbl">Zero changes to core <code>seededntm/</code> code or canonical hyperparameters (<code>use_nb_obs=True</code>, <code>idf_lev_seed_spec</code>, <code>standard</code> prior).</div>
      </div>
    </div>
  </div>
  <div class="footer">
    <span>Evolution from contact-only &amp; E&times;R studies to condition-differential cell-pair topics + Harmonics CSNs</span>
    <span>Slide 2 / 9</span>
  </div>
</section>

<!-- ==================== SLIDE 3: END-TO-END FRAMEWORK DIAGRAM ==================== -->
<section class="slide">
  <div class="header">
    <h2>2. End-to-End Framework: SeedTopic Cell-Pair Topics + Harmonics CSNs</h2>
    <span class="tag">System Architecture</span>
  </div>
  <div class="card" style="flex:1; justify-content:center; padding:12px 16px;">
    <svg viewBox="0 0 1200 540" width="100%" height="100%">
      <defs>
        <marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="#3a5a80"/>
        </marker>
        <marker id="arrG" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="#0f8a6d"/>
        </marker>
      </defs>

      <!-- Stage 1: Spatial Tissue Graph -->
      <rect x="14" y="42" width="215" height="210" rx="10" fill="#eef5fd" stroke="#1d5fa7" stroke-width="2"/>
      <text x="121" y="68" text-anchor="middle" fill="#1d5fa7" font-size="14" font-weight="800">1. Spatial kNN Graph</text>
      <text x="121" y="86" text-anchor="middle" fill="#52637a" font-size="11">(k = 6 directed pairs per cell)</text>
      <!-- mini spatial graph -->
      <circle cx="82" cy="148" r="16" fill="#d62728" opacity="0.88"/><text x="82" y="152" text-anchor="middle" fill="#fff" font-size="11" font-weight="700">i</text>
      <circle cx="164" cy="126" r="14" fill="#1f77b4" opacity="0.88"/><text x="164" y="130" text-anchor="middle" fill="#fff" font-size="10.5" font-weight="700">j&#x2081;</text>
      <circle cx="172" cy="176" r="14" fill="#2ca02c" opacity="0.88"/><text x="172" y="180" text-anchor="middle" fill="#fff" font-size="10.5" font-weight="700">j&#x2082;</text>
      <circle cx="70" cy="204" r="12" fill="#9467bd" opacity="0.88"/><text x="70" y="208" text-anchor="middle" fill="#fff" font-size="10" font-weight="700">j&#x2083;</text>
      <line x1="98" y1="143" x2="148" y2="130" stroke="#1d5fa7" stroke-width="2" marker-end="url(#arr)"/>
      <line x1="97" y1="154" x2="156" y2="171" stroke="#1d5fa7" stroke-width="2" marker-end="url(#arr)"/>
      <line x1="80" y1="165" x2="73" y2="190" stroke="#1d5fa7" stroke-width="2" marker-end="url(#arr)"/>
      <text x="121" y="236" text-anchor="middle" fill="#162233" font-size="11">E = N &times; 6 edges (up to 6.67M)</text>

      <!-- Arrow 1->2 -->
      <line x1="229" y1="147" x2="262" y2="147" stroke="#3a5a80" stroke-width="2.4" marker-end="url(#arr)"/>

      <!-- Stage 2: Directional Edge Document -->
      <rect x="266" y="42" width="236" height="210" rx="10" fill="#ffffff" stroke="#1d5fa7" stroke-width="2"/>
      <text x="384" y="68" text-anchor="middle" fill="#1d5fa7" font-size="14" font-weight="800">2. Directional Pair Doc</text>
      <text x="384" y="86" text-anchor="middle" fill="#52637a" font-size="11">CellChatDB human LR units (&ge;1% det)</text>
      <!-- vector representation -->
      <rect x="284" y="106" width="96" height="44" rx="6" fill="#fde8e8" stroke="#d62728" stroke-width="1.4"/>
      <text x="332" y="125" text-anchor="middle" fill="#9b1c1c" font-size="12" font-weight="700">L_src(e)</text>
      <text x="332" y="141" text-anchor="middle" fill="#7a2c2c" font-size="10">Sender ligands</text>
      <rect x="388" y="106" width="96" height="44" rx="6" fill="#e5f0fc" stroke="#1d5fa7" stroke-width="1.4"/>
      <text x="436" y="125" text-anchor="middle" fill="#14457b" font-size="12" font-weight="700">R_dst(e)</text>
      <text x="436" y="141" text-anchor="middle" fill="#2b5585" font-size="10">Receiver receptors</text>
      <text x="384" y="175" text-anchor="middle" fill="#162233" font-size="11.5" font-weight="700">x_e = [ L_src(e) ; R_dst(e) ]</text>
      <text x="384" y="196" text-anchor="middle" fill="#52637a" font-size="11">Each pathway d seeded with</text>
      <text x="384" y="212" text-anchor="middle" fill="#52637a" font-size="11">cognate (L_g, R_g) feature indices</text>
      <text x="384" y="236" text-anchor="middle" fill="#0f8a6d" font-size="11" font-weight="700">Preserves sender &rarr; receiver polarity</text>

      <!-- Arrow 2->3 -->
      <line x1="502" y1="147" x2="535" y2="147" stroke="#3a5a80" stroke-width="2.4" marker-end="url(#arr)"/>

      <!-- Stage 3: Canonical SeedTopic -->
      <rect x="539" y="42" width="248" height="210" rx="10" fill="#edf7f3" stroke="#0f8a6d" stroke-width="2.2"/>
      <text x="663" y="68" text-anchor="middle" fill="#0f8a6d" font-size="14" font-weight="800">3. Canonical SeedTopic</text>
      <text x="663" y="86" text-anchor="middle" fill="#2c5e50" font-size="11">Negative Binomial Topic Model</text>
      <rect x="556" y="102" width="214" height="58" rx="6" fill="#ffffff" stroke="#9cd6c5"/>
      <text x="663" y="121" text-anchor="middle" fill="#162233" font-size="11.5" font-weight="700">idf_lev_seed_spec + standard prior</text>
      <text x="663" y="137" text-anchor="middle" fill="#52637a" font-size="10.5">use_nb_obs=True, enc=64, bs=8192</text>
      <text x="663" y="152" text-anchor="middle" fill="#52637a" font-size="10.5">lr=0.01, alpha=199, early_stop (&ge;50k)</text>
      <text x="663" y="185" text-anchor="middle" fill="#0b614c" font-size="12" font-weight="700">Output: &theta; &isin; &Delta;^(D-1)  [E &times; D]</text>
      <text x="663" y="206" text-anchor="middle" fill="#162233" font-size="11">Denoised pathway probability</text>
      <text x="663" y="222" text-anchor="middle" fill="#162233" font-size="11">on every directed cell pair e = (i&rarr;j)</text>

      <!-- Arrow 3->4 -->
      <line x1="787" y1="147" x2="820" y2="147" stroke="#3a5a80" stroke-width="2.4" marker-end="url(#arr)"/>

      <!-- Stage 4: De-compositionalize -->
      <rect x="824" y="42" width="360" height="210" rx="10" fill="#fff8f0" stroke="#c4511c" stroke-width="2"/>
      <text x="1004" y="68" text-anchor="middle" fill="#c4511c" font-size="14" font-weight="800">4. Breaking Simplex Closure</text>
      <text x="1004" y="86" text-anchor="middle" fill="#7a4424" font-size="11">Two principled non-compositional readouts</text>
      <rect x="842" y="102" width="324" height="60" rx="6" fill="#fff" stroke="#f0c8a8"/>
      <text x="854" y="121" fill="#1d5fa7" font-size="12" font-weight="800">A. NB-Rate: seedtopic_rate</text>
      <text x="854" y="138" fill="#162233" font-size="11">s_{e,d} = &theta;_{e,d} &times; (L_sum[i]+R_sum[j])/(lib[i]+lib[j])&middot;10&#x2074;</text>
      <text x="854" y="153" fill="#52637a" font-size="10.5">Allows multiple pathways to rise simultaneously; weights active edges</text>
      <rect x="842" y="172" width="324" height="64" rx="6" fill="#fff" stroke="#f0c8a8"/>
      <text x="854" y="191" fill="#6b46c1" font-size="12" font-weight="800">B. Median-CLR: seedtopic_mclr</text>
      <text x="854" y="208" fill="#162233" font-size="11">z_d = log(&mu;_d + &epsilon;_d) &minus; median_k log(&mu;_k + &epsilon;_k)</text>
      <text x="854" y="224" fill="#52637a" font-size="10.5">DESeq2-style centering; invariant to mega-abundant liver LR genes</text>

      <!-- Branching arrows down to Track A and Track B -->
      <path d="M 940 252 L 940 286 L 310 286 L 310 314" fill="none" stroke="#3a5a80" stroke-width="2.4" marker-end="url(#arr)"/>
      <path d="M 1060 252 L 1060 286 L 860 286 L 860 314" fill="none" stroke="#0f8a6d" stroke-width="2.4" marker-end="url(#arrG)"/>

      <!-- Output Track A: Differential CCC -->
      <rect x="24" y="318" width="560" height="202" rx="10" fill="#ffffff" stroke="#1d5fa7" stroke-width="2"/>
      <text x="304" y="344" text-anchor="middle" fill="#1d5fa7" font-size="14.5" font-weight="800">Track A: Patient-Level Differential CCC (Controlling Composition)</text>
      <text x="44" y="370" fill="#162233" font-size="12">&bull; Aggregate edge scores per <strong>(patient &times; condition &times; sender_ct &times; receiver_ct &times; pathway)</strong></text>
      <text x="44" y="392" fill="#162233" font-size="12">&bull; <strong>Smyth/limma EB moderated t-test</strong> across independent patients (paired or unpaired)</text>
      <text x="44" y="414" fill="#162233" font-size="12">&bull; Strict replication gate: <strong>BH FDR q &lt; 0.05</strong> AND <strong>Leave-One-Patient-Out (LOPO) p &lt; 0.05</strong></text>
      <rect x="44" y="432" width="520" height="70" rx="7" fill="#eef5fd" stroke="#bdd5f2"/>
      <text x="58" y="454" fill="#14457b" font-size="12" font-weight="700">Result:</text>
      <text x="114" y="454" fill="#162233" font-size="12">crc_wtx: <strong>105 pos LOPO pairs</strong> (vs 1 model_free) &mdash; MIF, COLLAGEN, ADGRG, FN1, MHC-II</text>
      <text x="58" y="476" fill="#162233" font-size="12">xenium_pf: <strong>710 pos LOPO pairs</strong> (vs 355 model_free) &mdash; MHC-II, CXCL, CCL, COLLAGEN, SPP1</text>
      <text x="58" y="494" fill="#52637a" font-size="11">Independent validation: NicheNet v2 downstream targets (strictly non-LR genes, paired across patients)</text>

      <!-- Output Track B: Harmonics CSNs -->
      <rect x="614" y="318" width="570" height="202" rx="10" fill="#ffffff" stroke="#0f8a6d" stroke-width="2"/>
      <text x="899" y="344" text-anchor="middle" fill="#0f8a6d" font-size="14.5" font-weight="800">Track B: Harmonics Condition-Specific Communication Niches (CSNs)</text>
      <text x="634" y="370" fill="#162233" font-size="12">&bull; Per-cell directional profile: <strong>p_i = [outgoing_D, incoming_D] &isin; &Delta;^(2D-1)</strong> (sums to 1)</text>
      <text x="634" y="392" fill="#162233" font-size="12">&bull; Power-sharpening <strong>p_i&#xB3; / &Sigma;p_i&#xB3;</strong> raises JSD&sup2; (0.054 &rarr; 0.421) to match Harmonics' <code>thr=0.1</code></text>
      <text x="634" y="414" fill="#162233" font-size="12">&bull; Joint Control (REF) vs Condition (CRC/Disease) hierarchical niche matching &rarr; Basic (B*) vs CSNs (R*)</text>
      <rect x="634" y="432" width="530" height="70" rx="7" fill="#e8f6f0" stroke="#a6decb"/>
      <text x="648" y="454" fill="#0b614c" font-size="12" font-weight="700">Result:</text>
      <text x="704" y="454" fill="#162233" font-size="12">crc_wtx: <strong>5/5 CSNs validated by NicheNet at p &le; 0.0048</strong> (vs 2/7 celltype_only)</text>
      <text x="648" y="476" fill="#162233" font-size="12">xenium_pf: <strong>26/26 patient-replicated</strong> fibrotic COLLAGEN CSN; hcc_pd1: <strong>4/4 R-replicated</strong> CSN</text>
      <text x="648" y="494" fill="#52637a" font-size="11">Discovers communication-active sub-niches invisible to cell-type composition alone (e.g. FN1 R3)</text>
    </svg>
  </div>
  <div class="footer">
    <span>Standalone scripts in <code>experiments/cellpair/</code> &bull; Zero modifications to core <code>seededntm/</code></span>
    <span>Slide 3 / 9</span>
  </div>
</section>

<!-- ==================== SLIDE 4: MODELING DEEP-DIVE ==================== -->
<section class="slide">
  <div class="header">
    <h2>3. Modeling Mechanics: Why NB-Rate, mCLR, and Sharpening Work</h2>
    <span class="tag">Method Details</span>
  </div>
  <div class="grid-3">
    <div class="card">
      <h3>A. Canonical SeedTopic on Edges</h3>
      <p>Each directed edge <code>e = (i &rarr; j)</code> is treated as a document over the concatenated LR vocabulary <code>V = n_L + n_R</code>:</p>
      <div class="formula">x_e = [ L_i , R_j ] &isin; &#x2115;^(n_L + n_R)<br/>x_e ~ NB( &Sigma;_d &theta;_{e,d} &beta;_d , r )</div>
      <ul>
        <li><strong>IDF-leverage seed specificity</strong> (<code>idf_lev_seed_spec</code>) weights pathway-specific ligands &amp; receptors above ubiquitous genes.</li>
        <li><strong>Standard topic prior</strong> (<code>temperature=0.8</code>, <code>base_alpha=199</code>) anchors each of the <code>D</code> topics to its exact CellChat pathway without topic collapse (&ge;3 features/topic verified).</li>
        <li><strong>Why it beats <code>model_free</code>:</strong> Even when one gene drops out on an edge, co-expressed pathway partners in <code>[L_i ; R_j]</code> keep <code>&theta;_{e,d}</code> stable.</li>
      </ul>
    </div>
    <div class="card warn">
      <h3>B. Breaking Simplex Closure</h3>
      <p>Because <code>&Sigma;_d &theta;_{e,d} = 1</code>, a strong surge in one pathway (<code>MIF</code> in CRC) mechanically lowers all unchanged pathways:</p>
      <svg viewBox="0 0 340 148" width="100%" style="margin:4px 0;">
        <text x="8" y="16" font-size="11" font-weight="700" fill="#52637a">Toy Example: pw0 &uarr;10&times;, pw1 &uarr;3&times;, pw2&ndash;4 unchanged</text>
        <!-- Simplex bars -->
        <text x="8" y="42" font-size="10.5" font-weight="700" fill="#c0392b">Simplex &theta;:</text>
        <rect x="85" y="30" width="90" height="14" fill="#d62728"/><text x="180" y="41" font-size="10" fill="#c0392b">pw0 +1.4</text>
        <rect x="85" y="48" width="18" height="12" fill="#e67e22"/><text x="108" y="58" font-size="10" fill="#a84300">pw1 +0.2 (compressed!)</text>
        <rect x="65" y="64" width="20" height="12" fill="#95a5a6"/><text x="90" y="74" font-size="10" fill="#52637a">pw2..4 &minus;0.9 (FALSE NEG!)</text>
        <line x1="85" y1="24" x2="85" y2="142" stroke="#333" stroke-width="1"/>
        <!-- NB-rate / mCLR bars -->
        <text x="8" y="102" font-size="10.5" font-weight="700" fill="#0f8a6d">NB-rate / mCLR:</text>
        <rect x="85" y="90" width="110" height="14" fill="#1d5fa7"/><text x="200" y="101" font-size="10" fill="#1d5fa7">pw0 +2.3 (exact!)</text>
        <rect x="85" y="108" width="52" height="12" fill="#0f8a6d"/><text x="142" y="118" font-size="10" fill="#0f8a6d">pw1 +1.1 (exact!)</text>
        <rect x="85" y="124" width="4" height="12" fill="#95a5a6"/><text x="94" y="134" font-size="10" fill="#0f8a6d">pw2..4 = 0.0 (0 false neg!)</text>
      </svg>
      <p style="margin-top:4px;"><strong>Rule of thumb:</strong> Use <code>seedtopic_rate</code> when total LR counts reflect communication load (<code>crc_wtx</code>, <code>xenium_pf</code>); use <code>seedtopic_mclr</code> when a parenchymal gene family shifts the denominator (<code>hcc_pd1</code>).</p>
    </div>
    <div class="card green">
      <h3>C. Calibrating Profiles for Harmonics</h3>
      <p>Harmonics clusters 2-hop spatial neighborhoods via Jensen&ndash;Shannon Divergence (<code>jsd_v2</code>, default <code>threshold = 0.1</code>) calibrated for discrete one-hot cell types.</p>
      <div class="formula">p_i = [ &Sigma;_{i&rarr;j} s_e , &Sigma;_{k&rarr;i} s_e ] / Z_i<br/>p&#x0303;_i = p_i&#xB3; / &Sigma;_m p_{i,m}&#xB3;</div>
      <table style="margin-top:6px;">
        <tr><th>Profile</th><th>Median JSD&sup2;</th><th>q90 JSD&sup2;</th><th>CRC CSNs</th></tr>
        <tr><td><code>seedtopic</code> raw</td><td>0.054</td><td>0.161</td><td>0 (at 0.1)</td></tr>
        <tr class="hl"><td><code>seedtopic</code> p=3</td><td>0.421</td><td>0.635</td><td>5 (5/5 valid)</td></tr>
        <tr><td><code>model_free</code> raw</td><td>0.581</td><td>0.693</td><td>0 (noise averages out)</td></tr>
      </table>
      <p style="margin-top:8px;"><strong>Why <code>model_free</code> still fails after smoothing:</strong> Single-cell noise averages toward the global mean over 20 neighbors, whereas SeedTopic is spatially coherent (2.1&ndash;2.9&times; higher Moran's I).</p>
    </div>
  </div>
  <div class="footer">
    <span>Unit-tested in <code>tests_ext/test_cellpair_harmonics_{study,unpaired}.py</code> &amp; <code>test_finest_cellpair_study.py</code> (8/8 passing)</span>
    <span>Slide 4 / 9</span>
  </div>
</section>

<!-- ==================== SLIDE 5: CRC DIFFERENTIAL & NICHENET ==================== -->
<section class="slide">
  <div class="header">
    <h2>4. Major Result 1 (<code>crc_wtx</code>): 105 LOPO-Validated CRC Pairs &amp; 5/5 CSNs</h2>
    <span class="tag green">555k Cells &bull; 3.33M Edges &bull; 7 Patients</span>
  </div>
  <div class="fig-box" style="flex:1.15;">
    <img src="{img1}" alt="crc_wtx Harmonics CSN Validation and Top LOPO-Validated Pairs" />
  </div>
  <div class="kpi-row" style="margin-top:10px;">
    <div class="kpi-light">
      <div class="num">105 vs 1</div>
      <div class="lbl">Positive LOPO-validated <code>CRC_vs_REF</code> pairs (<code>seedtopic_rate</code> vs <code>model_free</code>)</div>
    </div>
    <div class="kpi-light green">
      <div class="num">0 Neg Artifacts</div>
      <div class="lbl">Pathway-level <code>seedtopic_rate</code> removed all 14 false negatives of simplex <code>seedtopic_prop</code></div>
    </div>
    <div class="kpi-light green">
      <div class="num">5 / 5 (100%)</div>
      <div class="lbl"><code>seedtopic_rate_sharp3</code> Harmonics CSNs confirmed by NicheNet targets at <code>p &le; 0.0048</code></div>
    </div>
    <div class="kpi-light orange">
      <div class="num">6 / 6 Patients</div>
      <div class="lbl">Key axes replicate in every patient: <code>epi_prolif&rarr;T_CD4 MIF</code>, <code>CAF&rarr;plasma/fib COLLAGEN</code>, <code>mac&rarr;T_CD4 MHC-II</code></div>
    </div>
  </div>
  <div class="footer">
    <span>Source: <code>results_cellpair_harmonics/crc_wtx/REPORT.md</code> (commit <code>a605d6e</code>)</span>
    <span>Slide 5 / 9</span>
  </div>
</section>

<!-- ==================== SLIDE 6: CRC SPATIAL MAPS ==================== -->
<section class="slide">
  <div class="header">
    <h2>5. Major Result 2 (<code>crc_wtx</code>): Spatial Communication Niches vs Celltype-Only</h2>
    <span class="tag green">Spatial Validation &bull; B-1970164-01-04</span>
  </div>
  <div class="grid-12">
    <div class="card" style="justify-content:space-between;">
      <div>
        <h3>Why Communication Niches Beat Celltype-Only</h3>
        <table style="margin-top:6px;">
          <tr><th>CSN</th><th>CRC Share</th><th>Pts</th><th>Top Program</th><th>NicheNet <em>t</em> (<em>p</em>)</th></tr>
          <tr class="hl"><td>R0</td><td>21.2%</td><td>6/6</td><td><code>MIF</code> (epi_prolif)</td><td>+5.49 (0.0014)</td></tr>
          <tr class="hl"><td>R1</td><td>20.2%</td><td>5/6</td><td><code>MIF</code> (core)</td><td>+5.62 (0.0012)</td></tr>
          <tr class="hl"><td>R2</td><td>8.0%</td><td>5/6</td><td><code>CEACAM</code> (epi)</td><td>+5.98 (0.0009)</td></tr>
          <tr class="hl"><td>R3</td><td>4.3%</td><td>4/6</td><td><code>FN1</code> (interface)</td><td>+4.66 (0.0048)</td></tr>
          <tr class="hl"><td>R4</td><td>19.2%</td><td>5/6</td><td><code>COLLAGEN</code> (CAF)</td><td>+4.93 (0.0022)</td></tr>
        </table>
      </div>
      <div style="margin-top:10px;">
        <h3>Direct Comparison vs <code>celltype_only</code></h3>
        <ul>
          <li><strong>CAF stroma (<code>R4</code>):</strong> <code>celltype_only R5</code> lumps all CAFs together &rarr; NicheNet <code>COLLAGEN</code> <code>t=+1.01, p=0.179</code> (NS). SeedTopic <code>R4</code> isolates <em>actively signalling</em> CAFs &rarr; <strong><code>t=+4.93, p=0.0022</code></strong>!</li>
          <li><strong>Epithelial <code>CEACAM</code> (<code>R2</code>):</strong> <code>p=0.0009</code> vs <code>celltype_only R6</code> <code>p=0.080</code>.</li>
          <li><strong>Novel <code>FN1</code> interface (<code>R3</code>):</strong> Tumor&ndash;stroma boundary niche (<code>epi_stem 60% + CAF 7%</code>, <code>p=0.0048</code>) completely missed by <code>celltype_only</code>.</li>
        </ul>
      </div>
    </div>
    <div class="fig-box">
      <img src="{img4}" alt="CRC Spatial CSN Maps and NicheNet Target Activation" />
    </div>
  </div>
  <div class="footer">
    <span>Independent validation uses strictly non-LR NicheNet v2 downstream target genes (all 926 CellChat LR genes excluded)</span>
    <span>Slide 6 / 9</span>
  </div>
</section>

<!-- ==================== SLIDE 7: CROSS-COHORT REPLICATION ==================== -->
<section class="slide">
  <div class="header">
    <h2>6. Major Result 3: Cross-Cohort Replication (<code>xenium_pf</code> &amp; <code>hcc_pd1</code>)</h2>
    <span class="tag">1.11M Cells &bull; 35 PF Patients + 7 HCC Patients</span>
  </div>
  <div class="fig-box" style="flex:1.15;">
    <img src="{img2}" alt="xenium_pf Pathway and Sender-Receiver Replication" />
  </div>
  <div class="grid-2" style="flex:0.65; margin-top:10px;">
    <div class="card green" style="padding:10px 14px;">
      <h3><code>xenium_pf</code> (9 Control vs 26 Disease, 6.67M edges)</h3>
      <ul>
        <li><strong>Pathway level:</strong> <code>seedtopic_rate</code> recovers <strong>7/8 pathways UP &amp; LOPO-validated</strong> (<code>CCL</code>, <code>COLLAGEN</code>, <code>CXCL</code>, <code>MHC-II</code>, <code>CD86</code>, <code>SPP1</code>, <code>CEACAM</code>), fixing simplex negatives on <code>SPP1/CD86/CEACAM</code>.</li>
        <li><strong>Pair level:</strong> <strong>710</strong> positive LOPO-validated pairs (<strong>2&times; <code>model_free</code>'s 355</strong>), only 16 negative; hits <code>Monocytes/MDMs&rarr;CD4+ T MHC-II</code>, <code>SPP1+ Mac&rarr;MDM CXCL/FN1</code>, <code>Alveolar FB COLLAGEN</code>.</li>
        <li><strong>Harmonics CSN:</strong> Single <strong>26/26 patient-replicated</strong> fibrotic <code>COLLAGEN</code> niche (<code>min 15%</code> per patient).</li>
      </ul>
    </div>
    <div class="card purple" style="padding:10px 14px;">
      <h3><code>hcc_pd1</code> (Visium WTX, 3 NR vs 4 R) &mdash; Honest Diagnostic</h3>
      <ul>
        <li><strong>Harmonics CSN:</strong> <code>seedtopic_rate_sharp3</code> discovers a <strong>4/4 Responder-replicated</strong> <code>MHC-I / APP / SPP1</code> niche (62% of R spots, <code>min 24%</code>), while <code>celltype_only</code> finds <strong>0</strong> CSNs.</li>
        <li><strong>Important caveat caught:</strong> Hepatocyte <code>ApoA/COMPLEMENT</code> shifts total LR counts in <code>NR</code>, pulling <code>seedtopic_rate</code> globally negative.</li>
        <li><strong>Fix verified:</strong> <code>seedtopic_mclr</code> restores exact biological signs (<code>MHC-I +0.24</code>, <code>MHC-II +0.12</code>, <code>COLLAGEN +0.09</code>, <code>APP +0.15</code> UP; <code>ApoA &minus;0.84</code> DOWN).</li>
      </ul>
    </div>
  </div>
  <div class="footer">
    <span>Source: <code>results_cellpair_harmonics/{{xenium_pf,hcc_pd1}}/REPORT.md</code> (commit <code>8c08449</code>)</span>
    <span>Slide 7 / 9</span>
  </div>
</section>

<!-- ==================== SLIDE 8: FINEST VISIUM HD ==================== -->
<section class="slide">
  <div class="header">
    <h2>7. Major Result 4: FineST Super-Resolution Visium HD (<code>P2CRC</code>) Benchmark</h2>
    <span class="tag green">16&mu;m vs FineST 8&mu;m Imputed vs Measured 8&mu;m GT</span>
  </div>
  <div class="fig-box" style="flex:1.05;">
    <img src="{img3}" alt="FineST Visium HD P2CRC Benchmark" />
  </div>
  <div class="grid-3" style="flex:0.6; margin-top:10px;">
    <div class="card" style="padding:10px 14px;">
      <h3>1. FineST + SeedTopic Synergy</h3>
      <p>FineST 8&mu;m imputation lifts SeedTopic's sender&rarr;receiver matrix recovery vs measured 8&mu;m GT from <strong>0.687 &rarr; 0.919</strong> (<code>seedtopic_prop</code>) and <strong>0.753 &rarr; 0.845</strong> (<code>seedtopic_rate</code>), while <em>degrading</em> <code>model_free</code> (<code>0.827 &rarr; 0.769</code>).</p>
    </div>
    <div class="card green" style="padding:10px 14px;">
      <h3>2. Robustness on Sparse 8&mu;m Maps</h3>
      <p>Across 100k FineST 8&mu;m sub-spots, <code>model_free</code> spatial Pearson vs measured 8&mu;m collapses to <strong>0.020</strong>, whereas <code>seedtopic_prop</code> maintains <strong>0.444</strong> (<code>COLLAGEN &rho;=0.815</code>, <code>EGF &rho;=0.578</code>, <code>MIF &rho;=0.403</code>).</p>
    </div>
    <div class="card warn" style="padding:10px 14px;">
      <h3>3. Spatial Coherence &amp; Biology</h3>
      <p>SeedTopic achieves <strong>2.1&ndash;2.9&times; higher Moran's I</strong> at every resolution (<code>0.60&ndash;0.79</code> vs <code>0.21&ndash;0.37</code>) and far sharper Tumor vs CAF separation (<code>COLLAGEN d=&minus;2.43</code> vs <code>&minus;0.37</code>; <code>EGF d=+1.25</code> vs <code>+0.32</code>).</p>
    </div>
  </div>
  <div class="footer">
    <span>Matched P2CRC window, 862 LR genes, 13 shared pathways, 146 cell-type pairs &bull; Commit <code>d49aee6</code></span>
    <span>Slide 8 / 9</span>
  </div>
</section>

<!-- ==================== SLIDE 9: POSITION & NEXT STEPS ==================== -->
<section class="slide">
  <div class="header">
    <h2>8. New Findings, Current Position &amp; Path to Publication</h2>
    <span class="tag">Executive Synthesis</span>
  </div>
  <div class="grid-3">
    <div class="card green">
      <h3>New Findings &amp; Proven Strengths</h3>
      <ul>
        <li><strong>One unified model works for CCC:</strong> Canonical SeedTopic on directional <code>[L_i ; R_j]</code> cell pairs requires <em>zero</em> architecture or hyperparameter changes.</li>
        <li><strong>Massive denoising gain at cell-type-pair resolution:</strong> <strong>105 vs 1</strong> LOPO-validated CRC pairs and <strong>710 vs 355</strong> PF pairs, with 2&ndash;3&times; higher spatial coherence.</li>
        <li><strong>Communication niches beat cell-type niches:</strong> Power-sharpened SeedTopic profiles + Harmonics isolate actively signalling niches (<strong>5/5</strong> NicheNet-validated CRC CSNs at <code>p &le; 0.0048</code>, including the CAF <code>COLLAGEN</code> and <code>FN1</code> interface niches missed by <code>celltype_only</code>).</li>
        <li><strong>FineST synergy:</strong> SeedTopic turns noisy 8&mu;m imputed sub-spots into a <code>r = 0.919</code> recovery of measured 8&mu;m communication.</li>
      </ul>
    </div>
    <div class="card warn">
      <h3>Honest Caveats &amp; Boundaries</h3>
      <ul>
        <li><strong>Simplex closure must be handled explicitly:</strong> Raw <code>&theta;</code> should never be tested directly for condition differential without NB-rate scaling or median-CLR centering.</li>
        <li><strong><code>seedtopic_rate</code> vs <code>seedtopic_mclr</code>:</strong> <code>seedtopic_rate</code> excels when disease elevates total LR expression (<code>crc_wtx</code>, <code>xenium_pf</code>), but shifts if a dominant parenchymal gene family changes total LR share (<code>hcc_pd1</code> liver <code>ApoA</code>); <code>seedtopic_mclr</code> is immune to that shift and is now wired into both pipelines.</li>
        <li><strong>1-hop contact vs paracrine scale:</strong> This framework detects <em>niche/condition-differential</em> and <em>spatially localized</em> communication, not strict 1-hop physical-contact causality (which is underpowered at single-cell dropout rates).</li>
      </ul>
    </div>
    <div class="card">
      <h3>Position of Current Solution</h3>
      <div class="kpi-light green" style="margin-bottom:10px;">
        <div class="num" style="font-size:15px;">Status: Publication-Grade Prototype</div>
        <div class="lbl">All 4 real-tissue tracks, unit tests (8/8), reproducible scripts, and 4 figures committed on branch.</div>
      </div>
      <ul>
        <li><span class="pill ok">READY</span> <code>crc_wtx</code> (paired CRC/TVA/REF, 555k cells) + Harmonics CSNs + NicheNet + spatial maps.</li>
        <li><span class="pill ok">READY</span> <code>xenium_pf</code> (unpaired 35 pts, 1.11M cells) &amp; <code>hcc_pd1</code> (Visium WTX, 7 pts).</li>
        <li><span class="pill ok">READY</span> <code>finest_P2CRC</code> (16&mu;m vs FineST 8&mu;m vs 8&mu;m GT).</li>
        <li><span class="pill info">NEXT</span> Package Methods + Results manuscript section, add optional baseline comparison vs COMMOT / CellChat v2 on <code>crc_wtx</code> if reviewers ask.</li>
      </ul>
    </div>
  </div>
  <div class="footer">
    <span>Self-contained deck generated by <code>experiments/cellpair/build_slide_deck.py</code> &bull; Print to PDF supported (Ctrl/Cmd+P)</span>
    <span>Slide 9 / 9</span>
  </div>
</section>

</div>

<div class="nav">
  <button onclick="go(-1)">&larr; Prev</button>
  <span id="counter">1 / 9</span>
  <button onclick="go(1)">Next &rarr;</button>
</div>

<script>
  const slides = Array.from(document.querySelectorAll('.slide'));
  let idx = 0;
  function show(n) {{
    idx = (n + slides.length) % slides.length;
    slides.forEach((s, i) => s.classList.toggle('active', i === idx));
    document.getElementById('counter').textContent = (idx + 1) + ' / ' + slides.length;
  }}
  function go(d) {{ show(idx + d); }}
  document.addEventListener('keydown', e => {{
    if (e.key === 'ArrowRight' || e.key === ' ' || e.key === 'PageDown') {{ e.preventDefault(); go(1); }}
    else if (e.key === 'ArrowLeft' || e.key === 'PageUp') {{ e.preventDefault(); go(-1); }}
    else if (e.key === 'Home') {{ show(0); }}
    else if (e.key === 'End') {{ show(slides.length - 1); }}
  }});
</script>
</body>
</html>
"""
    return (html
            .replace("{{", "{").replace("}}", "}")
            .replace("{img1}", img1).replace("{img2}", img2)
            .replace("{img3}", img3).replace("{img4}", img4))


if __name__ == "__main__":
    OUT.write_text(build_deck(), encoding="utf-8")
    print(f"Wrote {OUT} ({OUT.stat().st_size / 1024:.1f} KB)")
