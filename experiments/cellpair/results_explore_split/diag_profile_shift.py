import sys, json, numpy as np
sys.path[:0] = ['.', '../..']
import comm_niche_study as cns
W = '_backups/comm_niche_stage1_partial_29runs/work/sim_contact_16_s20'
z = np.load(f'{W}/sim.npz'); meta = json.load(open(f'{W}/score.json'))
S = meta['info']['n_types']; D = 8; ct, unit, pl = z['ct'], z['unit'], z['planted']
role = cns.roles(unit); dis = role > 0; ctrl = role == 0
def jsd(p, q):
    p, q = p / p.sum(), q / q.sum(); m = (p + q) / 2
    f = lambda a: np.sum(a[a > 0] * np.log2(a[a > 0] / m[a > 0]))
    return 0.5 * f(p) + 0.5 * f(q)
s_c, r_c = meta['info']['type_pairs'][3]
print('planted pair types', meta['info']['type_names'][s_c], '->', meta['info']['type_names'][r_c])
hi = np.asarray(meta['info']['pathology'])[unit] >= 0.9
for est in ('seedtopic', 'model_free'):
    w = np.load(f'{W}/scores_{est}.npz')['real']
    P = cns.comm_profiles(z['src'], z['dst'], ct, w, len(ct), S)
    mean = lambda m: np.asarray(P[m].mean(0)).ravel()
    a, b = mean(pl & dis & hi), mean(pl & ctrl)
    planted_cols = [s_c * 0 + r_c * D + 3, S * D + s_c * D + 3]   # out: partner plasmablast prog3; in: partner fibroblast prog3
    print(f'\n{est}: JSD(planted niche, disease pathology>=0.9  vs  planted niche, controls) = {jsd(a, b):.4f}')
    print(f'  JSD(planted vs rest, within controls) = {jsd(b, mean(~pl & ctrl)):.4f}')
    # restricted to fibroblast senders: mass on the planted dim
    f_d, f_c = pl & dis & hi & (ct == s_c), pl & ctrl & (ct == s_c)
    col = r_c * D + 3
    print(f'  fibroblasts in niche: mass on (partner plasmablast, prog 3) disease {mean(f_d)[col]:.4f} vs control {mean(f_c)[col]:.4f}; '
          f'JSD of fibroblast profiles {jsd(mean(f_d), mean(f_c)):.4f}')
    pr = pl & dis & hi & (ct == r_c); pc = pl & ctrl & (ct == r_c); col2 = S * D + s_c * D + 3
    print(f'  plasmablasts in niche: mass on (partner fibroblast, prog 3, incoming) disease {mean(pr)[col2]:.4f} vs control {mean(pc)[col2]:.4f}')
    print(f'  share of niche cells that are fibroblast or plasmablast: {np.isin(ct[pl & dis], [s_c, r_c]).mean():.3f}')
    # within-type program shares: theta of F->P edges in niche
    e = pl[z['src']] & (ct[z['src']] == s_c) & (ct[z['dst']] == r_c)
    ed, ec = e & dis[z['src']] & hi[z['src']], e & ctrl[z['src']]
    sh = lambda m: (w[m] / np.maximum(w[m].sum(1, keepdims=True), 1e-12)).mean(0)
    print(f'  F->P niche edges: n disease-hi {ed.sum()}, n control {ec.sum()}; prog-3 share {sh(ed)[3]:.3f} vs {sh(ec)[3]:.3f}')
nd = json.load(open(f'{W}/niches_seedtopic.json'))
print('\nHarmonics (seedtopic):', nd['niches'], nd.get('basic_fallback'))
