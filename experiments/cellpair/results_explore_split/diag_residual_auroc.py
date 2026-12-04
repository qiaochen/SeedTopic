import sys, json, numpy as np
from scipy import sparse
from sklearn.metrics import roc_auc_score
sys.path[:0] = ['.', '../..']
import comm_niche_study as cns
W = '_backups/comm_niche_stage1_partial_29runs/work/sim_contact_16_s20'
z = np.load(f'{W}/sim.npz'); meta = json.load(open(f'{W}/score.json'))
ct, unit, pl, src, dst = z['ct'], z['unit'], z['planted'], z['src'], z['dst']
N = len(ct); role = cns.roles(unit)
path = np.asarray(meta['info']['pathology'])[unit]
A = sparse.csr_matrix((np.ones(len(src)), (src, dst)), shape=(N, N)); A = ((A + A.T) > 0).astype(float)
A2 = A @ A + A + sparse.eye(N); A2.data[:] = 1; deg = np.asarray(A2.sum(1)).ravel()
smooth = lambda v: (A2 @ v) / deg
def share(w):
    t = w.sum(1, keepdims=True); return np.divide(w, t, out=np.zeros_like(w), where=t > 0)
dis_hi = (role > 0) & (path >= 0.65)
for est in ('seedtopic', 'model_free'):
    f = np.load(f'{W}/scores_{est}.npz')
    r, n = share(f['real'].astype(float)), share(f['null_local'].astype(float))
    for nm, x in (('raw share, program 3', r[:, 3]), ('contact residual (touching - look-alike), program 3', r[:, 3] - n[:, 3])):
        per_cell = np.bincount(src, weights=x, minlength=N) / np.maximum(np.bincount(src, minlength=N), 1)
        s = smooth(per_cell)
        auc = roc_auc_score(pl[dis_hi], s[dis_hi])
        auc_c = roc_auc_score(pl[role == 0], s[role == 0])
        print(f'{est:10s} {nm:55s} AUROC planted-niche vs rest: disease(path>=0.65) {auc:.3f} | controls {auc_c:.3f}')
