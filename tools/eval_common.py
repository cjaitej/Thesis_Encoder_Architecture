"""
Shared helpers for tools/drift_test.py and tools/noise_test.py.

Re-uses the models / RF stage validated in tools/step_position_test.py (same
checkpoints, same RF per model: ResidualNav-Backbone its own, the competitors
the shared one, RoNIN-ResNet none) and adds what trajectory-level tests need:
velocity stream -> trajectory -> ATE / RTE, reconstructed exactly like
source/ronin_yolo26_baseline_plain.py (recon_traj_with_preds + compute_ate_rte).
"""
import csv
import os.path as osp
import sys

import numpy as np
import torch
from scipy.interpolate import interp1d

HERE = osp.dirname(osp.abspath(__file__))
REPO = osp.dirname(HERE)
sys.path.insert(0, HERE)
import step_position_test as spt  # noqa: E402  (also puts source/ on sys.path)
from data_glob_speed import GlobSpeedSequence, StridedSequenceDataset  # noqa: E402
from metric import compute_ate_rte  # noqa: E402

STRIDE, WIN, MODELS, read_list = spt.STRIDE, spt.WIN, spt.MODELS, spt.read_list
FS = 200                      # IMU rate, Hz
PRED_PER_MIN = FS * 60        # as in the pipeline: positions are interpolated back to 200 Hz


def add_common_args(p, default_out):
    keys = [m['key'] for m in MODELS]
    p.add_argument('--root', default=osp.join(REPO, 'data/seen_subjects_test_set'))
    p.add_argument('--list', default=osp.join(REPO, 'lists/list_test_seen.txt'))
    p.add_argument('--models', nargs='+', choices=keys, default=keys, help='default: all')
    p.add_argument('--ckpt', action='append', default=[], metavar='KEY=PATH',
                   help='override a model checkpoint, e.g. --ckpt resnet=output/train_ronin_resnet/checkpoints/checkpoint_30.pt')
    p.add_argument('--rf_own', default=osp.join(REPO, 'output/stage2_models_yolo26_eff/A_rf_corrector.joblib'))
    p.add_argument('--rf_shared', default=osp.join(REPO, 'output/rf_yolo26/rf_corrector.joblib'))
    p.add_argument('--own_alpha', type=float, default=None)
    p.add_argument('--own_clip', type=float, default=None)
    p.add_argument('--shared_alpha', type=float, default=None)
    p.add_argument('--shared_clip', type=float, default=None)
    p.add_argument('--rf_hist_window', type=int, default=50)
    p.add_argument('--out', default=osp.join(REPO, default_out))
    p.add_argument('--max_seqs', type=int, default=0, help='0 = all readable sequences')


def setup(a):
    """Load the selected models and RFs. Returns a dict used by streams()."""
    keys = [m['key'] for m in MODELS]
    over = dict(s.split('=', 1) for s in a.ckpt)
    bad = set(over) - set(keys)
    assert not bad, 'unknown --ckpt keys: %s' % sorted(bad)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    models = [m for m in MODELS if m['key'] in a.models]
    rfs = {}
    if any(m['rf'] == 'own' for m in models):
        rfs['own'] = spt.RFStage(a.rf_own, a.own_alpha, a.own_clip, a.rf_hist_window)
    if any(m['rf'] == 'shared' for m in models):
        rfs['shared'] = spt.RFStage(a.rf_shared, a.shared_alpha, a.shared_clip, a.rf_hist_window)
    net, variants, vinfo, meta = {}, [], {}, []
    print(f'{"model":22s} {"params":>10s}  checkpoint')
    for m in models:
        ck = over.get(m['key'], osp.join(REPO, m['ckpt']))
        net[m['key']] = m['build'](ck).eval().to(dev)
        n_par = sum(q.numel() for q in net[m['key']].parameters())
        ep = torch.load(ck, map_location='cpu', weights_only=False).get('epoch', '?')
        print(f'{m["label"]:22s} {n_par:10,d}  {ck} (epoch {ep})')
        variants.append(m['label'])
        vinfo[m['label']] = (m, False)
        meta.append(dict(label=m['label'], rf=None, checkpoint=ck, params=n_par))
        if m['rf']:
            variants.append(m['label'] + ' + RF')
            vinfo[m['label'] + ' + RF'] = (m, True)
            meta.append(dict(label=m['label'] + ' + RF', rf=m['rf'], checkpoint=ck, params=n_par))
    for k, r in rfs.items():
        print(f'RF ({k:6s}) {r.path}  [{r.desc}]  alpha={r.alpha} clip={r.clip}')
    split = 'unseen' if 'unseen' in a.root else 'seen'
    return dict(dev=dev, models=models, net=net, rfs=rfs, variants=variants, vinfo=vinfo, meta=meta, split=split,
                rf_info={k: dict(path=r.path, alpha=float(r.alpha), clip=None if r.clip is None else float(r.clip))
                         for k, r in rfs.items()})


def streams(S, x, feat_sp, ts_sp):
    """Velocity prediction stream (n_windows, 2) of every variant for window stack x."""
    out = {}
    for m in S['models']:
        pr = spt.predict(S['net'][m['key']], x, S['dev'])
        out[m['label']] = pr
        if m['rf']:
            out[m['label'] + ' + RF'] = S['rfs'][m['rf']](pr, feat_sp, ts_sp)
    return out


def load_sequence_full(root, name):
    """features (T+200, 6), targets (T, 2), timestamps (T+200,), gt positions (T+200, 2)."""
    ds = StridedSequenceDataset(GlobSpeedSequence, root, [name], None, step_size=STRIDE, window_size=WIN,
                                shuffle=False, grv_only=True, max_ori_error=20.0)
    return (ds.features[0].astype(np.float32), ds.targets[0].astype(np.float32), ds.ts[0],
            ds.gt_pos[0][:, :2].astype(np.float64))


def windows(feat, st):
    return np.stack([feat[s:s + WIN].T for s in st]).astype(np.float32)


def recon_traj(ts, st, preds, pos0):
    """Same as recon_traj_with_preds() in ronin_yolo26_baseline_plain.py, but takes arrays."""
    dts = np.mean(ts[st[1:]] - ts[st[:-1]])
    pos = np.zeros([preds.shape[0] + 2, 2])
    pos[0] = pos0
    pos[1:-1] = np.cumsum(preds[:, :2] * dts, axis=0) + pos0
    pos[-1] = pos[-2]
    ts_ext = np.concatenate([[ts[0] - 1e-06], ts[st], [ts[-1] + 1e-06]], axis=0)
    return interp1d(ts_ext, pos, axis=0)(ts)


def ate_rte(pos_pred, pos_gt):
    return compute_ate_rte(pos_pred, pos_gt, PRED_PER_MIN)


def pipeline_ate_rte(S, variant):
    """sequence -> (ate, rte) from the pipeline's own losses.csv for this variant, or None."""
    m, is_rf = S['vinfo'][variant]
    pat = m['ref'][2] if is_rf else m['ref'][1]
    if not pat:
        return None
    path = osp.join(REPO, m['ref'][0], pat.format(s=S['split']), 'losses.csv')
    if not osp.isfile(path):
        return None
    with open(path) as f:
        return {r[0]: (float(r[4]), float(r[5])) for r in list(csv.reader(f))[1:] if len(r) >= 6}


def self_check(S, used, ate, rte, tol=5e-3):
    """Compare my clean ATE/RTE per sequence with the pipeline's losses.csv. Returns {variant: max |diff|}."""
    out = {}
    w = max(len(v) for v in S['variants'])
    print('\nSelf-check: clean ATE / RTE vs the pipeline losses.csv (same sequences)')
    print(f'  {"variant":{w}s} {"mine ATE/RTE":>16s} {"pipeline":>16s} {"max |diff|":>11s}')
    for v in S['variants']:
        ref = pipeline_ate_rte(S, v)
        mine = f'{np.mean(ate[v]):.4f} / {np.mean(rte[v]):.4f}'
        if ref is None or not all(s in ref for s in used):
            print(f'  {v:{w}s} {mine:>16s} {"n/a":>16s}')
            continue
        pa = np.mean([ref[s][0] for s in used])
        pr = np.mean([ref[s][1] for s in used])
        diff = max(max(abs(ate[v][i] - ref[s][0]), abs(rte[v][i] - ref[s][1])) for i, s in enumerate(used))
        out[v] = float(diff)
        print(f'  {v:{w}s} {mine:>16s} {f"{pa:.4f} / {pr:.4f}":>16s} {diff:11.2e}'
              + ('' if diff < tol else '   <-- MISMATCH: check checkpoint / RF / data'))
    return out
