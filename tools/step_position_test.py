"""
Window-position sensitivity test for every model in the paper's Tables VI/VII:
LightTCN-1D, TinyCNN-1D, LLIO-Net, ResidualNav-Backbone (ours), ShuffleNetV2-1D,
MobileNetV2-1D and RoNIN-ResNet, each without and (where the paper has one) with RF.

All networks receive the identical input (6 channels x 200 samples = 1 s at
200 Hz). The RF is applied exactly as in the evaluation pipeline
(ronin_yolo26_baseline_plain.py): the backbone predicts at stride 10 along the
whole sequence, build_sequence_features() turns that prediction stream into the
18 RF features (rolling IMU statistics, change from the previous prediction,
time in sequence) and the corrector's residual is added with alpha / clip.
Which RF goes with which model is exactly as in the paper's runs:
    ResidualNav-Backbone : its own RF  output/stage2_models_yolo26_eff/A_rf_corrector.joblib
                           (fitted on its residuals; alpha 1.25, clip 0.25)
    the competitors      : ONE shared RF output/rf_yolo26/rf_corrector.joblib
                           (fitted on the 1.17M YOLOv26-1D backbone, NOT refitted;
                           alpha 1.0, clip 0.75)
    RoNIN-ResNet         : no RF

Test A -- controlled shift
    Circularly shift the content of EVERY window of the stride-10 stream by k
    samples (same IMU samples, the step now sits elsewhere), re-run the model
    (and the RF on the new prediction stream) and measure
        change(k) = || f(shifted) - f(original) ||            [m/s]
    No ground truth involved. The circular shift puts a seam in the window; it
    affects every variant equally. The RF's raw gyro/accel inputs (taken at the
    window start) are kept as in the original stream, so only the backbone's
    input changes.

Test B -- prediction consistency along the real sequence
    Compare predictions of windows `lag` samples apart (default 50/100/200 ms).
    True velocity is a 1 s average and barely moves over that span, so any
    prediction change beyond the true change is position sensitivity:
        drift(l)  = || P[t+l] - P[t] ||
        excess(l) = || (P[t+l] - P[t]) - (v[t+l] - v[t]) ||

Self-check -- for every variant the per-sequence stream MSE is compared with the
`avg` column of the pipeline's own losses.csv (same sequences); they must agree
to ~1e-5, otherwise a checkpoint / RF / data mismatch is flagged.

Outputs (in --out): results.json, shift_curve.csv, shift_curve.png, sequence_stats.csv

Run from the repo root:
    python tools/step_position_test.py                        # all models, seen subjects
    python tools/step_position_test.py --root data/unseen_subjects_test_set \
        --list lists/list_test_unseen.txt --out output/step_position_test/unseen
    python tools/step_position_test.py --models ours resnet    # subset
    python tools/step_position_test.py --ckpt resnet=output/train_ronin_resnet/checkpoints/checkpoint_30.pt
"""
import argparse
import csv
import json
import os
import os.path as osp
import sys

import numpy as np
import torch

REPO = osp.dirname(osp.dirname(osp.abspath(__file__)))
sys.path.insert(0, osp.join(REPO, 'source'))
import joblib  # noqa: E402
from data_glob_speed import GlobSpeedSequence, StridedSequenceDataset  # noqa: E402
from model_resnet1d import ResNet1D, BasicBlock1D, FCOutputModule  # noqa: E402
from model_yolo26_1d import YOLO26_1D_Efficient  # noqa: E402
from model_mobilenet1d import MobileNetV2_1D  # noqa: E402
from model_shufflenet1d import ShuffleNetV2_1D  # noqa: E402
from model_tinycnn1d import TinyCNN1D  # noqa: E402
from model_lighttcn1d import LightTCN1D  # noqa: E402
from model_llio1d import LLIO1D  # noqa: E402
from rf_utils import apply_rf_correction, build_sequence_features  # noqa: E402
from stage2_variants import load_corrector  # noqa: E402

WIN = 200            # samples per window (1 s at 200 Hz)
STRIDE = 10          # prediction stride used by training/evaluation and by the RF


def _load(model, ckpt):
    state = torch.load(ckpt, map_location='cpu', weights_only=False)['model_state_dict']
    model.load_state_dict(state)
    return model


def _plain(cls, **kw):
    return lambda ckpt: _load(cls(in_channels=6, num_outputs=2, dropout=0.2, **kw), ckpt)


def build_ours(ckpt):
    return _load(YOLO26_1D_Efficient(in_channels=6, num_outputs=2, base_ch=32, widths=(64, 128, 256),
                                     n_blocks=(1, 2, 2), dropout=0.5, use_attention=True, attn_heads=4,
                                     attn_dim=96, ffn_ratio=0.5, neck_fuse_dim=96, neck_out=192,
                                     stem_pool_stride=2), ckpt)


def build_resnet(ckpt):
    return _load(ResNet1D(6, 2, BasicBlock1D, [2, 2, 2, 2], base_plane=64, output_block=FCOutputModule,
                          kernel_size=3, fc_dim=512, in_dim=WIN // 32 + 1, dropout=0.2, trans_planes=128), ckpt)


# Ordered by parameter count, as in the paper's tables. `rf`: 'own' | 'shared' | None.
# `ref`: (pipeline results dir, no-RF folder pattern, +RF folder pattern) for the self-check.
MODELS = [
    dict(key='lighttcn', label='LightTCN-1D', build=_plain(LightTCN1D), rf='shared',
         ckpt='output/train_lighttcn/checkpoints/lighttcn_checkpoint_42.pt',
         ref=('output/test_lighttcn', '{s}', '{s}_rf')),
    dict(key='tinycnn', label='TinyCNN-1D', build=_plain(TinyCNN1D), rf='shared',
         ckpt='output/train_tinycnn/checkpoints/tinycnn_checkpoint_83.pt',
         ref=('output/test_tinycnn', '{s}', '{s}_rf')),
    dict(key='llio', label='LLIO-Net', build=_plain(LLIO1D, feature_dim=128), rf='shared',
         ckpt='output/train_llio128/checkpoints/checkpoint_99.pt',
         ref=('output/test_llio128', '{s}', '{s}_rf')),
    dict(key='ours', label='ResidualNav-Backbone', build=build_ours, rf='own',
         ckpt='output/yolo26_eff_adam_v1/checkpoints/checkpoint_59.pt',
         ref=('output/test_yolo26_eff', '{s}_base', '{s}_A_rf')),
    dict(key='shufflenet', label='ShuffleNetV2-1D', build=_plain(ShuffleNetV2_1D), rf='shared',
         ckpt='output/train_shufflenetv2/checkpoints/shufflenet_checkpoint_63.pt',
         ref=('output/test_shufflenetv2', '{s}', '{s}_rf')),
    dict(key='mobilenet', label='MobileNetV2-1D', build=_plain(MobileNetV2_1D, width_mult=0.9), rf='shared',
         ckpt='output/train_mobilenetv2_e100/checkpoints/checkpoint_48.pt',
         ref=('output/test_mobilenetv2_e100', '{s}', '{s}_rf')),
    dict(key='resnet', label='RoNIN-ResNet', build=build_resnet, rf=None,
         ckpt='ronin_resnet/checkpoint_gsn_latest.pt',
         ref=('output/test_resnet', '{s}', None)),
]


@torch.no_grad()
def predict(model, x, device, bs=4096):
    out = [model(torch.from_numpy(x[i:i + bs]).to(device)).cpu().numpy()
           for i in range(0, len(x), bs)]
    return np.concatenate(out)


def load_sequence(root, name):
    """features (T+200, 6), targets (T, 2), timestamps (T+200,) -- as the eval pipeline sees them."""
    ds = StridedSequenceDataset(GlobSpeedSequence, root, [name], None, step_size=STRIDE,
                                window_size=WIN, shuffle=False, grv_only=True, max_ori_error=20.0)
    return ds.features[0].astype(np.float32), ds.targets[0].astype(np.float32), ds.ts[0]


def read_list(path):
    with open(path) as f:
        return [s.strip().split(',')[0] for s in f if s.strip() and not s.startswith('#')]


class RFStage:
    """A Random Forest corrector applied to a prediction stream like the eval pipeline does.
    Accepts either a Stage-2 corrector (own RF) or a plain sklearn forest (the shared RF)."""

    def __init__(self, path, alpha, clip, hist_window):
        obj = joblib.load(path)
        self.stage2 = hasattr(obj, 'predict_residual')
        if self.stage2:
            obj = load_corrector(path, device='cpu')
        forest = getattr(obj, 'model', obj)
        # unpickling across scikit-learn versions can miss this attribute on old trees
        for o in [forest] + list(getattr(forest, 'estimators_', [])):
            if not hasattr(o, 'monotonic_cst'):
                o.monotonic_cst = None
        self.obj, self.path, self.hist = obj, path, hist_window
        if self.stage2:
            self.alpha = obj.best_alpha if alpha is None else alpha
            self.clip = obj.best_clip if clip is None else clip
            self.desc = obj.describe()
        else:
            self.alpha = 1.0 if alpha is None else alpha
            self.clip = 0.75 if clip is None else clip
            self.desc = 'sklearn %s, %d trees' % (type(obj).__name__, len(getattr(obj, 'estimators_', [])))

    def __call__(self, preds, feat_sparse, ts_sparse):
        X, names = build_sequence_features(preds, feat_sparse, ts_sparse, self.hist)
        if self.stage2:
            res = self.obj.predict_residual({'X': X, 'feature_names': names, 'pred': preds,
                                             'segments': [(0, preds.shape[0])]})
        else:
            res = self.obj.predict(X)
        return apply_rf_correction(preds, np.asarray(res, dtype=np.float32), alpha=self.alpha, residual_clip=self.clip)


def pipeline_avg(path):
    """sequence -> `avg` column of a pipeline losses.csv, or None"""
    if not osp.isfile(path):
        return None
    with open(path) as f:
        return {r[0]: float(r[3]) for r in list(csv.reader(f))[1:] if len(r) >= 4}


def main():
    keys = [m['key'] for m in MODELS]
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--root', default=osp.join(REPO, 'data/seen_subjects_test_set'))
    p.add_argument('--list', default=osp.join(REPO, 'lists/list_test_seen.txt'))
    p.add_argument('--models', nargs='+', choices=keys, default=keys, help='default: all')
    p.add_argument('--ckpt', action='append', default=[], metavar='KEY=PATH',
                   help='override a model checkpoint, e.g. --ckpt resnet=output/train_ronin_resnet/checkpoints/checkpoint_30.pt')
    p.add_argument('--rf_own', default=osp.join(REPO, 'output/stage2_models_yolo26_eff/A_rf_corrector.joblib'),
                   help='ResidualNav-Backbone\'s own RF (the one behind the paper +RF numbers)')
    p.add_argument('--rf_shared', default=osp.join(REPO, 'output/rf_yolo26/rf_corrector.joblib'),
                   help='the shared RF the competitors\' +RF numbers use')
    p.add_argument('--own_alpha', type=float, default=None, help='default: the corrector\'s tuned alpha (1.25)')
    p.add_argument('--own_clip', type=float, default=None, help='default: the corrector\'s tuned clip (0.25)')
    p.add_argument('--shared_alpha', type=float, default=None, help='default 1.0')
    p.add_argument('--shared_clip', type=float, default=None, help='default 0.75')
    p.add_argument('--rf_hist_window', type=int, default=50)
    p.add_argument('--out', default=osp.join(REPO, 'output/step_position_test/seen'))
    p.add_argument('--shift_step', type=int, default=8, help='Test A: shift increment in samples')
    p.add_argument('--lags', type=int, nargs='+', default=[10, 20, 40],
                   help='Test B: lags in samples, multiples of %d (10 = 50 ms)' % STRIDE)
    p.add_argument('--max_seqs', type=int, default=0, help='0 = all readable sequences')
    a = p.parse_args()
    assert all(l % STRIDE == 0 for l in a.lags), 'every lag must be a multiple of %d' % STRIDE
    os.makedirs(a.out, exist_ok=True)
    split = 'unseen' if 'unseen' in a.root else 'seen'

    over = dict(s.split('=', 1) for s in a.ckpt)
    bad = set(over) - set(keys)
    assert not bad, 'unknown --ckpt keys: %s' % sorted(bad)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    models = [m for m in MODELS if m['key'] in a.models]
    rfs = {}
    if any(m['rf'] == 'own' for m in models):
        rfs['own'] = RFStage(a.rf_own, a.own_alpha, a.own_clip, a.rf_hist_window)
    if any(m['rf'] == 'shared' for m in models):
        rfs['shared'] = RFStage(a.rf_shared, a.shared_alpha, a.shared_clip, a.rf_hist_window)

    net, variants, meta = {}, [], []
    print(f'{"model":22s} {"params":>10s}  checkpoint')
    for m in models:
        ck = over.get(m['key'], osp.join(REPO, m['ckpt']))
        net[m['key']] = m['build'](ck).eval().to(dev)
        n_par = sum(q.numel() for q in net[m['key']].parameters())
        ep = torch.load(ck, map_location='cpu', weights_only=False).get('epoch', '?')
        print(f'{m["label"]:22s} {n_par:10,d}  {ck} (epoch {ep})')
        variants.append(m['label'])
        meta.append(dict(label=m['label'], key=m['key'], rf=None, checkpoint=ck, params=n_par))
        if m['rf']:
            variants.append(m['label'] + ' + RF')
            meta.append(dict(label=m['label'] + ' + RF', key=m['key'], rf=m['rf'], checkpoint=ck, params=n_par))
    for k, r in rfs.items():
        print(f'RF ({k:6s}) {r.path}  [{r.desc}]  alpha={r.alpha} clip={r.clip}')
    OURS_RF = 'ResidualNav-Backbone + RF'
    shifts = list(range(0, WIN, a.shift_step))

    def streams(x, feat_sp, ts_sp):
        """prediction stream of every variant for window stack x"""
        out = {}
        for m in models:
            pr = predict(net[m['key']], x, dev)
            out[m['label']] = pr
            if m['rf']:
                out[m['label'] + ' + RF'] = rfs[m['rf']](pr, feat_sp, ts_sp)
        return out

    A = {v: {k: [] for k in shifts} for v in variants}
    A_seq = {v: [] for v in variants}
    mse_seq = {v: [] for v in variants}
    B_drift = {v: {l: [] for l in a.lags} for v in variants}
    B_excess = {v: {l: [] for l in a.lags} for v in variants}
    B_true = {l: [] for l in a.lags}
    speeds, used, skipped = [], [], []

    for n in read_list(a.list):
        if a.max_seqs and len(used) >= a.max_seqs:
            break
        try:
            feat, targ, ts = load_sequence(a.root, n)
        except Exception as e:  # truncated / missing data file
            skipped.append(n)
            print(f'skip {n}: {type(e).__name__}', flush=True)
            continue
        T = targ.shape[0]
        st = np.arange(0, T, STRIDE)                     # same indices as the eval pipeline
        if len(st) <= max(a.lags) // STRIDE + 1:
            skipped.append(n)
            continue
        used.append(n)
        x0 = np.stack([feat[s:s + WIN].T for s in st]).astype(np.float32)
        feat_sp, ts_sp, gt = feat[st], ts[st], targ[st]
        speeds.append(np.linalg.norm(gt, axis=1))
        P0 = streams(x0, feat_sp, ts_sp)
        for v in variants:
            mse_seq[v].append(float(np.mean((P0[v] - gt) ** 2)))

        # ---- Test A: shift every window's content, re-run model (+ RF on the new stream)
        for v in variants:
            A[v][0].append(np.zeros(len(st), dtype=np.float32))
        per_seq = {v: [] for v in variants}
        for k in shifts[1:]:
            Pk = streams(np.roll(x0, k, axis=2), feat_sp, ts_sp)
            for v in variants:
                ch = np.linalg.norm(Pk[v] - P0[v], axis=1)
                A[v][k].append(ch)
                per_seq[v].append(ch.mean())
        for v in variants:
            A_seq[v].append(float(np.mean(per_seq[v])))

        # ---- Test B: lags along the real sequence (same stream P0)
        for l in a.lags:
            j = l // STRIDE
            dg = gt[j:] - gt[:-j]
            B_true[l].append(np.linalg.norm(dg, axis=1))
            for v in variants:
                dp = P0[v][j:] - P0[v][:-j]
                B_drift[v][l].append(np.linalg.norm(dp, axis=1))
                B_excess[v][l].append(np.linalg.norm(dp - dg, axis=1))
        print(f'done {n}', flush=True)

    if not used:
        sys.exit('no readable sequences')
    cat = np.concatenate
    mean_speed = float(cat(speeds).mean())
    n_win = int(len(cat(A[variants[0]][shifts[1]])))
    w = max(len(v) for v in variants)
    res = {'split': split, 'sequences_used': used, 'sequences_skipped': skipped, 'n_sequences': len(used),
           'windows_per_shift': n_win, 'mean_true_speed_mps': mean_speed, 'models': meta,
           'rf': {k: dict(path=r.path, alpha=float(r.alpha), clip=None if r.clip is None else float(r.clip))
                  for k, r in rfs.items()},
           'test_A': {}, 'test_B': {}, 'self_check': {}}

    print(f'\n{len(used)} sequences used, {len(skipped)} skipped | {n_win} windows per shift | '
          f'mean true speed {mean_speed:.3f} m/s | split: {split}')
    print('\nTest A: window content shifted by 8..192 samples -> mean |change in predicted velocity|')
    print(f'  {"variant":{w}s} {"mean m/s":>9s} {"median":>8s} {"p90":>8s} {"% speed":>8s}')
    curves = {}
    for v in variants:
        curves[v] = {k: float(cat(A[v][k]).mean()) for k in shifts}
        allch = cat([cat(A[v][k]) for k in shifts[1:]])
        res['test_A'][v] = {'mean_change_mps': float(allch.mean()), 'median_change_mps': float(np.median(allch)),
                            'p90_change_mps': float(np.percentile(allch, 90)),
                            'change_pct_of_speed': float(100 * allch.mean() / mean_speed),
                            'per_sequence_mean': A_seq[v], 'per_shift_mean': curves[v]}
        print(f'  {v:{w}s} {allch.mean():9.4f} {np.median(allch):8.4f} {np.percentile(allch, 90):8.4f} '
              f'{100 * allch.mean() / mean_speed:7.1f}%')
    try:
        from scipy.stats import wilcoxon
        if OURS_RF in A_seq:
            print(f'\n  paired Wilcoxon of per-sequence mean change, {OURS_RF} vs each variant '
                  f'({len(used)} sequences; p > 0.05 => no detectable difference):')
            for v in variants:
                if v == OURS_RF:
                    continue
                try:
                    pv = float(wilcoxon(A_seq[OURS_RF], A_seq[v]).pvalue)
                except ValueError:
                    pv = float('nan')
                res['test_A'].setdefault('wilcoxon_p_vs_' + OURS_RF, {})[v] = pv
                print(f'    vs {v:{w}s} p = {pv:.3f}')
    except Exception as e:
        print('  (scipy unavailable, no significance test)', e)

    print('\nTest B: windows `lag` apart along the real walk -> drift / excess over true change (m/s)')
    print(f'  {"variant":{w}s} ' + ' '.join(f'{f"{l * 5} ms":>17s}' for l in a.lags))
    print(f'  {"true velocity change":{w}s} ' + ' '.join(f'{cat(B_true[l]).mean():17.4f}' for l in a.lags))
    for l in a.lags:
        res['test_B'][f'{l}_samples_{l * 5}ms'] = {'true_change_mps': float(cat(B_true[l]).mean())}
    for v in variants:
        cells = []
        for l in a.lags:
            d, e = float(cat(B_drift[v][l]).mean()), float(cat(B_excess[v][l]).mean())
            res['test_B'][f'{l}_samples_{l * 5}ms'][v] = {'drift_mps': d, 'excess_over_true_mps': e}
            cells.append(f'{d:.4f} / {e:.4f}'.rjust(17))
        print(f'  {v:{w}s} ' + ' '.join(cells))

    print('\nSelf-check: per-sequence stream MSE vs the pipeline losses.csv `avg` (same sequences)')
    print(f'  {"variant":{w}s} {"mine":>10s} {"pipeline":>10s} {"max |diff|":>11s}')
    for m, v in [(mm, vv) for mm in models for vv in variants if vv.startswith(mm['label'])
                 and vv in (mm['label'], mm['label'] + ' + RF')]:
        pat = m['ref'][2] if v.endswith(' + RF') else m['ref'][1]
        ref = pipeline_avg(osp.join(REPO, m['ref'][0], pat.format(s=split), 'losses.csv')) if pat else None
        if ref is None or not all(s in ref for s in used):
            print(f'  {v:{w}s} {np.mean(mse_seq[v]):10.6f} {"n/a":>10s}')
            continue
        diff = max(abs(mse_seq[v][i] - ref[s]) for i, s in enumerate(used))
        res['self_check'][v] = {'mine': float(np.mean(mse_seq[v])), 'pipeline': float(np.mean([ref[s] for s in used])),
                                'max_abs_diff': float(diff)}
        print(f'  {v:{w}s} {np.mean(mse_seq[v]):10.6f} {np.mean([ref[s] for s in used]):10.6f} {diff:11.2e}'
              + ('' if diff < 5e-5 else '   <-- MISMATCH: check checkpoint / RF / data'))

    # ---- files for the paper
    with open(osp.join(a.out, 'shift_curve.csv'), 'w', newline='') as f:
        wr = csv.writer(f)
        wr.writerow(['shift_samples', 'shift_ms'] + variants)
        for k in shifts:
            wr.writerow([k, k * 5] + [f'{curves[v][k]:.5f}' for v in variants])
    with open(osp.join(a.out, 'sequence_stats.csv'), 'w', newline='') as f:
        wr = csv.writer(f)
        wr.writerow(['sequence'] + [f'{v} mean_change' for v in variants] + [f'{v} stream_mse' for v in variants])
        for i, n in enumerate(used):
            wr.writerow([n] + [f'{A_seq[v][i]:.5f}' for v in variants] + [f'{mse_seq[v][i]:.6f}' for v in variants])
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        colors = {m['label']: plt.get_cmap('tab10')(i) for i, m in enumerate(models)}
        fig, ax = plt.subplots(figsize=(6.6, 3.9))
        for v in variants:
            base = v.replace(' + RF', '')
            lw = 2.2 if base == 'ResidualNav-Backbone' else 1.0
            ax.plot([k * 5 for k in shifts], [curves[v][k] for k in shifts],
                    '--' if v.endswith('+ RF') else '-', color=colors[base], lw=lw, label=v)
        ax.set_xlabel('shift of the IMU window content (ms)')
        ax.set_ylabel('mean change in predicted\nvelocity (m/s)')
        ax.grid(alpha=0.3)
        ax.legend(fontsize=6, ncol=2)
        fig.tight_layout()
        fig.savefig(osp.join(a.out, 'shift_curve.png'), dpi=200)
    except Exception as e:
        print('figure skipped:', e)
    with open(osp.join(a.out, 'results.json'), 'w') as f:
        json.dump(res, f, indent=1)
    print('\nwrote', a.out)


if __name__ == '__main__':
    main()
