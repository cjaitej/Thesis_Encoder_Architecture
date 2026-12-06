"""
Window-position sensitivity test:
    ResidualNav-Backbone  /  ResidualNav-Backbone + RF  /  RoNIN-ResNet

All networks receive the identical input (6 channels x 200 samples = 1 s at
200 Hz). The RF is applied exactly as in the evaluation pipeline
(ronin_yolo26_baseline_plain.py): the backbone predicts at stride 10 along the
whole sequence, build_sequence_features() turns that prediction stream into the
18 RF features (rolling IMU statistics, change from the previous prediction,
time in sequence), and the corrector's residual is added with its tuned
alpha / clip.

Test A -- controlled shift
    Circularly shift the content of EVERY window of the stride-10 stream by k
    samples (same IMU samples, the step now sits elsewhere), re-run the model
    (and the RF on the new prediction stream) and measure
        change(k) = || f(shifted) - f(original) ||            [m/s]
    No ground truth involved. The circular shift puts a seam in the window; it
    affects all variants equally, so the comparison is fair. The RF's other
    inputs (raw gyro/accel at the window start) are kept as in the original
    stream, so only the backbone's input changes.

Test B -- prediction consistency along the real sequence
    Compare predictions of windows `lag` samples apart (default 50/100/200 ms).
    True velocity is a 1 s average and barely moves over that span, so any
    prediction change beyond the true change is position sensitivity:
        drift(l)  = || P[t+l] - P[t] ||
        excess(l) = || (P[t+l] - P[t]) - (v[t+l] - v[t]) ||
    where P is the (RF-corrected, for the +RF variant) prediction stream.

Sanity check -- stream MSE per sequence is saved in sequence_stats.csv; it must
match the `avg` column of the pipeline's losses.csv for the same sequence
(output/test_yolo26_eff/seen_base, seen_A_rf and output/test_resnet/seen).

Outputs (in --out):
    results.json, shift_curve.csv, shift_curve.png, sequence_stats.csv

Run from the repo root:
    python tools/step_position_test.py
    python tools/step_position_test.py --root data/unseen_subjects_test_set \
        --list lists/list_test_unseen.txt --out output/step_position_test/unseen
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
from data_glob_speed import GlobSpeedSequence, StridedSequenceDataset  # noqa: E402
from model_resnet1d import ResNet1D, BasicBlock1D, FCOutputModule  # noqa: E402
from model_yolo26_1d import YOLO26_1D_Efficient  # noqa: E402
from rf_utils import apply_rf_correction, build_sequence_features  # noqa: E402
from stage2_variants import load_corrector  # noqa: E402

WIN = 200            # samples per window (1 s at 200 Hz)
STRIDE = 10          # prediction stride used by training/evaluation and by the RF
OURS = 'ResidualNav-Backbone'
OURS_RF = 'ResidualNav-Backbone + RF'
BASE = 'RoNIN-ResNet'
VARIANTS = [OURS, OURS_RF, BASE]


def _load(model, ckpt):
    state = torch.load(ckpt, map_location='cpu', weights_only=False)['model_state_dict']
    model.load_state_dict(state)
    return model


def build_ours(ckpt):
    m = YOLO26_1D_Efficient(in_channels=6, num_outputs=2, base_ch=32, widths=(64, 128, 256),
                            n_blocks=(1, 2, 2), dropout=0.5, use_attention=True, attn_heads=4,
                            attn_dim=96, ffn_ratio=0.5, neck_fuse_dim=96, neck_out=192,
                            stem_pool_stride=2)
    return _load(m, ckpt)


def build_resnet(ckpt):
    m = ResNet1D(6, 2, BasicBlock1D, [2, 2, 2, 2], base_plane=64, output_block=FCOutputModule,
                 kernel_size=3, fc_dim=512, in_dim=WIN // 32 + 1, dropout=0.2, trans_planes=128)
    return _load(m, ckpt)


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
    """The Stage-2 Random Forest, applied to a prediction stream like the eval pipeline does."""

    def __init__(self, path, alpha, clip, hist_window):
        self.corr = load_corrector(path, device='cpu')
        # unpickling across scikit-learn versions can miss this attribute on old trees
        forest = getattr(self.corr, 'model', None)
        for obj in [forest] + list(getattr(forest, 'estimators_', [])):
            if obj is not None and not hasattr(obj, 'monotonic_cst'):
                obj.monotonic_cst = None
        self.alpha = self.corr.best_alpha if alpha is None else alpha
        self.clip = self.corr.best_clip if clip is None else clip
        self.hist = hist_window

    def __call__(self, preds, feat_sparse, ts_sparse):
        X, names = build_sequence_features(preds, feat_sparse, ts_sparse, self.hist)
        res = self.corr.predict_residual({'X': X, 'feature_names': names, 'pred': preds,
                                          'segments': [(0, preds.shape[0])]}).astype(np.float32)
        return apply_rf_correction(preds, res, alpha=self.alpha, residual_clip=self.clip)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--root', default=osp.join(REPO, 'data/seen_subjects_test_set'))
    p.add_argument('--list', default=osp.join(REPO, 'lists/list_test_seen.txt'))
    p.add_argument('--ours', default=osp.join(REPO, 'output/yolo26_eff_adam_v1/checkpoints/checkpoint_59.pt'),
                   help='ResidualNav-Backbone checkpoint (default: the Adam model used in the paper)')
    p.add_argument('--rf', default=osp.join(REPO, 'output/stage2_models_yolo26_eff/A_rf_corrector.joblib'),
                   help='Random Forest corrector fitted on that backbone (default: the one behind the paper +RF numbers)')
    p.add_argument('--rf_alpha', type=float, default=None, help='default: the corrector\'s tuned alpha (1.25)')
    p.add_argument('--rf_clip', type=float, default=None, help='default: the corrector\'s tuned clip (0.25)')
    p.add_argument('--rf_hist_window', type=int, default=50)
    p.add_argument('--resnet', default=osp.join(REPO, 'ronin_resnet/checkpoint_gsn_latest.pt'))
    p.add_argument('--out', default=osp.join(REPO, 'output/step_position_test/seen'))
    p.add_argument('--shift_step', type=int, default=8, help='Test A: shift increment in samples')
    p.add_argument('--lags', type=int, nargs='+', default=[10, 20, 40],
                   help='Test B: lags in samples, multiples of %d (10 = 50 ms)' % STRIDE)
    p.add_argument('--max_seqs', type=int, default=0, help='0 = all readable sequences')
    a = p.parse_args()
    assert all(l % STRIDE == 0 for l in a.lags), 'every lag must be a multiple of %d' % STRIDE
    os.makedirs(a.out, exist_ok=True)

    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net = {OURS: build_ours(a.ours).eval().to(dev), BASE: build_resnet(a.resnet).eval().to(dev)}
    rf = RFStage(a.rf, a.rf_alpha, a.rf_clip, a.rf_hist_window)
    for tag, path in ((OURS, a.ours), (BASE, a.resnet)):
        ep = torch.load(path, map_location='cpu', weights_only=False).get('epoch', '?')
        print(f'{tag:21s} checkpoint {path} (epoch {ep})')
    print(f'{"RF corrector":21s} {a.rf}  [{rf.corr.describe()}]  alpha={rf.alpha} clip={rf.clip}')
    shifts = list(range(0, WIN, a.shift_step))

    def streams(xs, base_ours=None, feat_sp=None, ts_sp=None):
        """prediction stream of every variant for window stack xs"""
        po = predict(net[OURS], xs, dev)
        return {OURS: po, OURS_RF: rf(po, feat_sp, ts_sp), BASE: predict(net[BASE], xs, dev)}

    A = {v: {k: [] for k in shifts} for v in VARIANTS}
    A_seq = {v: [] for v in VARIANTS}
    mse_seq = {v: [] for v in VARIANTS}
    B_drift = {v: {l: [] for l in a.lags} for v in VARIANTS}
    B_excess = {v: {l: [] for l in a.lags} for v in VARIANTS}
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
        P0 = streams(x0, feat_sp=feat_sp, ts_sp=ts_sp)
        for v in VARIANTS:
            mse_seq[v].append(float(np.mean((P0[v] - gt) ** 2)))

        # ---- Test A: shift every window's content, re-run model (+ RF on the new stream)
        for v in VARIANTS:
            A[v][0].append(np.zeros(len(st), dtype=np.float32))
        per_seq = {v: [] for v in VARIANTS}
        for k in shifts[1:]:
            Pk = streams(np.roll(x0, k, axis=2), feat_sp=feat_sp, ts_sp=ts_sp)
            for v in VARIANTS:
                ch = np.linalg.norm(Pk[v] - P0[v], axis=1)
                A[v][k].append(ch)
                per_seq[v].append(ch.mean())
        for v in VARIANTS:
            A_seq[v].append(float(np.mean(per_seq[v])))

        # ---- Test B: lags along the real sequence (same stream P0)
        for l in a.lags:
            j = l // STRIDE
            dg = gt[j:] - gt[:-j]
            B_true[l].append(np.linalg.norm(dg, axis=1))
            for v in VARIANTS:
                dp = P0[v][j:] - P0[v][:-j]
                B_drift[v][l].append(np.linalg.norm(dp, axis=1))
                B_excess[v][l].append(np.linalg.norm(dp - dg, axis=1))
        print(f'done {n}   stream MSE  ' + '  '.join(f'{v}: {mse_seq[v][-1]:.6f}' for v in VARIANTS), flush=True)

    if not used:
        sys.exit('no readable sequences')
    cat = np.concatenate
    mean_speed = float(cat(speeds).mean())
    n_win = int(len(cat(A[OURS][shifts[1]])))
    res = {'sequences_used': used, 'sequences_skipped': skipped, 'n_sequences': len(used),
           'windows_per_shift': n_win, 'mean_true_speed_mps': mean_speed,
           'ours_checkpoint': a.ours, 'rf_corrector': a.rf, 'rf_alpha': float(rf.alpha),
           'rf_clip': None if rf.clip is None else float(rf.clip), 'resnet_checkpoint': a.resnet,
           'test_A': {}, 'test_B': {}}

    print(f'\n{len(used)} sequences used, {len(skipped)} skipped | {n_win} windows per shift | '
          f'mean true speed {mean_speed:.3f} m/s')
    print('\nTest A: window content shifted by 8..192 samples -> mean |change in predicted velocity| (m/s)')
    curves = {}
    for v in VARIANTS:
        per_shift = {k: float(cat(A[v][k]).mean()) for k in shifts}
        curves[v] = per_shift
        allch = cat([cat(A[v][k]) for k in shifts[1:]])
        res['test_A'][v] = {'mean_change_mps': float(allch.mean()), 'median_change_mps': float(np.median(allch)),
                            'p90_change_mps': float(np.percentile(allch, 90)),
                            'change_pct_of_speed': float(100 * allch.mean() / mean_speed),
                            'per_sequence_mean': A_seq[v], 'per_shift_mean': per_shift}
        print(f'  {v:26s} mean {allch.mean():.4f}  median {np.median(allch):.4f}  p90 {np.percentile(allch, 90):.4f}'
              f'  = {100 * allch.mean() / mean_speed:.1f}% of walking speed')
    try:
        from scipy.stats import wilcoxon
        for v in (OURS, OURS_RF):
            pv = float(wilcoxon(A_seq[v], A_seq[BASE]).pvalue)
            res['test_A'][f'paired_wilcoxon_p_{v}_vs_{BASE}'] = pv
            print(f'  paired Wilcoxon {v} vs {BASE} over {len(used)} sequences: p = {pv:.3f}'
                  '  (p > 0.05 => no detectable difference)')
    except Exception as e:
        print('  (scipy unavailable, no significance test)', e)

    print('\nTest B: windows `lag` apart along the real walk -> drift / excess over true change (m/s)')
    print(f'  {"lag":>11s} {"true":>7s} | ' + ' | '.join(f'{v}' for v in VARIANTS))
    for l in a.lags:
        row = {'true_change_mps': float(cat(B_true[l]).mean())}
        txt = []
        for v in VARIANTS:
            d, e = float(cat(B_drift[v][l]).mean()), float(cat(B_excess[v][l]).mean())
            row[v] = {'drift_mps': d, 'excess_over_true_mps': e}
            txt.append(f'{d:.4f} / {e:.4f}'.center(len(v)))
        res['test_B'][f'{l}_samples_{l * 5}ms'] = row
        print(f'  {l:3d} ({l * 5:3d} ms) {row["true_change_mps"]:7.4f} | ' + ' | '.join(txt))

    print('\nSanity: mean stream MSE (compare with the mean of the `avg` column in losses.csv, same sequences)')
    for v in VARIANTS:
        print(f'  {v:26s} {np.mean(mse_seq[v]):.6f}')

    # ---- files for the paper
    with open(osp.join(a.out, 'shift_curve.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['shift_samples', 'shift_ms'] + VARIANTS)
        for k in shifts:
            w.writerow([k, k * 5] + [f'{curves[v][k]:.5f}' for v in VARIANTS])
    with open(osp.join(a.out, 'sequence_stats.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['sequence'] + [f'{v}_mean_change' for v in VARIANTS] + [f'{v}_stream_mse' for v in VARIANTS])
        for i, n in enumerate(used):
            w.writerow([n] + [f'{A_seq[v][i]:.5f}' for v in VARIANTS] + [f'{mse_seq[v][i]:.6f}' for v in VARIANTS])
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(5.4, 3.3))
        for v, style in zip(VARIANTS, ['-o', '-^', '--s']):
            ax.plot([k * 5 for k in shifts], [curves[v][k] for k in shifts], style, ms=3, label=v)
        ax.set_xlabel('shift of the IMU window content (ms)')
        ax.set_ylabel('mean change in predicted\nvelocity (m/s)')
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(osp.join(a.out, 'shift_curve.png'), dpi=200)
    except Exception as e:
        print('figure skipped:', e)
    with open(osp.join(a.out, 'results.json'), 'w') as f:
        json.dump(res, f, indent=1)
    print('\nwrote', a.out)


if __name__ == '__main__':
    main()
