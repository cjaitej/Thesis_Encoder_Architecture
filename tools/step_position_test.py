"""
Window-position sensitivity test: ResidualNav-Backbone vs RoNIN-ResNet.

Both networks receive the identical input (6 channels x 200 samples = 1 s at
200 Hz), so any difference in how they react to WHERE a step falls inside the
window comes from the architecture.

Test A -- controlled shift (#4)
    Take a window, circularly shift it by k samples (same IMU samples, the step
    now sits somewhere else) and measure how far the predicted velocity moves:
        change(k) = || f(shift(x, k)) - f(x) ||        [m/s]
    No ground truth involved. A circular shift puts a seam in the signal; it
    hits both models equally, so the comparison is fair.

Test B -- prediction consistency on the real sequence (#3)
    Slide the window along the real walk by `lag` samples (default 40/80/160 ms).
    True velocity is a 1 s average and barely moves over that span, so any
    prediction change beyond the true change is position sensitivity:
        drift(l)    = || f(x_{t+l}) - f(x_t) ||                  [m/s]
        excess(l)   = || (f(x_{t+l}) - f(x_t)) - (v_{t+l} - v_t) ||

Outputs (in --out):
    results.json        all numbers (means, medians, per-sequence means, per-shift curve)
    shift_curve.csv     mean change vs shift, one column per model
    shift_curve.png     the figure for the paper
    sequence_stats.csv  per-sequence mean change, so a paired test can be run

Run from the repo root:
    python tools/step_position_test.py
    python tools/step_position_test.py --root data/unseen_subjects_test_set \
        --list lists/list_test_unseen.txt --out output/step_position_test/unseen
    # MuSGD retrain instead of the Adam model used in the paper:
    python tools/step_position_test.py \
        --ours output/train_yolo26_eff_musgd/checkpoints/checkpoint_56.pt

Sequences whose data.hdf5 cannot be opened (e.g. incomplete OneDrive downloads)
are skipped and listed; the count actually used is printed and saved.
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

WIN = 200            # samples per window (1 s at 200 Hz)
OURS = 'ResidualNav-Backbone'
BASE = 'RoNIN-ResNet'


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
    ds = StridedSequenceDataset(GlobSpeedSequence, root, [name], None, step_size=10,
                                window_size=WIN, shuffle=False, grv_only=True, max_ori_error=20.0)
    return ds.features[0].astype(np.float32), ds.targets[0].astype(np.float32)


def make_windows(feat, starts):
    return np.stack([feat[s:s + WIN].T for s in starts]).astype(np.float32)


def read_list(path):
    with open(path) as f:
        return [s.strip().split(',')[0] for s in f if s.strip() and not s.startswith('#')]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--root', default=osp.join(REPO, 'data/seen_subjects_test_set'))
    p.add_argument('--list', default=osp.join(REPO, 'lists/list_test_seen.txt'))
    p.add_argument('--ours', default=osp.join(REPO, 'output/yolo26_eff_adam_v1/checkpoints/checkpoint_59.pt'),
                   help='ResidualNav-Backbone checkpoint (default: the Adam model used in the paper)')
    p.add_argument('--resnet', default=osp.join(REPO, 'ronin_resnet/checkpoint_gsn_latest.pt'))
    p.add_argument('--out', default=osp.join(REPO, 'output/step_position_test/seen'))
    p.add_argument('--shift_step', type=int, default=8, help='Test A: shift increment in samples')
    p.add_argument('--lags', type=int, nargs='+', default=[8, 16, 32],
                   help='Test B: slide lags in samples (8 = 40 ms); must be multiples of --slide_step')
    p.add_argument('--slide_step', type=int, default=8, help='Test B: spacing between window starts')
    p.add_argument('--max_seqs', type=int, default=0, help='0 = all readable sequences')
    a = p.parse_args()
    assert all(l % a.slide_step == 0 for l in a.lags), 'every lag must be a multiple of --slide_step'
    os.makedirs(a.out, exist_ok=True)

    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    models = {OURS: build_ours(a.ours).eval().to(dev), BASE: build_resnet(a.resnet).eval().to(dev)}
    for tag, path in ((OURS, a.ours), (BASE, a.resnet)):
        ep = torch.load(path, map_location='cpu', weights_only=False).get('epoch', '?')
        print(f'{tag:21s} checkpoint {path} (epoch {ep})')
    names = list(models)
    shifts = list(range(0, WIN, a.shift_step))

    # A[model][k] -> list of per-window change arrays;  per-sequence means for paired tests
    A = {m: {k: [] for k in shifts} for m in names}
    A_seq = {m: [] for m in names}
    B_drift = {m: {l: [] for l in a.lags} for m in names}
    B_excess = {m: {l: [] for l in a.lags} for m in names}
    B_true = {l: [] for l in a.lags}
    speeds, used, skipped = [], [], []

    for n in read_list(a.list):
        if a.max_seqs and len(used) >= a.max_seqs:
            break
        try:
            feat, targ = load_sequence(a.root, n)
        except Exception as e:  # truncated / missing data file
            skipped.append(n)
            print(f'skip {n}: {type(e).__name__}', flush=True)
            continue
        T = targ.shape[0]
        if T < WIN + max(a.lags) + 1:
            skipped.append(n)
            continue
        used.append(n)

        # ---- Test A: non-overlapping windows, circular shifts
        st = np.arange(0, T - WIN, WIN)
        x0 = make_windows(feat, st)
        speeds.append(np.linalg.norm(targ[st], axis=1))
        for m in names:
            p0 = predict(models[m], x0, dev)
            per_seq = []
            for k in shifts:
                if k == 0:
                    ch = np.zeros(len(x0), dtype=np.float32)
                else:
                    ch = np.linalg.norm(predict(models[m], np.roll(x0, k, axis=2), dev) - p0, axis=1)
                A[m][k].append(ch)
                if k:
                    per_seq.append(ch.mean())
            A_seq[m].append(float(np.mean(per_seq)))

        # ---- Test B: slide along the real sequence
        st = np.arange(0, T - WIN - max(a.lags), a.slide_step)
        xs = make_windows(feat, st)
        for m in names:
            pr = predict(models[m], xs, dev)
            for l in a.lags:
                j = l // a.slide_step
                dp = pr[j:] - pr[:-j]
                dg = targ[st[j:]] - targ[st[:-j]]
                B_drift[m][l].append(np.linalg.norm(dp, axis=1))
                B_excess[m][l].append(np.linalg.norm(dp - dg, axis=1))
                if m == OURS:
                    B_true[l].append(np.linalg.norm(dg, axis=1))
        print(f'done {n}', flush=True)

    if not used:
        sys.exit('no readable sequences')
    cat = np.concatenate
    mean_speed = float(cat(speeds).mean())
    n_win = int(len(cat(A[OURS][shifts[1]])))
    res = {'sequences_used': used, 'sequences_skipped': skipped, 'n_sequences': len(used),
           'windows_per_shift': n_win, 'mean_true_speed_mps': mean_speed,
           'ours_checkpoint': a.ours, 'resnet_checkpoint': a.resnet, 'test_A': {}, 'test_B': {}}

    print(f'\n{len(used)} sequences used, {len(skipped)} skipped | {n_win} windows per shift | '
          f'mean true speed {mean_speed:.3f} m/s')
    print('\nTest A: same window, circularly shifted by 8..192 samples -> mean |change in predicted velocity|')
    curves = {}
    for m in names:
        per_shift = {k: float(cat(A[m][k]).mean()) for k in shifts}
        curves[m] = per_shift
        allch = cat([cat(A[m][k]) for k in shifts[1:]])
        res['test_A'][m] = {'mean_change_mps': float(allch.mean()), 'median_change_mps': float(np.median(allch)),
                            'p90_change_mps': float(np.percentile(allch, 90)),
                            'change_pct_of_speed': float(100 * allch.mean() / mean_speed),
                            'per_sequence_mean': A_seq[m], 'per_shift_mean': per_shift}
        print(f'  {m:21s} mean {allch.mean():.4f}  median {np.median(allch):.4f}  p90 {np.percentile(allch, 90):.4f}  '
              f'= {100 * allch.mean() / mean_speed:.1f}% of walking speed')
    try:
        from scipy.stats import wilcoxon
        pv = float(wilcoxon(A_seq[OURS], A_seq[BASE]).pvalue)
        res['test_A']['paired_wilcoxon_p'] = pv
        print(f'  paired Wilcoxon over {len(used)} sequences: p = {pv:.3f}  (p > 0.05 => no detectable difference)')
    except Exception as e:
        print('  (scipy unavailable, no significance test)', e)

    print('\nTest B: window slid along the real walk')
    print(f'  {"lag":>10s} {"true change":>12s} | ' + ' | '.join(f'{m} drift / excess' for m in names))
    for l in a.lags:
        row = {'true_change_mps': float(cat(B_true[l]).mean())}
        txt = []
        for m in names:
            d, e = float(cat(B_drift[m][l]).mean()), float(cat(B_excess[m][l]).mean())
            row[m] = {'drift_mps': d, 'excess_over_true_mps': e}
            txt.append(f'{d:.4f} / {e:.4f}')
        res['test_B'][f'{l}_samples_{l * 5}ms'] = row
        print(f'  {l:4d} ({l * 5:3d} ms) {row["true_change_mps"]:12.4f} | ' + ' | '.join(txt))

    # ---- files for the paper
    with open(osp.join(a.out, 'shift_curve.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['shift_samples', 'shift_ms'] + names)
        for k in shifts:
            w.writerow([k, k * 5] + [f'{curves[m][k]:.5f}' for m in names])
    with open(osp.join(a.out, 'sequence_stats.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['sequence'] + [f'{m}_mean_change' for m in names])
        for i, n in enumerate(used):
            w.writerow([n] + [f'{A_seq[m][i]:.5f}' for m in names])
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(5.2, 3.2))
        for m, style in zip(names, ['-o', '--s']):
            ax.plot([k * 5 for k in shifts], [curves[m][k] for k in shifts], style, ms=3, label=m)
        ax.set_xlabel('shift of the IMU window content (ms)')
        ax.set_ylabel('mean change in predicted\nvelocity (m/s)')
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(osp.join(a.out, 'shift_curve.png'), dpi=200)
    except Exception as e:
        print('figure skipped:', e)
    with open(osp.join(a.out, 'results.json'), 'w') as f:
        json.dump(res, f, indent=1)
    print('\nwrote', a.out)


if __name__ == '__main__':
    main()
