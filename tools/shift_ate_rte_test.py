"""
ATE / RTE under window-position shifts.

tools/step_position_test.py measures how much the predicted VELOCITY changes when the
content of the 200-sample window is shifted. This script reports what that does to the
paper's metrics: every window of the stride-10 stream is circularly shifted by k samples,
the (RF-corrected, where applicable) velocity stream is integrated into a trajectory
exactly like the evaluation pipeline, and ATE / RTE are computed per sequence.

    shift 0   = the clean result (self-checked against the pipeline's losses.csv)
    shift k>0 = the same IMU data with the step moved to a different place in the window

Reported per variant: clean ATE / RTE, mean over all shifts, worst shift, and the %
increase of the mean over clean, plus a paired Wilcoxon (ResidualNav-Backbone + RF vs
each variant) on the per-sequence mean over shifts. As in step_position_test.py, the RF's
raw gyro/accel inputs at the window start are kept; only the backbone's input is shifted.

Run from the repo root:
    python tools/shift_ate_rte_test.py
    python tools/shift_ate_rte_test.py --root data/unseen_subjects_test_set \
        --list lists/list_test_unseen.txt --out output/shift_ate_rte/unseen
    python tools/shift_ate_rte_test.py --shift_step 32      # quicker
"""
import argparse
import csv
import json
import os
import os.path as osp
import sys

import numpy as np

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
import eval_common as ec  # noqa: E402

OURS_RF = 'ResidualNav-Backbone + RF'


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ec.add_common_args(p, 'output/shift_ate_rte/seen')
    p.add_argument('--shift_step', type=int, default=16, help='shift increment in samples (16 = 80 ms)')
    p.add_argument('--phases', type=int, nargs='*', default=[0, 2, 4, 6, 8],
                   help='stream start offsets in samples (0 <= p < %d) for the real-window phase sweep; '
                        'pass --phases with no values to skip it' % ec.STRIDE)
    a = p.parse_args()
    assert all(0 <= q < ec.STRIDE for q in a.phases), 'phases must be in [0, %d)' % ec.STRIDE
    os.makedirs(a.out, exist_ok=True)
    S = ec.setup(a)
    V = S['variants']
    w = max(len(v) for v in V)
    shifts = list(range(0, ec.WIN, a.shift_step))

    ate = {k: {v: [] for v in V} for k in shifts}
    rte = {k: {v: [] for v in V} for k in shifts}
    ate_ph = {q: {v: [] for v in V} for q in a.phases}
    rte_ph = {q: {v: [] for v in V} for q in a.phases}
    used, skipped = [], []
    for n in ec.read_list(a.list):
        if a.max_seqs and len(used) >= a.max_seqs:
            break
        try:
            feat, targ, ts, gt = ec.load_sequence_full(a.root, n)
        except Exception as e:
            skipped.append(n)
            print(f'skip {n}: {type(e).__name__}', flush=True)
            continue
        st = np.arange(0, targ.shape[0], ec.STRIDE)
        if len(st) < 3:
            skipped.append(n)
            continue
        used.append(n)
        x0 = ec.windows(feat, st)
        feat_sp, ts_sp = feat[st], ts[st]
        for k in shifts:
            P = ec.streams(S, x0 if k == 0 else np.roll(x0, k, axis=2), feat_sp, ts_sp)
            for v in V:
                a_, r_ = ec.ate_rte(ec.recon_traj(ts, st, P[v], gt[0]), gt)
                ate[k][v].append(a_)
                rte[k][v].append(r_)
        # real-window phase sweep: same sequence, windows start q samples later, nothing altered
        for q in a.phases:
            stq = np.arange(q, targ.shape[0], ec.STRIDE)
            P = ec.streams(S, ec.windows(feat, stq), feat[stq], ts[stq])
            for v in V:
                a_, r_ = ec.ate_rte(ec.recon_traj(ts, stq, P[v], gt[0]), gt)
                ate_ph[q][v].append(a_)
                rte_ph[q][v].append(r_)
        print(f'done {n}', flush=True)

    if not used:
        sys.exit('no readable sequences')
    N = len(used)
    res = {'split': S['split'], 'sequences_used': used, 'sequences_skipped': skipped, 'n_sequences': N,
           'models': S['meta'], 'rf': S['rf_info'], 'shifts_samples': shifts, 'per_variant': {}, 'wilcoxon_p': {}}
    print(f'\n{N} sequences used, {len(skipped)} skipped | split: {S["split"]} | shifts {shifts[1]}..{shifts[-1]} samples '
          f'(step {a.shift_step})')

    mean_seq = {}     # per-sequence mean over shifts >= 1
    for name, d in (('ATE', ate), ('RTE', rte)):
        print(f'\n{name} (m): clean, mean over the shifted windows, worst single shift, % increase of the mean')
        print(f'  {"variant":{w}s} {"clean":>7s} {"mean":>7s} {"worst":>7s} {"increase":>9s}')
        for v in V:
            clean = float(np.mean(d[0][v]))
            per_k = [float(np.mean(d[k][v])) for k in shifts[1:]]
            mean_k, worst = float(np.mean(per_k)), float(np.max(per_k))
            mean_seq[(name, v)] = np.mean([d[k][v] for k in shifts[1:]], axis=0)
            res['per_variant'].setdefault(v, {})[name] = {
                'clean': clean, 'mean_over_shifts': mean_k, 'worst_shift': worst,
                'pct_increase': (mean_k / clean - 1) * 100, 'per_shift': {str(k): float(np.mean(d[k][v])) for k in shifts}}
            print(f'  {v:{w}s} {clean:7.3f} {mean_k:7.3f} {worst:7.3f} {(mean_k / clean - 1) * 100:+8.1f}%')

    if a.phases:
        print(f'\nPhase sweep on real windows (stream start offset {a.phases} samples = '
              f'{[q * 5 for q in a.phases]} ms): ATE / RTE per offset, then spread across offsets')
        print(f'  {"variant":{w}s} ' + ' '.join(f'{f"+{q}":>13s}' for q in a.phases) +
              f' | {"ATE range":>9s} {"RTE range":>9s}')
        res['phase_sweep'] = {'offsets_samples': a.phases, 'per_variant': {}}
        for v in V:
            pa = [float(np.mean(ate_ph[q][v])) for q in a.phases]
            pr = [float(np.mean(rte_ph[q][v])) for q in a.phases]
            res['phase_sweep']['per_variant'][v] = {
                'ate': pa, 'rte': pr, 'ate_range': max(pa) - min(pa), 'rte_range': max(pr) - min(pr),
                'ate_range_pct': 100 * (max(pa) - min(pa)) / np.mean(pa),
                'rte_range_pct': 100 * (max(pr) - min(pr)) / np.mean(pr)}
            print(f'  {v:{w}s} ' + ' '.join(f'{x:6.3f}/{y:6.3f}' for x, y in zip(pa, pr)) +
                  f' | {max(pa) - min(pa):9.4f} {max(pr) - min(pr):9.4f}')
        print('  (range = max - min of the mean over sequences, in metres; small = insensitive to window alignment)')

    try:
        from scipy.stats import wilcoxon
        if OURS_RF in V:
            print(f'\nPaired Wilcoxon on the per-sequence mean over shifts, {OURS_RF} vs each variant '
                  f'({N} sequences; p > 0.05 => no detectable difference)')
            print(f'  {"vs":{w}s} {"ATE":>7s} {"RTE":>7s}')
            for v in V:
                if v == OURS_RF:
                    continue
                row = {}
                for name in ('ATE', 'RTE'):
                    try:
                        row[name] = float(wilcoxon(mean_seq[(name, OURS_RF)], mean_seq[(name, v)]).pvalue)
                    except ValueError:
                        row[name] = float('nan')
                res['wilcoxon_p'][v] = row
                print(f'  {v:{w}s} {row["ATE"]:7.3f} {row["RTE"]:7.3f}')
    except Exception as e:
        print('(scipy unavailable, no significance test)', e)

    res['self_check_max_abs_diff'] = ec.self_check(S, used, ate[0], rte[0])
    if a.phases:
        with open(osp.join(a.out, 'phase_sweep.csv'), 'w', newline='') as f:
            wr = csv.writer(f)
            wr.writerow(['variant', 'metric'] + [f'offset_{q}' for q in a.phases])
            for v in V:
                for name, d in (('ATE', ate_ph), ('RTE', rte_ph)):
                    wr.writerow([v, name] + [f'{np.mean(d[q][v]):.4f}' for q in a.phases])

    # ---- files for the paper
    with open(osp.join(a.out, 'shift_ate_rte.csv'), 'w', newline='') as f:
        wr = csv.writer(f)
        wr.writerow(['variant', 'metric'] + [f'shift_{k}' for k in shifts])
        for v in V:
            for name, d in (('ATE', ate), ('RTE', rte)):
                wr.writerow([v, name] + [f'{np.mean(d[k][v]):.4f}' for k in shifts])
    with open(osp.join(a.out, 'sequence_stats.csv'), 'w', newline='') as f:
        wr = csv.writer(f)
        wr.writerow(['sequence', 'variant', 'metric'] + [f'shift_{k}' for k in shifts])
        for i, n in enumerate(used):
            for v in V:
                for name, d in (('ATE', ate), ('RTE', rte)):
                    wr.writerow([n, v, name] + [f'{d[k][v][i]:.4f}' for k in shifts])
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        colors = {m['label']: plt.get_cmap('tab10')(i) for i, m in enumerate(S['models'])}
        fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.6))
        for ax, name, d in zip(axes, ('ATE', 'RTE'), (ate, rte)):
            for v in V:
                b = v.replace(' + RF', '')
                ax.plot([k * 5 for k in shifts], [np.mean(d[k][v]) for k in shifts], '--' if v.endswith('+ RF') else '-',
                        color=colors[b], lw=2.2 if b == 'ResidualNav-Backbone' else 1.0, label=v)
            ax.set_xlabel('shift of the IMU window content (ms)')
            ax.set_ylabel(f'{name} (m)')
            ax.grid(alpha=0.3)
        axes[0].legend(fontsize=6, ncol=2)
        fig.tight_layout()
        fig.savefig(osp.join(a.out, 'shift_ate_rte.png'), dpi=200)
    except Exception as e:
        print('figure skipped:', e)
    with open(osp.join(a.out, 'results.json'), 'w') as f:
        json.dump(res, f, indent=1)
    print('\nwrote', a.out)


if __name__ == '__main__':
    main()
