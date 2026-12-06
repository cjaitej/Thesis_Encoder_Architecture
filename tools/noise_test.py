"""
Sensor-corruption robustness test (test 7): how fast does each model's trajectory
accuracy degrade when the IMU signal gets worse?

The corrupted IMU stream feeds the whole system: the backbone windows AND the RF's
own IMU inputs (so "+ RF" variants see the same bad sensor). Trajectories and
ATE / RTE are computed exactly as in the evaluation pipeline. The clean pass is
self-checked against the pipeline's losses.csv.

Conditions (pass with --conditions; "clean" is always run first):
    noise:S        white Gaussian noise, std = S x the per-channel std of the sequence
                   (same noise realisation for every model; S=0.1/0.25/0.5/1.0)
    gyro_bias:B    constant offset B (rad/s) added to all three gyro channels
    accel_bias:B   constant offset B (m/s^2) added to all three accel channels
    drop_gyro      gyro channels set to 0   (how much does the model rely on the gyro?)
    drop_accel     accel channels set to 0  (note: removes gravity too -> out of distribution
                   for every model; read it as a modality-reliance probe, not a realistic fault)

Reported per variant: mean ATE / RTE per condition, % increase over clean, and a
robustness score = mean % increase over all conditions (lower is better), with a
paired Wilcoxon of ResidualNav-Backbone + RF against each other variant on the
per-sequence score.

Run from the repo root:
    python tools/noise_test.py
    python tools/noise_test.py --conditions noise:0.5 gyro_bias:0.05      # quicker
    python tools/noise_test.py --root data/unseen_subjects_test_set \
        --list lists/list_test_unseen.txt --out output/noise_test/unseen
"""
import argparse
import csv
import json
import os
import os.path as osp
import sys
import zlib

import numpy as np

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
import eval_common as ec  # noqa: E402

DEFAULT_CONDITIONS = ['noise:0.1', 'noise:0.25', 'noise:0.5', 'noise:1.0',
                      'gyro_bias:0.05', 'gyro_bias:0.2', 'accel_bias:0.1', 'accel_bias:0.3',
                      'drop_gyro', 'drop_accel']
OURS_RF = 'ResidualNav-Backbone + RF'


def corrupt(feat, cond, unit_noise, chan_std):
    f = feat.copy()
    kind, _, val = cond.partition(':')
    if kind == 'noise':
        f += float(val) * chan_std[None, :] * unit_noise
    elif kind == 'gyro_bias':
        f[:, :3] += float(val)
    elif kind == 'accel_bias':
        f[:, 3:6] += float(val)
    elif kind == 'drop_gyro':
        f[:, :3] = 0.0
    elif kind == 'drop_accel':
        f[:, 3:6] = 0.0
    elif kind != 'clean':
        raise ValueError('unknown condition: ' + cond)
    return f


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ec.add_common_args(p, 'output/noise_test/seen')
    p.add_argument('--conditions', nargs='+', default=DEFAULT_CONDITIONS)
    a = p.parse_args()
    for c in a.conditions:                      # fail early on a typo
        corrupt(np.zeros((2, 6), np.float32), c, np.zeros((2, 6), np.float32), np.ones(6))
    conds = ['clean'] + [c for c in a.conditions if c != 'clean']
    os.makedirs(a.out, exist_ok=True)
    S = ec.setup(a)
    V = S['variants']
    w = max(len(v) for v in V)

    ate = {c: {v: [] for v in V} for c in conds}
    rte = {c: {v: [] for v in V} for c in conds}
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
        rng = np.random.default_rng(1234 + zlib.crc32(n.encode()) % 100000)
        unit_noise = rng.standard_normal(feat.shape).astype(np.float32)
        chan_std = feat.std(axis=0)
        for c in conds:
            fc = corrupt(feat, c, unit_noise, chan_std)
            P = ec.streams(S, ec.windows(fc, st), fc[st], ts[st])
            for v in V:
                a_, r_ = ec.ate_rte(ec.recon_traj(ts, st, P[v], gt[0]), gt)
                ate[c][v].append(a_)
                rte[c][v].append(r_)
        print(f'done {n}', flush=True)

    if not used:
        sys.exit('no readable sequences')
    N = len(used)
    res = {'split': S['split'], 'sequences_used': used, 'sequences_skipped': skipped, 'n_sequences': N,
           'models': S['meta'], 'rf': S['rf_info'], 'conditions': conds, 'mean_ate': {}, 'mean_rte': {},
           'pct_increase_ate': {}, 'pct_increase_rte': {}, 'robustness_score': {}, 'wilcoxon_p_vs_' + OURS_RF: {}}
    print(f'\n{N} sequences used, {len(skipped)} skipped | split: {S["split"]}')

    # per-sequence % increase over clean, per condition and metric
    inc_a = {c: {v: (np.array(ate[c][v]) / np.array(ate['clean'][v]) - 1) * 100 for v in V} for c in conds[1:]}
    inc_r = {c: {v: (np.array(rte[c][v]) / np.array(rte['clean'][v]) - 1) * 100 for v in V} for c in conds[1:]}
    for name, d, inc in (('ATE', ate, inc_a), ('RTE', rte, inc_r)):
        print(f'\n{name}: clean value (m), then mean % increase over clean')
        print(f'  {"variant":{w}s} {"clean":>7s} ' + ' '.join(f'{c:>14s}' for c in conds[1:]))
        for v in V:
            base = float(np.mean(d['clean'][v]))
            cells = []
            for c in conds[1:]:
                m = float(np.mean(d[c][v]))
                res['mean_' + name.lower()].setdefault(c, {})[v] = m
                res['pct_increase_' + name.lower()].setdefault(c, {})[v] = float((m / base - 1) * 100)
                cells.append(f'{(m / base - 1) * 100:+13.1f}%')
            res['mean_' + name.lower()].setdefault('clean', {})[v] = base
            print(f'  {v:{w}s} {base:7.3f} ' + ' '.join(cells))

    # robustness score per sequence = mean over conditions of the mean of ATE and RTE % increase
    score_seq = {v: np.mean([(inc_a[c][v] + inc_r[c][v]) / 2 for c in conds[1:]], axis=0) for v in V}
    print('\nRobustness score = mean % increase of (ATE, RTE) over all conditions; lower = more robust.')
    print('Read it together with the absolute errors: a model that is already inaccurate on clean data has less to lose.')
    print(f'  {"variant":{w}s} {"score":>8s} {"clean ATE":>10s} {"ATE, mean of":>13s}   (sorted by score)')
    print(f'  {"":{w}s} {"":>8s} {"":>10s} {"all conditions":>13s}')
    order = sorted(V, key=lambda v: float(np.mean(score_seq[v])))
    for v in order:
        mean_all = float(np.mean([np.mean(ate[c][v]) for c in conds[1:]]))
        res['robustness_score'][v] = float(np.mean(score_seq[v]))
        res.setdefault('ate_mean_over_conditions', {})[v] = mean_all
        print(f'  {v:{w}s} {np.mean(score_seq[v]):7.1f}% {np.mean(ate["clean"][v]):10.3f} {mean_all:13.3f}')
    try:
        from scipy.stats import wilcoxon
        if OURS_RF in V:
            print(f'\nPaired Wilcoxon on the per-sequence score, {OURS_RF} vs each variant '
                  f'({N} sequences; p > 0.05 => no detectable difference)')
            for v in V:
                if v == OURS_RF:
                    continue
                try:
                    pv = float(wilcoxon(score_seq[OURS_RF], score_seq[v]).pvalue)
                except ValueError:
                    pv = float('nan')
                res['wilcoxon_p_vs_' + OURS_RF][v] = pv
                print(f'  vs {v:{w}s} p = {pv:.3f}')
    except Exception as e:
        print('(scipy unavailable, no significance test)', e)

    res['self_check_max_abs_diff'] = ec.self_check(S, used, ate['clean'], rte['clean'])

    # ---- files for the paper
    with open(osp.join(a.out, 'noise_table.csv'), 'w', newline='') as f:
        wr = csv.writer(f)
        wr.writerow(['variant', 'metric', 'clean'] + conds[1:])
        for v in V:
            for name, d in (('ATE', ate), ('RTE', rte)):
                wr.writerow([v, name] + [f'{np.mean(d[c][v]):.4f}' for c in conds])
    with open(osp.join(a.out, 'sequence_stats.csv'), 'w', newline='') as f:
        wr = csv.writer(f)
        wr.writerow(['sequence', 'variant', 'metric'] + conds)
        for i, n in enumerate(used):
            for v in V:
                for name, d in (('ATE', ate), ('RTE', rte)):
                    wr.writerow([n, v, name] + [f'{d[c][v][i]:.4f}' for c in conds])
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        nz = [c for c in conds[1:] if c.startswith('noise:')]
        if nz:
            lv = [0.0] + [float(c.split(':')[1]) for c in nz]
            colors = {m['label']: plt.get_cmap('tab10')(i) for i, m in enumerate(S['models'])}
            fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.6))
            for ax, name, d in zip(axes, ('ATE', 'RTE'), (ate, rte)):
                for v in V:
                    b = v.replace(' + RF', '')
                    ys = [np.mean(d['clean'][v])] + [np.mean(d[c][v]) for c in nz]
                    ax.plot(lv, ys, '--o' if v.endswith('+ RF') else '-o', ms=3, color=colors[b],
                            lw=2.2 if b == 'ResidualNav-Backbone' else 1.0, label=v)
                ax.set_xlabel('noise std (x per-channel signal std)')
                ax.set_ylabel(f'{name} (m)')
                ax.grid(alpha=0.3)
            axes[0].legend(fontsize=6, ncol=2)
            fig.tight_layout()
            fig.savefig(osp.join(a.out, 'noise_curve.png'), dpi=200)
    except Exception as e:
        print('figure skipped:', e)
    with open(osp.join(a.out, 'results.json'), 'w') as f:
        json.dump(res, f, indent=1)
    print('\nwrote', a.out)


if __name__ == '__main__':
    main()
