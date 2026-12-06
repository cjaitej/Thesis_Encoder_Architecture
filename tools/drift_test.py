"""
Long-horizon drift test (test 5): how fast does each model's trajectory error grow?

The velocity stream of every model (and of model + RF) is integrated into a
trajectory exactly like the evaluation pipeline, then, per sequence:
  * ATE and RTE (1 min)                       -- the paper's numbers (self-checked)
  * RTE over 2- and 5-minute windows          -- how drift behaves on longer horizons
                                                 (only sequences longer than the window;
                                                 every variant uses the same sequences)
  * position error e(t) after t = 1, 2, 5 min -- error accumulated since the start,
                                                 in metres and as % of distance walked
  * drift rate (m/min)                        -- least-squares slope of e(t) through the origin
  * mean e(t) curve                           -- figure

Question answered: does the RF's bias removal (and our backbone) slow the growth
of error compared with the other models? Wilcoxon p-values are paired over
sequences, ResidualNav-Backbone + RF against each other variant.

Run from the repo root:
    python tools/drift_test.py
    python tools/drift_test.py --root data/unseen_subjects_test_set \
        --list lists/list_test_unseen.txt --out output/drift_test/unseen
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
from metric import compute_relative_trajectory_error  # noqa: E402

RTE_MIN = [2, 5]                    # extra RTE windows, minutes
EVAL_T = [60, 120, 300]             # e(t) report times, seconds
GRID = np.arange(0, 601, 5.0)       # curve grid, seconds
OURS_RF = 'ResidualNav-Backbone + RF'


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ec.add_common_args(p, 'output/drift_test/seen')
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    S = ec.setup(a)
    V = S['variants']
    w = max(len(v) for v in V)

    ate = {v: [] for v in V}
    rte = {v: [] for v in V}
    rte_long = {v: {m: [] for m in RTE_MIN} for v in V}          # NaN where the sequence is too short
    e_at = {v: {t: [] for t in EVAL_T} for v in V}                # metres, NaN if too short
    pct_at = {v: {t: [] for t in EVAL_T} for v in V}              # % of distance walked
    rate = {v: [] for v in V}                                     # m / min
    curve = {v: [] for v in V}                                    # (len(GRID),) NaN beyond the sequence
    used, skipped, durations = [], [], []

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
        P = ec.streams(S, ec.windows(feat, st), feat[st], ts[st])
        tt = ts - ts[0]
        durations.append(float(tt[-1]))
        cumd = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(gt, axis=0), axis=1))])
        idx_grid = np.searchsorted(tt, GRID)
        ok_grid = GRID <= tt[-1]
        for v in V:
            pos = ec.recon_traj(ts, st, P[v], gt[0])
            a_, r_ = ec.ate_rte(pos, gt)
            ate[v].append(a_)
            rte[v].append(r_)
            for m in RTE_MIN:
                delta = m * ec.PRED_PER_MIN
                rte_long[v][m].append(compute_relative_trajectory_error(pos, gt, delta=delta)
                                      if pos.shape[0] > delta else np.nan)
            e = np.linalg.norm(pos - gt, axis=1)
            for t in EVAL_T:
                if tt[-1] >= t:
                    i = int(np.searchsorted(tt, t))
                    e_at[v][t].append(float(e[i]))
                    pct_at[v][t].append(float(100 * e[i] / max(cumd[i], 1e-9)))
                else:
                    e_at[v][t].append(np.nan)
                    pct_at[v][t].append(np.nan)
            rate[v].append(float(60 * np.sum(e * tt) / np.sum(tt * tt)))
            c = np.full(len(GRID), np.nan)
            c[ok_grid] = e[np.minimum(idx_grid[ok_grid], len(e) - 1)]
            curve[v].append(c)
        print(f'done {n}  ({tt[-1] / 60:.1f} min)', flush=True)

    if not used:
        sys.exit('no readable sequences')
    dur = np.array(durations)
    res = {'split': S['split'], 'sequences_used': used, 'sequences_skipped': skipped, 'n_sequences': len(used),
           'duration_min': {'mean': float(dur.mean() / 60), 'min': float(dur.min() / 60), 'max': float(dur.max() / 60)},
           'models': S['meta'], 'rf': S['rf_info'], 'ate': {}, 'rte_1min': {}, 'rte_long': {}, 'e_at': {},
           'pct_at': {}, 'drift_rate_m_per_min': {}, 'wilcoxon_p': {}}
    n_long = {m: int(np.sum(~np.isnan(rte_long[V[0]][m]))) for m in RTE_MIN}
    n_t = {t: int(np.sum(~np.isnan(e_at[V[0]][t]))) for t in EVAL_T}
    print(f'\n{len(used)} sequences used, {len(skipped)} skipped | split: {S["split"]} | duration '
          f'mean {dur.mean() / 60:.1f} min (min {dur.min() / 60:.1f}, max {dur.max() / 60:.1f})')
    print('sequences long enough: ' + ', '.join(f'{m} min: {n_long[m]}' for m in RTE_MIN) + ' | ' +
          ', '.join(f'e({t // 60} min): {n_t[t]}' for t in EVAL_T))

    print('\nTrajectory error (mean over sequences)')
    hdr = f'  {"variant":{w}s} {"ATE":>7s} {"RTE 1m":>7s} ' + ' '.join(f'{f"RTE {m}m":>7s}' for m in RTE_MIN) + \
          ' ' + ' '.join(f'{f"e({t // 60}m)":>7s}' for t in EVAL_T) + ' ' + \
          ' '.join(f'{f"%dist {t // 60}m":>9s}' for t in EVAL_T) + f' {"m/min":>7s}'
    print(hdr)
    for v in V:
        rl = {m: float(np.nanmean(rte_long[v][m])) if n_long[m] else float('nan') for m in RTE_MIN}
        ea = {t: float(np.nanmean(e_at[v][t])) if n_t[t] else float('nan') for t in EVAL_T}
        pa = {t: float(np.nanmean(pct_at[v][t])) if n_t[t] else float('nan') for t in EVAL_T}
        res['ate'][v] = float(np.mean(ate[v]))
        res['rte_1min'][v] = float(np.mean(rte[v]))
        res['rte_long'][v] = {f'{m}min': rl[m] for m in RTE_MIN}
        res['e_at'][v] = {f'{t}s': ea[t] for t in EVAL_T}
        res['pct_at'][v] = {f'{t}s': pa[t] for t in EVAL_T}
        res['drift_rate_m_per_min'][v] = float(np.mean(rate[v]))
        print(f'  {v:{w}s} {np.mean(ate[v]):7.3f} {np.mean(rte[v]):7.3f} ' +
              ' '.join(f'{rl[m]:7.3f}' for m in RTE_MIN) + ' ' + ' '.join(f'{ea[t]:7.2f}' for t in EVAL_T) + ' ' +
              ' '.join(f'{pa[t]:8.2f}%' for t in EVAL_T) + f' {np.mean(rate[v]):7.3f}')

    try:
        from scipy.stats import wilcoxon
        if OURS_RF in V:
            print(f'\nPaired Wilcoxon over sequences, {OURS_RF} vs each variant (p > 0.05 => no detectable difference)')
            print(f'  {"vs":{w}s} {"ATE":>7s} {"RTE 1m":>7s} {"drift rate":>11s}')
            for v in V:
                if v == OURS_RF:
                    continue
                row = {}
                for name, d in (('ate', ate), ('rte_1min', rte), ('drift_rate', rate)):
                    try:
                        row[name] = float(wilcoxon(d[OURS_RF], d[v]).pvalue)
                    except ValueError:
                        row[name] = float('nan')
                res['wilcoxon_p'][v] = row
                print(f'  {v:{w}s} {row["ate"]:7.3f} {row["rte_1min"]:7.3f} {row["drift_rate"]:11.3f}')
    except Exception as e:
        print('(scipy unavailable, no significance test)', e)

    res['self_check_max_abs_diff'] = ec.self_check(S, used, ate, rte)

    # ---- files for the paper
    cm = {v: np.nanmean(np.stack(curve[v]), axis=0) for v in V}
    cn = np.sum(~np.isnan(np.stack(curve[V[0]])), axis=0)
    with open(osp.join(a.out, 'drift_curve.csv'), 'w', newline='') as f:
        wr = csv.writer(f)
        wr.writerow(['t_seconds', 'n_sequences'] + V)
        for i, t in enumerate(GRID):
            if cn[i] >= 3:
                wr.writerow([t, cn[i]] + [f'{cm[v][i]:.4f}' for v in V])
    with open(osp.join(a.out, 'sequence_stats.csv'), 'w', newline='') as f:
        wr = csv.writer(f)
        wr.writerow(['sequence', 'duration_s'] + [f'{v} {k}' for v in V for k in ('ate', 'rte1m', 'drift_m_per_min')])
        for i, n in enumerate(used):
            wr.writerow([n, f'{durations[i]:.1f}'] + [f'{x[v][i]:.4f}' for v in V for x in (ate, rte, rate)])
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        base = [m['label'] for m in S['models']]
        colors = {b: plt.get_cmap('tab10')(i) for i, b in enumerate(base)}
        fig, ax = plt.subplots(figsize=(6.6, 3.9))
        keep = cn >= max(3, int(0.3 * len(used)))
        for v in V:
            b = v.replace(' + RF', '')
            ax.plot(GRID[keep] / 60, cm[v][keep], '--' if v.endswith('+ RF') else '-', color=colors[b],
                    lw=2.2 if b == 'ResidualNav-Backbone' else 1.0, label=v)
        ax.set_xlabel('elapsed time (min)')
        ax.set_ylabel('mean position error (m)')
        ax.grid(alpha=0.3)
        ax.legend(fontsize=6, ncol=2)
        fig.tight_layout()
        fig.savefig(osp.join(a.out, 'drift_curve.png'), dpi=200)
    except Exception as e:
        print('figure skipped:', e)
    with open(osp.join(a.out, 'results.json'), 'w') as f:
        json.dump(res, f, indent=1)
    print('\nwrote', a.out)


if __name__ == '__main__':
    main()
