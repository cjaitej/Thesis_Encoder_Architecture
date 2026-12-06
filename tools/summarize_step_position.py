"""
Print a compact summary of the step-position test results (results.json written by
tools/step_position_test.py): ResidualNav-Backbone, ResidualNav-Backbone + RF and
RoNIN-ResNet by default, or every variant with --all.

    python tools/summarize_step_position.py                       # seen + unseen
    python tools/summarize_step_position.py --all
    python tools/summarize_step_position.py output/step_position_test/seen
"""
import argparse
import json
import os.path as osp

REPO = osp.dirname(osp.dirname(osp.abspath(__file__)))
FOCUS = ['ResidualNav-Backbone', 'ResidualNav-Backbone + RF', 'RoNIN-ResNet']


def summarize(folder, show_all):
    path = osp.join(folder, 'results.json')
    if not osp.isfile(path):
        print(f'== {folder}: results.json not found\n')
        return
    d = json.load(open(path))
    ta, tb = d['test_A'], d['test_B']
    variants = [v for v in ta if isinstance(ta[v], dict) and 'mean_change_mps' in ta[v]]
    shown = variants if show_all else [v for v in FOCUS if v in variants]
    w = max(len(v) for v in shown)
    print(f'== {folder}  [{d.get("split", "?")}]  {d["n_sequences"]} sequences used, '
          f'{len(d["sequences_skipped"])} skipped, {d["windows_per_shift"]} windows per shift, '
          f'mean true speed {d["mean_true_speed_mps"]:.3f} m/s')
    for m in d.get('models', []):
        if m['rf'] is None and (show_all or m['label'] in FOCUS):
            print(f'   {m["label"]:{w}s} {m["params"]:>10,d} params   {m["checkpoint"]}')
    for k, r in d.get('rf', {}).items():
        print(f'   RF ({k}): {r["path"]}  alpha={r["alpha"]} clip={r["clip"]}')

    print('\n   Test A  (window content shifted; mean change in predicted velocity)')
    print(f'   {"variant":{w}s} {"m/s":>8s} {"% speed":>8s} {"median":>8s} {"p90":>8s}')
    for v in shown:
        a = ta[v]
        print(f'   {v:{w}s} {a["mean_change_mps"]:8.4f} {a["change_pct_of_speed"]:7.1f}% '
              f'{a["median_change_mps"]:8.4f} {a["p90_change_mps"]:8.4f}')
    wk = ta.get('wilcoxon_p_vs_ResidualNav-Backbone + RF')
    if wk:
        print('   paired Wilcoxon p, ResidualNav-Backbone + RF vs: ' +
              ', '.join(f'{v} {p:.3f}' for v, p in wk.items() if show_all or v in FOCUS))

    lags = list(tb)
    print('\n   Test B  (windows `lag` apart; prediction drift / excess over true change, m/s)')
    print(f'   {"variant":{w}s} ' + ' '.join(f'{k.split("_")[-1]:>17s}' for k in lags))
    print(f'   {"true velocity change":{w}s} ' + ' '.join(f'{tb[k]["true_change_mps"]:17.4f}' for k in lags))
    for v in shown:
        print(f'   {v:{w}s} ' + ' '.join(
            f'{tb[k][v]["drift_mps"]:.4f} / {tb[k][v]["excess_over_true_mps"]:.4f}'.rjust(17) for k in lags))

    sc = d.get('self_check', {})
    if sc:
        bad = {v: s['max_abs_diff'] for v, s in sc.items() if s['max_abs_diff'] >= 5e-5}
        print('\n   Self-check vs pipeline losses.csv: ' +
              ('all variants agree (max |diff| %.1e)' % max(s['max_abs_diff'] for s in sc.values()) if not bad
               else 'MISMATCH ' + ', '.join(f'{v} ({x:.1e})' for v, x in bad.items())))
    print()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('folders', nargs='*', default=[osp.join(REPO, 'output/step_position_test/seen'),
                                                 osp.join(REPO, 'output/step_position_test/unseen')])
    p.add_argument('--all', action='store_true', help='show every variant, not just ours and ResNet')
    a = p.parse_args()
    for f in a.folders:
        summarize(f, a.all)


if __name__ == '__main__':
    main()
