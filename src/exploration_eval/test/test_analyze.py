"""Tests for analyze: statistics, censoring, paired comparison, outputs."""

import csv
import json
import os
import re

import numpy as np
import pytest

from exploration_eval import analyze as an


def make_run(batch, method, seed, t90, expl, path=100.0, rooms=0, t99=None, valid=True, rtf=0.95, host='pc1'):
    rid = f'w__{method}__r2__s{seed:02d}'
    d = os.path.join(batch, rid)
    os.makedirs(d)
    json.dump({'run_id': rid, 'world': 'w', 'method': method, 'n_robots': 2, 'seed': seed,
               'status': 'finished' if valid else 'crashed', 'valid': valid}, open(os.path.join(d, 'run_meta.json'), 'w'))
    s = {'coverage': {'final': 0.99, 't50': t90 / 3, 't90': t90, 't95': t90 + 20, 't99': t99},
         't_all_finished': expl, 'overlap': {'at_t90': 0.4}, 'n_rooms_multi_entered': rooms,
         'per_robot': {'robot1': {'path_m': path / 2, 'idle_s': 0.0, 't_home': expl + 50,
                                  'goals': {'aborted': 0}, 'map': {'occ_precision_aligned': 0.9, 'ssim': 0.88}},
                       'robot2': {'path_m': path / 2, 'idle_s': 0.0, 't_home': expl + 60,
                                  'goals': {'aborted': 1}, 'map': {'occ_precision_aligned': 0.92, 'ssim': 0.9}}},
         'comms': {'groups': {'coordination': {'Bps': 1000.0}}},
         'health': {'rtf_mean': rtf, 'rtf_min': rtf - 0.05, 'clock_stalls': 0}, 'status': 'final',
         'meta': {'host': host},
         'cpu': {'exploration': {'robot1': {'cpu_mean': 60.0}, 'robot2': {'cpu_mean': 62.0}}}}
    json.dump(s, open(os.path.join(d, 'summary.json'), 'w'))
    with open(os.path.join(d, 'timeseries.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['t_rel', 'coverage', 'robot1_x', 'robot1_y'])
        for t in range(-2, int(expl) + 1, 5):
            w.writerow([t, min(0.99, max(0.1, t / (expl * 0.8))), 0.1 * t, 0.0])


@pytest.fixture
def batches(tmp_path):
    a, b = str(tmp_path / 'ref'), str(tmp_path / 'new')
    rng = np.random.default_rng(0)
    for seed in range(1, 11):
        base = 400 + 40 * rng.standard_normal()                  # per-seed difficulty, shared by both methods
        make_run(a, 'ref', seed, t90=base, expl=base + 200, path=200, rooms=2, t99=base + 150 if seed <= 8 else None)
        make_run(b, 'new', seed, t90=base - 30 + 5 * rng.standard_normal(), expl=base + 200 + 3 * rng.standard_normal(),
                 path=150, rooms=0, t99=base + 120)
    make_run(b, 'new', 99, t90=1, expl=1, valid=False)          # invalid: must be left out
    return a, b


def test_every_metric_is_extracted_from_a_complete_summary(tmp_path):
    make_run(str(tmp_path), 'm', 1, t90=300.0, expl=500.0, t99=450.0)
    d = os.path.join(str(tmp_path), 'w__m__r2__s01')
    s = json.load(open(os.path.join(d, 'summary.json')))
    s['comms']['groups']['mapping'] = {'Bps': 7709.1}
    s['cpu']['nav2'] = {'robot1': {'cpu_mean': 100.0}, 'robot2': {'cpu_mean': 106.0}}
    for m in an.METRICS:
        assert m.get(s) is not None, m.key          # an extractor that fails would silently give '-'
    assert an.METRIC_BY_KEY['comm_coordination'].get(s) == pytest.approx(1.0)
    assert an.METRIC_BY_KEY['comm_mapping'].get(s) == pytest.approx(7.7091)
    assert all(m.short for m in an.METRICS)


def test_validity_rule_from_data(tmp_path, capsys):
    b = str(tmp_path / 'b')
    make_run(b, 'm', 1, t90=300, expl=500, rtf=0.95)
    make_run(b, 'm', 2, t90=300, expl=500, rtf=0.86)            # lowest 0.81: valid unless --min-rtf-min 0.85
    make_run(b, 'm', 3, t90=300, expl=500, rtf=0.80)            # mean below 0.85: left out
    make_run(b, 'm', 4, t90=300, expl=500, valid=False)         # crashed
    out = str(tmp_path / 'a')
    assert an.main([b, '--out', out]) == 0
    txt = capsys.readouterr().out
    assert '2 runs analysed, 2 left out' in txt
    assert 'mean real-time factor 0.800 < 0.85' in txt and 'status crashed' in txt
    report = open(os.path.join(out, 'report.md')).read()
    assert report.startswith('# Analysis report') and 'Validity rule:' in report
    assert an.main([b, '--out', out, '--min-rtf-min', '0.85']) == 0
    assert 'lowest real-time factor 0.810 < 0.85' in capsys.readouterr().out
    assert an.main([b, '--out', out, '--min-rtf-mean', '0.75']) == 0
    assert '3 runs analysed, 1 left out' in capsys.readouterr().out


def test_machines_are_reported(tmp_path, capsys):
    b = str(tmp_path / 'b')
    make_run(b, 'm', 1, t90=300, expl=500, host='laptop')
    make_run(b, 'm', 2, t90=300, expl=500, host='uni-pc')
    out = str(tmp_path / 'a')
    an.main([b, '--out', out])
    assert 'WARNING: runs from 2 machines' in capsys.readouterr().out
    assert 'only comparable within one machine' in open(os.path.join(out, 'report.md')).read()


def test_times_before_first_motion_count_as_zero(tmp_path):
    b = str(tmp_path / 'b')
    for seed, t90 in ((1, -9.0), (2, 30.0), (3, 60.0)):     # make_run sets t50 = t90 / 3
        make_run(b, 'm', seed, t90=t90, expl=200)
    runs = an.load_runs([b])
    assert sorted(r.values['t50'] for r in runs) == [0.0, 10.0, 20.0]
    assert sorted(r.values['t90'] for r in runs) == [0.0, 30.0, 60.0]
    assert [sorted(r.at_start) for r in runs if r.seed == 1] == [['t50', 't90']]
    out = str(tmp_path / 'a')
    assert an.main([b, '--out', out]) == 0
    report = open(os.path.join(out, 'report.md')).read()
    assert 'Time to 50% coverage: reached before the first robot moved in 1 of 3 runs' in report
    t50_row = [ln for ln in report.splitlines() if ln.startswith('| Time to 50% coverage')][0]
    assert not re.search(r'-\d', t50_row), t50_row                  # no negative times in the table


def test_describe_and_censoring():
    d = an.describe([10.0, 20.0, None, 30.0])
    assert d['n'] == 4 and d['n_reached'] == 3 and d['mean'] == pytest.approx(20.0)
    assert d['ci_lo'] < 20.0 < d['ci_hi'] and d['median'] == 20.0
    assert an.describe([None, None])['mean'] is None


def test_bootstrap_ci_covers_true_mean():
    rng = np.random.default_rng(5)
    hits = sum(lo <= 50.0 <= hi for lo, hi in
               (an.bootstrap_ci(rng.normal(50, 10, 10), n_boot=2000, seed=i) for i in range(200)))
    assert 0.85 <= hits / 200 <= 0.99            # ~95% nominal; percentile bootstrap is a bit narrow at n=10


def test_permutation_p():
    rng = np.random.default_rng(1)
    a = rng.normal(0, 1, 10)
    assert an.permutation_p(a, a + 2.0, paired=True) < 0.01
    assert an.permutation_p(a, a + rng.normal(0, 1, 10) * 0.01, paired=True) > 0.05
    assert an.permutation_p(a, rng.normal(3, 1, 10), paired=False) < 0.01


def test_paired_comparison_removes_seed_effect(batches):
    runs = an.load_runs(list(batches))
    ref = [r for r in runs if r.method == 'ref']
    new = [r for r in runs if r.method == 'new' and r.valid]
    c = an.compare(ref, new, an.METRIC_BY_KEY['t90'])
    assert c['paired'] and c['diff'] == pytest.approx(-30, abs=4) and c['ci_hi'] < 0 and c['p'] < 0.01
    c = an.compare(ref, new, an.METRIC_BY_KEY['exploration_time'])
    assert c['p'] > 0.05                                         # only noise differs


def test_outputs(batches, tmp_path, capsys):
    out = str(tmp_path / 'analysis')
    assert an.main(list(batches) + ['--out', out, '--label', 'new=Ours', '--label', 'ref=Base',
                                    '--reference', 'ref', '--label', 'w=World W']) == 0
    out_txt = capsys.readouterr().out
    assert '1 left out' in out_txt and 'status crashed' in out_txt
    for f in ('report.md', 'runs_metrics.csv', 'stats.csv', 'comparisons.csv', 'table_main.tex',
              'figures/coverage_w_r2.pdf', 'figures/coverage_w_r2.png', 'figures/metrics_w_r2.pdf'):
        assert os.path.isfile(os.path.join(out, f)), f
    for f in os.listdir(os.path.join(out, 'figures')):
        if f.endswith('.pdf'):
            assert b'/Type3' not in open(os.path.join(out, 'figures', f), 'rb').read(), f   # TrueType only
    tex = open(os.path.join(out, 'table_main.tex')).read()
    assert 'World W (2)' in tex and 'T90 [s]' in tex
    ours = [ln for ln in tex.splitlines() if '& Ours &' in ln][0]
    base = [ln for ln in tex.splitlines() if '& Base &' in ln or ln.startswith('World W (2) & Base')][0]
    assert ours.count(r'\textbf') == 4        # T90, T99, path, shared rooms: clear wins
    assert r'\textbf' not in base             # exploration time: no clear winner -> no bold
    assert r'$^{\dagger}$' in base            # T99 not reached in 2 of 10 reference runs
    report = open(os.path.join(out, 'report.md')).read()
    assert '8/10' in report and 'clear difference' in report and 'not distinguishable' in report
    rows = list(csv.DictReader(open(os.path.join(out, 'stats.csv'))))
    t99 = [r for r in rows if r['method'] == 'ref' and r['metric'] == 't99'][0]
    assert t99['n'] == '10' and t99['n_reached'] == '8'


def test_scaling_figure_with_several_robot_counts(tmp_path):
    b = str(tmp_path / 'b')
    for n, base in ((2, 500), (3, 400), (4, 330)):
        for seed in range(1, 6):
            make_run(b, 'm', seed + 10 * n, t90=base + seed, expl=base + 200)
            d = os.path.join(b, f'w__m__r2__s{seed + 10 * n:02d}')
            meta = json.load(open(os.path.join(d, 'run_meta.json')))
            meta['n_robots'] = n
            json.dump(meta, open(os.path.join(d, 'run_meta.json'), 'w'))
    out = str(tmp_path / 'a')
    assert an.main([b, '--out', out]) == 0
    assert os.path.isfile(os.path.join(out, 'figures', 'scaling_w_t90.pdf'))



def test_trajectory_seed_modes(batches, tmp_path):
    runs = [r for r in an.load_runs(list(batches)) if r.valid]
    groups = {}
    for r in runs:
        groups.setdefault((r.world, r.n_robots, r.method), []).append(r)
    methods = ['ref', 'new']
    pick = lambda mode: sorted((r.method, r.seed) for r in an.trajectory_runs(groups, methods, 'w', 2, mode))
    own = {m: an.median_run(groups[('w', 2, m)]).seed for m in methods}
    assert pick('median') == sorted(own.items())                       # default: each method's own median
    assert pick('ref-median') == [('new', own['ref']), ('ref', own['ref'])]
    assert pick('3') == [('new', 3), ('ref', 3)]
    assert pick('42') == []                                            # seed not run: skipped, no crash
    assert an.main(list(batches) + ['--out', str(tmp_path / 'a'), '--trajectory-seed', 'ref-median']) == 0
    with pytest.raises(SystemExit):
        an.main(list(batches) + ['--out', str(tmp_path / 'b'), '--trajectory-seed', 'best'])


def test_timeout_after_all_robots_finished_is_relabelled(tmp_path, capsys):
    """run_batch's time limit can fire while it still waits for homing: such a run
    finished exploring and counts as 'finished_no_home'; a robot that never finished
    (or lost its heartbeat) keeps the run a timeout."""
    b = str(tmp_path / 'b')
    for seed in (1, 2, 3, 4):
        make_run(b, 'm', seed, t90=300, expl=500)
    cases = {2: ('timeout', [600.0, 610.0], [False, False]),     # all finished -> relabelled, valid
             3: ('timeout', [600.0, None], [False, False]),      # robot2 never finished -> stays timeout
             4: ('timeout', [600.0, 610.0], [False, True])}      # robot2 heartbeat lost -> stays timeout
    for seed, (status, fin, lost) in cases.items():
        d = os.path.join(b, f'w__m__r2__s{seed:02d}')
        meta = json.load(open(os.path.join(d, 'run_meta.json')))
        meta['status'], meta['valid'] = status, False
        json.dump(meta, open(os.path.join(d, 'run_meta.json'), 'w'))
        s = json.load(open(os.path.join(d, 'summary.json')))
        for (name, pr), f, l in zip(sorted(s['per_robot'].items()), fin, lost):
            pr['t_finished'], pr['heartbeat_lost'] = f, l
        json.dump(s, open(os.path.join(d, 'summary.json'), 'w'))
    runs = {r.seed: r for r in an.load_runs([b])}
    assert runs[2].status == 'finished_no_home' and runs[2].relabelled
    assert runs[3].status == 'timeout' and not runs[3].relabelled
    assert runs[4].status == 'timeout' and not runs[4].relabelled
    out = str(tmp_path / 'a')
    assert an.main([b, '--out', out]) == 0
    txt = capsys.readouterr().out
    assert '2 runs analysed, 2 left out' in txt
    assert '1 run(s) relabelled timeout -> finished_no_home' in txt and 'w__m__r2__s02' in txt
    assert 'status timeout' in txt
    report = open(os.path.join(out, 'report.md')).read()
    assert '1 run(s) relabelled from "timeout"' in report and '- w__m__r2__s02' in report
