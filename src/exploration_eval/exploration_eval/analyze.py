"""analyze: turn batch folders into statistics, figures, tables and a report.

  ros2 run exploration_eval analyze <batch folder> [<batch folder> ...]
        [--out DIR] [--label ours="Ours"] [--reference ours]
        [--min-rtf-mean 0.85] [--min-rtf-min X] [--include-invalid]

Validity is decided here, from each run's data, under one stated rule (so old
batches can be re-analysed under a different rule without re-running):
finished (also with a robot not home), final summary, no clock stalls, and a
mean real-time factor >= --min-rtf-mean (optionally also the lowest 5-s value
>= --min-rtf-min). Runs from more than one machine are reported.

A run that run_batch stopped at its time limit although every robot had already
finished exploring (no heartbeat lost) counts as finished with a robot not home:
the limit only cut the wait for homing (run_batch checks the time limit before
the homing cap can expire). Such runs are listed in the report as relabelled.

Runs are grouped by (world, number of robots, method). For every metric:
mean with a 95 % bootstrap confidence interval, median and quartiles. Times
that a run never reached (e.g. T99) are counted as "not reached" and left out
of the statistics, never silently set to a value. With several methods, each
is compared with the reference method: difference of means with a 95 % CI,
relative change, and a permutation-test p-value (paired by seed when the
same seeds were run, which removes the start-pose effect).

Output folder (default: <first batch>/analysis):
  report.md          readable summary
  runs_metrics.csv   one row per run
  stats.csv          per group and metric
  comparisons.csv    each method vs the reference (if several methods)
  table_main.tex     booktabs table (LaTeX; best value in bold)
  figures/*.pdf|png  coverage curves, metric distributions, robot-count
                     scaling, example trajectories
Figures are sized for an IEEE column (3.5 in) with 8 pt fonts, Times-like,
TrueType-embedded (IEEE PDF eXpress rejects Type 3 fonts), colour-blind safe.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from dataclasses import dataclass, field

import numpy as np

# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def _robots(s):
    return list(s.get('per_robot', {}).values())


def _mean_over_robots(s, fn):
    vals = [fn(r) for r in _robots(s)]
    vals = [v for v in vals if v is not None]
    return float(np.mean(vals)) if vals else None


def _cpu(s, cat):
    d = s.get('cpu', {}).get(cat, {})
    vals = [v['cpu_mean'] for k, v in d.items() if k != 'shared']
    return float(np.mean(vals)) if vals else None


def _max_home(s):
    homes = [r.get('t_home') for r in _robots(s)]
    return max(homes) if homes and all(h is not None for h in homes) else None


@dataclass
class Metric:
    key: str
    label: str            # axis / table label
    unit: str
    get: object           # summary dict -> value or None
    better: str           # 'lower' | 'higher' | '' (no ranking)
    scale: float = 1.0    # display scale (e.g. fraction -> %)
    censored: bool = False   # None means "not reached" (not missing data)
    fmt: str = '{:.0f}'
    short: str = ''          # compact header for the summary tables


METRICS = [
    Metric('t50', 'Time to 50% coverage', 's', lambda s: s['coverage'].get('t50'), 'lower', censored=True, short='T50'),
    Metric('t90', 'Time to 90% coverage', 's', lambda s: s['coverage'].get('t90'), 'lower', censored=True, short='T90'),
    Metric('t95', 'Time to 95% coverage', 's', lambda s: s['coverage'].get('t95'), 'lower', censored=True, short='T95'),
    Metric('t99', 'Time to 99% coverage', 's', lambda s: s['coverage'].get('t99'), 'lower', censored=True, short='T99'),
    Metric('exploration_time', 'Exploration time', 's', lambda s: s.get('t_all_finished'), 'lower', censored=True, short='Exploration'),
    Metric('mission_time', 'Mission time (all home)', 's', _max_home, 'lower', censored=True, short='Mission'),
    Metric('coverage_final', 'Final coverage', '%', lambda s: s['coverage'].get('final'), 'higher', 100.0,
           fmt='{:.1f}', short='Coverage'),
    Metric('overlap_t90', 'Overlap at T90', '%', lambda s: s.get('overlap', {}).get('at_t90'), 'lower', 100.0, short='Overlap'),
    Metric('rooms_multi', 'Rooms entered by >1 robot', '', lambda s: s.get('n_rooms_multi_entered'), 'lower',
           fmt='{:.1f}', short='Shared rooms'),
    Metric('path_total', 'Total path length', 'm',
           lambda s: sum(r.get('path_m', 0.0) for r in _robots(s)) if _robots(s) else None, 'lower', short='Path'),
    Metric('path_max', 'Longest robot path', 'm',
           lambda s: max(r.get('path_m', 0.0) for r in _robots(s)) if _robots(s) else None, 'lower', short='Max. path'),
    Metric('idle_total', 'Idle time (sum)', 's',
           lambda s: sum(r.get('idle_s', 0.0) for r in _robots(s)) if _robots(s) else None, 'lower', short='Idle'),
    Metric('goals_aborted', 'Aborted goals', '',
           lambda s: sum(r.get('goals', {}).get('aborted', 0) for r in _robots(s)) if _robots(s) else None,
           'lower', fmt='{:.1f}', short='Aborts'),
    Metric('comm_coordination', 'Coordination traffic', 'kB/s',
           lambda s: _div(s.get('comms', {}).get('groups', {}).get('coordination', {}).get('Bps'), 1000.0),
           'lower', fmt='{:.2f}', short='Coord. traffic'),
    Metric('comm_mapping', 'Map-sharing traffic', 'kB/s',
           lambda s: _div(s.get('comms', {}).get('groups', {}).get('mapping', {}).get('Bps'), 1000.0),
           'lower', fmt='{:.2f}', short='Map traffic'),
    Metric('cpu_exploration', 'Exploration CPU per robot', '% core', lambda s: _cpu(s, 'exploration'), 'lower', short='CPU expl.'),
    Metric('cpu_nav2', 'Nav2 CPU per robot', '% core', lambda s: _cpu(s, 'nav2'), 'lower', short='CPU Nav2'),
    Metric('map_precision', 'Map wall precision (aligned)', '%',
           lambda s: _mean_over_robots(s, lambda r: r.get('map', {}).get('occ_precision_aligned')), 'higher', 100.0,
           fmt='{:.1f}', short='Map prec.'),
    Metric('map_ssim', 'Map SSIM', '',
           lambda s: _mean_over_robots(s, lambda r: r.get('map', {}).get('ssim')), 'higher', fmt='{:.3f}', short='SSIM'),
    Metric('rtf_mean', 'Real-time factor', '', lambda s: s.get('health', {}).get('rtf_mean'), '', fmt='{:.2f}', short='RTF'),
    Metric('rtf_min', 'Lowest real-time factor (5 s)', '', lambda s: s.get('health', {}).get('rtf_min'), '',
           fmt='{:.2f}', short='RTF min'),
]
METRIC_BY_KEY = {m.key: m for m in METRICS}

# Times measured from the first robot motion. A coverage level the robots already
# see before anyone moves would come out negative; it counts as 0 s ("at start").
TIME_FROM_START = ('t50', 't90', 't95', 't99')

# Which metrics appear in the summary table and the main distribution figure.
TABLE_METRICS = ['t90', 't99', 'exploration_time', 'path_total', 'overlap_t90', 'rooms_multi']
PANEL_METRICS = ['t90', 'exploration_time', 'path_total', 'rooms_multi']


def _div(v, d):
    return None if v is None else v / d


# ---------------------------------------------------------------------------
# Loading runs
# ---------------------------------------------------------------------------

@dataclass
class Run:
    run_id: str
    run_dir: str
    world: str
    method: str
    n_robots: int
    seed: int
    valid: bool
    status: str
    values: dict = field(default_factory=dict)   # metric key -> display-scaled value or None
    curve: tuple | None = None                   # (t_rel array, coverage % array)
    summary_final: bool = False
    clock_stalls: int = 0
    host: str = ''
    invalid_reasons: list = field(default_factory=list)
    at_start: set = field(default_factory=set)    # time metrics reached before the first motion
    relabelled: bool = False                      # 'timeout' after every robot had finished -> 'finished_no_home'


def _read_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def load_curve(run_dir: str):
    path = os.path.join(run_dir, 'timeseries.csv')
    try:
        with open(path) as f:
            rows = list(csv.DictReader(f))
    except OSError:
        return None
    t, c = [], []
    for r in rows:
        if r.get('t_rel') in ('', None) or r.get('coverage') in ('', None):
            continue
        t.append(float(r['t_rel']))
        c.append(100.0 * float(r['coverage']))
    return (np.array(t), np.array(c)) if t else None


def load_runs(batch_dirs: list) -> list:
    runs = []
    for b in batch_dirs:
        for d in sorted(os.listdir(b)):
            run_dir = os.path.join(b, d)
            if '.attempt' in d or not os.path.isdir(run_dir):
                continue
            meta = _read_json(os.path.join(run_dir, 'run_meta.json'))
            summary = _read_json(os.path.join(run_dir, 'summary.json'))
            if meta is None:
                continue
            run = Run(meta['run_id'], run_dir, meta['world'], meta['method'], int(meta['n_robots']),
                      int(meta['seed']), bool(meta.get('valid')), meta.get('status', ''))
            if summary is not None:
                run.summary_final = summary.get('status') == 'final'
                run.clock_stalls = int(summary.get('health', {}).get('clock_stalls') or 0)
                run.host = str(summary.get('meta', {}).get('host', ''))
                for m in METRICS:
                    try:
                        v = m.get(summary)
                    except (KeyError, TypeError, ValueError):
                        v = None
                    run.values[m.key] = None if v is None else float(v) * m.scale
                    if m.key in TIME_FROM_START and run.values[m.key] is not None and run.values[m.key] <= 0.0:
                        run.values[m.key] = 0.0
                        run.at_start.add(m.key)
                run.curve = load_curve(run_dir)
                if run.status == 'timeout' and exploration_finished(summary):
                    run.status, run.relabelled = 'finished_no_home', True
            runs.append(run)
    return runs


def exploration_finished(summary: dict) -> bool:
    """True if every robot finished exploring and none lost its heartbeat."""
    per_robot = summary.get('per_robot') or {}
    return bool(per_robot) and all(r.get('t_finished') is not None and not r.get('heartbeat_lost')
                                   for r in per_robot.values())


FINISHED = ('finished', 'finished_no_home')


def judge(run: Run, min_rtf_mean: float, min_rtf_min: float | None = None) -> tuple:
    """(valid, reasons) under the stated rule; see the module docstring."""
    why = []
    if run.status not in FINISHED:
        why.append(f'status {run.status}')
    if not run.summary_final:
        why.append('no final summary')
    if run.clock_stalls:
        why.append(f'{run.clock_stalls} clock stall(s)')
    rm, rn = run.values.get('rtf_mean'), run.values.get('rtf_min')
    if rm is not None and rm < min_rtf_mean:
        why.append(f'mean real-time factor {rm:.3f} < {min_rtf_mean}')
    if min_rtf_min is not None and rn is not None and rn < min_rtf_min:
        why.append(f'lowest real-time factor {rn:.3f} < {min_rtf_min}')
    return not why, why


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

N_BOOT = 10000


def bootstrap_ci(x: np.ndarray, level: float = 0.95, n_boot: int = N_BOOT, seed: int = 0) -> tuple:
    """Percentile bootstrap CI of the mean (nan for fewer than 2 values)."""
    x = np.asarray(x, dtype=float)
    if x.size < 2:
        return (float('nan'), float('nan'))
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, x.size, size=(n_boot, x.size))].mean(axis=1)
    a = (1.0 - level) / 2.0
    return float(np.quantile(means, a)), float(np.quantile(means, 1.0 - a))


def describe(values: list) -> dict:
    """Statistics of a list that may contain None ('not reached')."""
    x = np.array([v for v in values if v is not None], dtype=float)
    out = {'n': len(values), 'n_reached': int(x.size)}
    if x.size == 0:
        return dict(out, mean=None, ci_lo=None, ci_hi=None, median=None, q1=None, q3=None, std=None)
    lo, hi = bootstrap_ci(x)
    return dict(out, mean=float(x.mean()), ci_lo=lo, ci_hi=hi, median=float(np.median(x)),
                q1=float(np.quantile(x, 0.25)), q3=float(np.quantile(x, 0.75)),
                std=float(x.std(ddof=1)) if x.size > 1 else 0.0)


def permutation_p(a: np.ndarray, b: np.ndarray, paired: bool, n_perm: int = 20000, seed: int = 1) -> float:
    """Two-sided p-value for a difference in means. Paired: random sign flips
    of the per-seed differences; unpaired: random relabelling."""
    rng = np.random.default_rng(seed)
    if paired:
        d = b - a
        obs = abs(d.mean())
        signs = rng.choice([-1.0, 1.0], size=(n_perm, d.size))
        null = np.abs((signs * d).mean(axis=1))
    else:
        pooled = np.concatenate([a, b])
        obs = abs(b.mean() - a.mean())
        idx = np.argsort(rng.random((n_perm, pooled.size)), axis=1)
        perm = pooled[idx]
        null = np.abs(perm[:, a.size:].mean(axis=1) - perm[:, :a.size].mean(axis=1))
    return float((1 + np.count_nonzero(null >= obs - 1e-12)) / (n_perm + 1))


def compare(ref: list, other: list, metric: Metric) -> dict | None:
    """other vs ref for one metric. Runs are matched by seed when both groups
    share at least 5 seeds with values (paired analysis)."""
    ra = {r.seed: r.values.get(metric.key) for r in ref}
    rb = {r.seed: r.values.get(metric.key) for r in other}
    common = sorted(s for s in ra if s in rb and ra[s] is not None and rb[s] is not None)
    paired = len(common) >= 5
    if paired:
        a = np.array([ra[s] for s in common])
        b = np.array([rb[s] for s in common])
        d = b - a
        lo, hi = bootstrap_ci(d)
        diff = float(d.mean())
    else:
        a = np.array([v for v in ra.values() if v is not None], dtype=float)
        b = np.array([v for v in rb.values() if v is not None], dtype=float)
        if a.size < 2 or b.size < 2:
            return None
        rng = np.random.default_rng(0)
        bd = (b[rng.integers(0, b.size, (N_BOOT, b.size))].mean(axis=1)
              - a[rng.integers(0, a.size, (N_BOOT, a.size))].mean(axis=1))
        lo, hi = float(np.quantile(bd, 0.025)), float(np.quantile(bd, 0.975))
        diff = float(b.mean() - a.mean())
    ref_mean = float(a.mean())
    return {'paired': paired, 'n': int(a.size) if paired else (int(a.size), int(b.size)),
            'ref_mean': ref_mean, 'other_mean': float(b.mean()), 'diff': diff, 'ci_lo': lo, 'ci_hi': hi,
            'rel_pct': 100.0 * diff / ref_mean if ref_mean else None,
            'p': permutation_p(a, b, paired)}


# ---------------------------------------------------------------------------
# Figure style
# ---------------------------------------------------------------------------

COL_W = 3.5          # in, IEEE single column
DBL_W = 7.16         # in, IEEE double column
OKABE_ITO = ['#0072B2', '#D55E00', '#009E73', '#CC79A7', '#E69F00', '#56B4E9', '#000000', '#F0E442']


def setup_style():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    names = {f.name for f in font_manager.fontManager.ttflist}
    serif = [n for n in ('Times New Roman', 'Times', 'Nimbus Roman', 'TeX Gyre Termes', 'Liberation Serif')
             if n in names] + ['STIXGeneral', 'DejaVu Serif']
    plt.rcParams.update({
        'font.family': 'serif', 'font.serif': serif, 'mathtext.fontset': 'stix',
        'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8, 'legend.fontsize': 7,
        'xtick.labelsize': 7, 'ytick.labelsize': 7,
        'axes.linewidth': 0.6, 'lines.linewidth': 1.2, 'lines.markersize': 3,
        'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
        'xtick.direction': 'out', 'ytick.direction': 'out',
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.grid': True, 'grid.linewidth': 0.4, 'grid.color': '#d9d9d9', 'axes.axisbelow': True,
        'legend.frameon': False, 'legend.handlelength': 1.6,
        'pdf.fonttype': 42, 'ps.fonttype': 42,          # TrueType, not Type 3
        'savefig.dpi': 300, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02,
        'figure.dpi': 150,
    })
    return plt


def save(fig, out_dir: str, name: str) -> list:
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for ext in ('pdf', 'png'):
        p = os.path.join(out_dir, f'{name}.{ext}')
        fig.savefig(p)
        paths.append(p)
    import matplotlib.pyplot as plt
    plt.close(fig)
    return paths


def _ylabel(m: Metric) -> str:
    return f'{m.label} [{m.unit}]' if m.unit else m.label


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def coverage_figure(groups: dict, methods: list, colors: dict, labels: dict, world: str, n: int,
                    out_dir: str, plt) -> list | None:
    """Mean coverage over time per method, with a 95 % bootstrap band. A single
    method also shows its individual runs (thin, light)."""
    present = [m for m in methods if (world, n, m) in groups and any(r.curve for r in groups[(world, n, m)])]
    if not present:
        return None
    t_end = max(float(r.curve[0][-1]) for m in present for r in groups[(world, n, m)] if r.curve)
    grid = np.arange(0.0, math.ceil(t_end) + 1.0, 1.0)
    fig, ax = plt.subplots(figsize=(COL_W, 2.1))
    t_flat = {}                    # per method: time the mean curve reaches 99.5% of its final value
    for m in present:
        curves = []
        for r in groups[(world, n, m)]:
            if not r.curve:
                continue
            t, c = r.curve
            keep = t >= 0
            # coverage is monotone; after the run ends it stays at its final value
            curves.append(np.interp(grid, t[keep], np.maximum.accumulate(c[keep]), left=c[keep][0], right=c[keep][-1]))
        C = np.array(curves)
        rng = np.random.default_rng(0)
        boot = C[rng.integers(0, C.shape[0], size=(2000, C.shape[0]))].mean(axis=1)
        lo, hi = np.quantile(boot, [0.025, 0.975], axis=0)
        if len(present) == 1:
            for c in C:
                ax.plot(grid, c, color=colors[m], lw=0.4, alpha=0.35)
        if C.shape[0] > 1:
            ax.fill_between(grid, lo, hi, color=colors[m], alpha=0.22, lw=0)
        mean = C.mean(axis=0)
        ax.plot(grid, mean, color=colors[m], label=f'{labels[m]} ($n$={C.shape[0]})')
        t_flat[m] = float(grid[np.argmax(mean >= 0.995 * mean[-1])])
    ax.axhline(90, color='#7f7f7f', lw=0.5, ls=(0, (2, 2)), zorder=1)
    ax.set_xlim(0, min(grid[-1], 1.08 * max(t_flat.values())))
    ax.set_ylim(0, 101)
    ax.set_xlabel('Time [s]')
    ax.set_ylabel('Coverage [%]')
    ax.legend(loc='lower right')
    return save(fig, out_dir, f'coverage_{world}_r{n}')


def metrics_figure(groups: dict, methods: list, colors: dict, labels: dict, world: str, n: int,
                   keys: list, out_dir: str, plt) -> list | None:
    """One panel per metric: box (quartiles), individual runs, mean (white diamond)."""
    present = [m for m in methods if (world, n, m) in groups]
    if not present:
        return None
    ncol = len(keys)
    fig, axes = plt.subplots(1, ncol, figsize=(DBL_W, 1.9), gridspec_kw={'wspace': 0.55})
    axes = np.atleast_1d(axes)
    rng = np.random.default_rng(3)
    for k, (ax, key) in enumerate(zip(axes, keys)):
        met = METRIC_BY_KEY[key]
        for i, m in enumerate(present):
            vals = np.array([r.values.get(key) for r in groups[(world, n, m)] if r.values.get(key) is not None])
            if vals.size == 0:
                continue
            bp = ax.boxplot(vals, positions=[i], widths=0.5, showfliers=False, patch_artist=True,
                            medianprops={'color': colors[m], 'lw': 1.0},
                            boxprops={'facecolor': 'none', 'edgecolor': colors[m], 'lw': 0.7},
                            whiskerprops={'color': colors[m], 'lw': 0.7}, capprops={'color': colors[m], 'lw': 0.7})
            del bp
            jitter = (rng.random(vals.size) - 0.5) * 0.22
            ax.scatter(i + jitter, vals, s=7, color=colors[m], alpha=0.75, lw=0, zorder=3)
            ax.scatter([i], [vals.mean()], marker='D', s=12, facecolor='white', edgecolor='black', lw=0.6,
                       zorder=4)
        ax.set_xticks(range(len(present)))
        ax.set_xticklabels([labels[m] for m in present], rotation=25 if len(present) > 2 else 0,
                           ha='right' if len(present) > 2 else 'center')
        ax.set_xlim(-0.6, len(present) - 0.4)
        ax.set_ylabel(_ylabel(met))
        ax.grid(axis='x', visible=False)
        ax.text(-0.02, 1.04, f'({chr(97 + k)})', transform=ax.transAxes, ha='right', va='bottom', fontsize=8)
    return save(fig, out_dir, f'metrics_{world}_r{n}')


def scaling_figure(groups: dict, methods: list, colors: dict, labels: dict, world: str, key: str,
                   out_dir: str, plt) -> list | None:
    """Metric vs number of robots, mean with 95 % CI, per method."""
    ns = sorted({n for (w, n, m) in groups if w == world})
    if len(ns) < 2:
        return None
    met = METRIC_BY_KEY[key]
    fig, ax = plt.subplots(figsize=(COL_W, 2.1))
    markers = 'osD^vP*X'
    for i, m in enumerate(methods):
        xs, ys, lo, hi = [], [], [], []
        for n in ns:
            g = groups.get((world, n, m))
            if not g:
                continue
            d = describe([r.values.get(key) for r in g])
            if d['mean'] is None:
                continue
            xs.append(n)
            ys.append(d['mean'])
            lo.append(d['mean'] - (d['ci_lo'] if not math.isnan(d['ci_lo']) else d['mean']))
            hi.append((d['ci_hi'] if not math.isnan(d['ci_hi']) else d['mean']) - d['mean'])
        if xs:
            ax.errorbar(xs, ys, yerr=[lo, hi], color=colors[m], marker=markers[i % len(markers)], ms=3.5,
                        capsize=2, lw=1.0, elinewidth=0.7, label=labels[m])
    ax.set_xticks(ns)
    ax.set_xlabel('Number of robots')
    ax.set_ylabel(_ylabel(met))
    ax.legend()
    return save(fig, out_dir, f'scaling_{world}_{key}')


def trajectory_figure(run: Run, out_dir: str, plt, labels: dict) -> list | None:
    """Ground-truth map with each robot's path (from timeseries x, y)."""
    try:
        from . import gt_io
        layers = gt_io.load_layers(os.path.join(gt_io.resolve_gt_dir(run.world), 'gt_layers.npz'))
    except Exception:
        return None
    path = os.path.join(run.run_dir, 'timeseries.csv')
    try:
        with open(path) as f:
            rows = list(csv.DictReader(f))
    except OSError:
        return None
    names = sorted({k[:-2] for k in rows[0] if k.endswith('_x')}) if rows else []
    if not names:
        return None
    g = layers['grid']
    img = np.ones(layers['occupied'].shape + (3,))
    img[~layers['explorable']] = 0.93
    img[layers['occupied']] = 0.0
    extent = (g.origin[0], g.origin[0] + g.width * g.res, g.origin[1], g.origin[1] + g.height * g.res)
    rr, cc = np.nonzero(layers['explorable'] | layers['occupied'])
    pad = 0.3
    xlim = (g.x0 + cc.min() * g.res - pad, g.x0 + cc.max() * g.res + pad)
    ylim = (g.y0 + rr.min() * g.res - pad, g.y0 + rr.max() * g.res + pad)
    w = COL_W
    h = w * (ylim[1] - ylim[0]) / (xlim[1] - xlim[0])
    fig, ax = plt.subplots(figsize=(w, h))
    ax.imshow(img, origin='lower', extent=extent, interpolation='nearest')
    for i, n in enumerate(names):
        pts = [(float(r[f'{n}_x']), float(r[f'{n}_y'])) for r in rows
               if r.get(f'{n}_x') not in ('', None) and r.get('t_rel') not in ('', None) and float(r['t_rel']) >= 0]
        if not pts:
            continue
        xy = np.array(pts)
        c = OKABE_ITO[i % len(OKABE_ITO)]
        ax.plot(xy[:, 0], xy[:, 1], color=c, lw=0.8, label=n.replace('robot', 'Robot '), solid_capstyle='round')
        ax.plot(*xy[0], marker='o', ms=4, color=c, mec='white', mew=0.6, zorder=5)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect('equal')
    ax.axis('off')
    sx, sy = xlim[1] - 0.6, ylim[0] + 0.45                     # 2 m scale bar, bottom right
    ax.plot([sx - 2.0, sx], [sy, sy], color='black', lw=1.2, solid_capstyle='butt')
    ax.text(sx - 1.0, sy + 0.2, '2 m', ha='center', va='bottom', fontsize=7)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, 0.0), ncol=len(names), handlelength=1.2)
    return save(fig, out_dir, f'trajectories_{run.world}_r{run.n_robots}_{run.method}_s{run.seed:02d}')


# ---------------------------------------------------------------------------
# Tables and report
# ---------------------------------------------------------------------------

def _fmt(m: Metric, v) -> str:
    return '–' if v is None or (isinstance(v, float) and math.isnan(v)) else m.fmt.format(v)


def _tex_escape(s: str) -> str:
    return s.replace('\\', r'\textbackslash{}').replace('_', r'\_').replace('%', r'\%').replace('&', r'\&')


def latex_table(stats: dict, groups: dict, methods: list, labels: dict, keys: list) -> str:
    """booktabs table: one block per (world, robots), one row per method, mean
    with 95 % CI per metric; the best mean per block and column in bold."""
    cols = 'll' + 'c' * len(keys)
    head = ' & '.join(['World ($N$)', 'Method'] + [_tex_escape(METRIC_BY_KEY[k].short or METRIC_BY_KEY[k].label) +
                                                    (f' [{_tex_escape(METRIC_BY_KEY[k].unit)}]'
                                                     if METRIC_BY_KEY[k].unit else '') for k in keys])
    lines = [r'% Requires \usepackage{booktabs}. Values: mean [95% CI]. Bold: best mean, clearly better',
             r'% than every other method (95% CI of the difference excludes 0 and p < 0.05).',
             r'\begin{tabular}{' + cols + '}', r'\toprule', head + r' \\', r'\midrule']
    blocks = sorted({(w, n) for (w, n, m) in groups})
    for bi, (w, n) in enumerate(blocks):
        present = [m for m in methods if (w, n, m) in groups]
        best = {}
        for k in keys:
            met = METRIC_BY_KEY[k]
            means = {m: stats[(w, n, m)][k]['mean'] for m in present if stats[(w, n, m)][k]['mean'] is not None}
            if met.better and len(means) > 1:
                cand = (min if met.better == 'lower' else max)(means, key=means.get)
                clear = True
                for other in means:
                    if other == cand:
                        continue
                    c = compare(groups[(w, n, other)], groups[(w, n, cand)], met)
                    if not c or c['p'] >= 0.05 or (c['ci_lo'] <= 0 <= c['ci_hi']):
                        clear = False
                if clear:
                    best[k] = cand
        for i, m in enumerate(present):
            cells = []
            for k in keys:
                met, d = METRIC_BY_KEY[k], stats[(w, n, m)][k]
                if d['mean'] is None:
                    cells.append('--')
                    continue
                txt = _fmt(met, d['mean'])
                if best.get(k) == m:
                    txt = r'\textbf{' + txt + '}'
                if not math.isnan(d['ci_lo']):
                    txt += r' {\scriptsize[' + _fmt(met, d['ci_lo']) + ', ' + _fmt(met, d['ci_hi']) + ']}'
                if met.censored and d['n_reached'] < d['n']:
                    txt += r'$^{\dagger}$'
                cells.append(txt)
            first = f'{_tex_escape(labels.get(w, w))} ({n})' if i == 0 else ''
            lines.append(' & '.join([first, _tex_escape(labels[m])] + cells) + r' \\')
        if bi < len(blocks) - 1:
            lines.append(r'\midrule')
    lines += [r'\bottomrule', r'\end{tabular}',
              r'% \dag: not reached in every run; statistics over the runs that reached it.']
    return '\n'.join(lines) + '\n'


def median_run(rs: list):
    """Run with the median exploration time (upper median for an even count); None if none has one."""
    rs = sorted((r for r in rs if r.values.get('exploration_time') is not None),
                key=lambda r: r.values['exploration_time'])
    return rs[len(rs) // 2] if rs else None


def trajectory_runs(groups: dict, methods: list, world: str, n: int, mode: str) -> list:
    """Runs to draw as example trajectories for one (world, team size).
    mode 'median': each method's own median run (seeds may differ between methods).
    mode 'ref-median': the seed of the reference method's (methods[0]) median run, for every method,
      so all panels start from the same poses.
    mode '<int>': that seed for every method."""
    if mode == 'median':
        return [r for r in (median_run(groups.get((world, n, m), [])) for m in methods) if r]
    if mode == 'ref-median':
        ref = median_run(groups.get((world, n, methods[0]), []))
        if ref is None:
            return []
        seed = ref.seed
    else:
        seed = int(mode)
    out = []
    for m in methods:
        match = [r for r in groups.get((world, n, m), []) if r.seed == seed]
        if match:
            out.append(match[0])
        else:
            print(f'note: no {m} run with seed {seed} ({world}, {n} robots): trajectory figure skipped')
    return out


def write_outputs(runs: list, out: str, labels: dict, reference: str | None, left_out: list = (),
                  rule: str = '', trajectory_seed: str = 'median') -> dict:
    plt = setup_style()
    methods = []
    for r in runs:
        if r.method not in methods:
            methods.append(r.method)
    if reference and reference in methods:
        methods.remove(reference)
        methods.insert(0, reference)
    reference = methods[0] if methods else None
    labels = dict(labels, **{m: labels.get(m, m) for m in methods})     # worlds may be labelled too
    colors = {m: OKABE_ITO[i % len(OKABE_ITO)] for i, m in enumerate(methods)}

    groups = {}
    for r in runs:
        groups.setdefault((r.world, r.n_robots, r.method), []).append(r)
    stats = {g: {m.key: describe([r.values.get(m.key) for r in rs]) for m in METRICS} for g, rs in groups.items()}
    os.makedirs(out, exist_ok=True)
    fig_dir = os.path.join(out, 'figures')

    # per-run table
    with open(os.path.join(out, 'runs_metrics.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['run_id', 'world', 'n_robots', 'method', 'seed'] + [m.key for m in METRICS])
        for r in runs:
            w.writerow([r.run_id, r.world, r.n_robots, r.method, r.seed] +
                       ['' if r.values.get(m.key) is None else round(r.values[m.key], 4) for m in METRICS])
    # per-group stats
    with open(os.path.join(out, 'stats.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['world', 'n_robots', 'method', 'metric', 'unit', 'n', 'n_reached', 'mean', 'ci_lo', 'ci_hi',
                    'median', 'q1', 'q3', 'std'])
        for (wd, n, m), st in sorted(stats.items()):
            for met in METRICS:
                d = st[met.key]
                w.writerow([wd, n, m, met.key, met.unit, d['n'], d['n_reached']] +
                           ['' if d[k] is None or (isinstance(d[k], float) and math.isnan(d[k])) else round(d[k], 4)
                            for k in ('mean', 'ci_lo', 'ci_hi', 'median', 'q1', 'q3', 'std')])
    # comparisons with the reference
    comps = []
    for (wd, n, m), rs in sorted(groups.items()):
        if m == reference or (wd, n, reference) not in groups:
            continue
        for met in METRICS:
            c = compare(groups[(wd, n, reference)], rs, met)
            if c:
                comps.append(dict(c, world=wd, n_robots=n, method=m, reference=reference, metric=met.key))
    if comps:
        with open(os.path.join(out, 'comparisons.csv'), 'w', newline='') as f:
            keys = ['world', 'n_robots', 'method', 'reference', 'metric', 'paired', 'n', 'ref_mean', 'other_mean',
                    'diff', 'ci_lo', 'ci_hi', 'rel_pct', 'p']
            w = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore')
            w.writeheader()
            for c in comps:
                w.writerow({k: (round(v, 5) if isinstance(v, float) else v) for k, v in c.items()})
    # summary table
    table_keys = [k for k in TABLE_METRICS if any(stats[g][k]['mean'] is not None for g in stats)]
    with open(os.path.join(out, 'table_main.tex'), 'w') as f:
        f.write(latex_table(stats, groups, methods, labels, table_keys))

    # figures
    figures = []
    for wd, n in sorted({(w_, n_) for (w_, n_, _) in groups}):
        figures += coverage_figure(groups, methods, colors, labels, wd, n, fig_dir, plt) or []
        figures += metrics_figure(groups, methods, colors, labels, wd, n, PANEL_METRICS, fig_dir, plt) or []
        for r in trajectory_runs(groups, methods, wd, n, trajectory_seed):   # example runs (see --trajectory-seed)
            figures += trajectory_figure(r, fig_dir, plt, labels) or []
    for wd in sorted({w_ for (w_, _, _) in groups}):
        for key in ('t90', 'exploration_time', 'path_total'):
            figures += scaling_figure(groups, methods, colors, labels, wd, key, fig_dir, plt) or []

    report = make_report(runs, groups, stats, comps, methods, labels, reference, figures, out, list(left_out), rule)
    with open(os.path.join(out, 'report.md'), 'w') as f:
        f.write(report)
    return {'groups': groups, 'stats': stats, 'comparisons': comps, 'figures': figures, 'methods': methods}


REPORT_METRICS = ['t50', 't90', 't95', 't99', 'exploration_time', 'mission_time', 'coverage_final',
                  'overlap_t90', 'rooms_multi', 'path_total', 'idle_total', 'goals_aborted',
                  'comm_coordination', 'comm_mapping', 'cpu_exploration', 'cpu_nav2', 'map_precision',
                  'map_ssim', 'rtf_mean', 'rtf_min']


def make_report(runs, groups, stats, comps, methods, labels, reference, figures, out, left_out, rule='') -> str:
    L = ['# Analysis report', '']
    if rule:
        L.append(f'Validity rule: {rule}')
        L.append('')
    L.append(f'{len(runs)} runs analysed' + (f'; {len(left_out)} run(s) left out:' if left_out else '.'))
    for r in left_out:
        L.append(f'- {r.run_id}: ' + '; '.join(r.invalid_reasons))
    relab = [r for r in runs if r.relabelled]
    if relab:
        L.append('')
        L.append(f'{len(relab)} run(s) relabelled from "timeout" to "finished, robot not home": every robot had '
                 f'finished exploring, and the time limit only cut the wait for homing:')
        for r in relab:
            L.append(f'- {r.run_id}')
    hosts = sorted({r.host for r in runs if r.host})
    if len(hosts) > 1:
        L.append('')
        L.append(f'**Warning:** runs come from {len(hosts)} machines ({", ".join(hosts)}); timing and CPU '
                 f'figures are only comparable within one machine.')
    L.append('')
    L.append('Values: mean [95% bootstrap CI] (median). Times are in sim seconds from the first robot motion.')
    L.append('A time marked "k/n" was reached in only k of n runs; its statistics use those k runs.')
    L.append('')
    for (wd, n) in sorted({(w_, n_) for (w_, n_, _) in groups}):
        present = [m for m in methods if (wd, n, m) in groups]
        L.append(f'## {labels.get(wd, wd)}, {n} robots')
        L.append('')
        L.append('| Metric | ' + ' | '.join(f'{labels[m]} (n={len(groups[(wd, n, m)])})' for m in present) + ' |')
        L.append('|---|' + '---|' * len(present))
        for key in REPORT_METRICS:
            met = METRIC_BY_KEY[key]
            cells = []
            for m in present:
                d = stats[(wd, n, m)][key]
                if d['mean'] is None:
                    cells.append('–')
                    continue
                c = _fmt(met, d['mean'])
                if not math.isnan(d['ci_lo']):
                    c += f" [{_fmt(met, d['ci_lo'])}, {_fmt(met, d['ci_hi'])}]"
                c += f" ({_fmt(met, d['median'])})"
                if met.censored and d['n_reached'] < d['n']:
                    c += f" {d['n_reached']}/{d['n']}"
                cells.append(c)
            L.append(f'| {_ylabel(met)} | ' + ' | '.join(cells) + ' |')
        L.append('')
        for key in TIME_FROM_START:
            for m in present:
                k = sum(key in r.at_start for r in groups[(wd, n, m)])
                if k:
                    L.append(f'- {METRIC_BY_KEY[key].label}: reached before the first robot moved in {k} of '
                             f'{len(groups[(wd, n, m)])} runs ({labels[m]}); counted as 0 s.')
        if any(key in r.at_start for key in TIME_FROM_START for m in present for r in groups[(wd, n, m)]):
            L.append('')
        cs = [c for c in comps if c['world'] == wd and c['n_robots'] == n]
        if cs:
            L.append(f'Compared with **{labels[reference]}** '
                     f'({"paired by seed" if cs[0]["paired"] else "unpaired"}; p from a permutation test):')
            L.append('')
            for c in cs:
                if c['metric'] not in ('t90', 't99', 'exploration_time', 'path_total', 'overlap_t90',
                                       'rooms_multi', 'goals_aborted'):
                    continue
                met = METRIC_BY_KEY[c['metric']]
                unit = f' {met.unit}' if met.unit else ''
                rel = f" ({c['rel_pct']:+.1f}%)" if c['rel_pct'] is not None else ''
                sig = 'clear difference' if c['p'] < 0.05 and (c['ci_lo'] > 0 or c['ci_hi'] < 0) else 'not distinguishable'
                L.append(f"- {labels[c['method']]}, {met.label}: {c['diff']:+.1f}{unit}{rel}, "
                         f"95% CI [{c['ci_lo']:+.1f}, {c['ci_hi']:+.1f}], p = {c['p']:.3f} → {sig}")
            L.append('')
    if figures:
        L.append('## Figures')
        L.append('')
        for p in figures:
            if p.endswith('.png'):
                L.append(f'![{os.path.basename(p)}]({os.path.relpath(p, out)})')
        L.append('')
    return '\n'.join(L)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('batches', nargs='+', help='batch folders (each containing run folders)')
    ap.add_argument('--out', help='output folder (default: <first batch>/analysis)')
    ap.add_argument('--label', action='append', default=[], metavar='METHOD=LABEL',
                    help='display name of a method, e.g. --label ours="Ours"')
    ap.add_argument('--reference', help='method the others are compared with (default: the first found)')
    ap.add_argument('--min-rtf-mean', type=float, default=0.85,
                    help='valid runs need at least this mean real-time factor (default 0.85)')
    ap.add_argument('--min-rtf-min', type=float, default=None,
                    help='optionally also require this lowest (5 s) real-time factor')
    ap.add_argument('--include-invalid', action='store_true', help='also use runs that fail the validity rule')
    ap.add_argument('--trajectory-seed', default='median', metavar='MODE',
                    help="example trajectories: 'median' = each method's median run (default); "
                         "'ref-median' = the reference method's median seed for every method; "
                         "or a seed number for every method")
    args = ap.parse_args(argv)
    if args.trajectory_seed not in ('median', 'ref-median') and not args.trajectory_seed.isdigit():
        ap.error("--trajectory-seed must be 'median', 'ref-median' or a seed number")

    labels = {}
    for item in args.label:
        k, _, v = item.partition('=')
        labels[k] = v
    runs = load_runs(args.batches)
    if not runs:
        print('no runs found')
        return 1
    for r in runs:
        r.valid, r.invalid_reasons = judge(r, args.min_rtf_mean, args.min_rtf_min)
    rule = (f'finished (robot not home allowed; a time-limit stop after every robot finished exploring counts '
            f'as finished), final summary, no clock stalls, mean real-time factor '
            f'>= {args.min_rtf_mean}' + (f', lowest >= {args.min_rtf_min}' if args.min_rtf_min is not None else '')
            + ('. --include-invalid: runs failing it are analysed too.' if args.include_invalid else '.'))
    used = [r for r in runs if r.valid or args.include_invalid]
    left_out = [r for r in runs if r not in used]
    if not used:
        print('no valid runs (use --include-invalid to analyse them anyway)')
        return 1
    out = args.out or os.path.join(args.batches[0], 'analysis')
    res = write_outputs(used, out, labels, args.reference, left_out, rule, args.trajectory_seed)
    print(f'validity rule: {rule}')
    print(f'{len(used)} runs analysed' + (f', {len(left_out)} left out:' if left_out else ''))
    for r in left_out:
        print(f'    {r.run_id}: ' + '; '.join(r.invalid_reasons))
    relab = [r for r in runs if r.relabelled]
    if relab:
        print(f'{len(relab)} run(s) relabelled timeout -> finished_no_home (every robot had finished exploring):')
        for r in relab:
            print(f'    {r.run_id}')
    hosts = sorted({r.host for r in used if r.host})
    if len(hosts) > 1:
        print(f'WARNING: runs from {len(hosts)} machines ({", ".join(hosts)}): timing/CPU not comparable across them')
    for (wd, n, m), rs in sorted(res['groups'].items()):
        st = res['stats'][(wd, n, m)]
        t90, ex = st['t90'], st['exploration_time']
        print(f'  {wd}, {n} robots, {labels.get(m, m)}: {len(rs)} runs | T90 {_fmt(METRIC_BY_KEY["t90"], t90["mean"])} s '
              f'[{_fmt(METRIC_BY_KEY["t90"], t90["ci_lo"])}, {_fmt(METRIC_BY_KEY["t90"], t90["ci_hi"])}] | '
              f'exploration {_fmt(METRIC_BY_KEY["exploration_time"], ex["mean"])} s '
              f'[{_fmt(METRIC_BY_KEY["exploration_time"], ex["ci_lo"])}, '
              f'{_fmt(METRIC_BY_KEY["exploration_time"], ex["ci_hi"])}]')
    print(f'report: {os.path.join(out, "report.md")}  ({len(res["figures"]) // 2} figures)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
