"""Generate a test world from a layout: SDF + world.yaml + ground truth + checks.

  ros2 run exploration_eval gen_world <template | all> [--ws <workspace root>] [--list]

A template (world_templates.py) turns a few numbers into a Layout: wall
segments, doors, room rectangles, boxes (furniture, racks), start area.
This module turns the Layout into

  <ws>/src/diffrobot_decentralized/worlds/<key>.sdf
  <ws>/src/exploration_eval/worlds/<key>/world.yaml        (same format as world3)
  <ws>/src/exploration_eval/worlds/<key>/gt/*              (sdf_to_gt outputs + layout_preview.png)

and runs the checks below. Exit code 1 if any check fails (files are still
written, so the preview can be inspected).

Checks
  gt          sdf_to_gt validation: closed building, rooms labelled, door strips,
              door widths as built, every room reachable by the robot
  doors       every door >= min_door_width (1.0 m)
  passages    every room reachable with a clearance of passage_width / 2
              (0.8 m passages; Nav2 robot_radius 0.15 + inflation)
  furniture   every box crosses the LiDAR plane and stays out of the door zones
  start       6 robots fit in the start area for seeds 1..20 (run_batch's sampler)
  visibility  >= 99.5 % of the explorable area is visible from navigable
              points (ray casting, 12 m), so coverage can reach T99

The robots never read any of this: world.yaml and the ground truth are only
the evaluator's answer key.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from . import ground_truth, gt_io

EPS = 1e-6
WALL_T = 0.15
WALL_H = 2.0


# ---------------------------------------------------------------------------
# Layout model
# ---------------------------------------------------------------------------

@dataclass
class Door:
    name: str
    center: tuple          # (x, y) on a wall line
    axis: str              # 'x': door in a horizontal wall (gap along x); 'y': vertical wall
    width: float


@dataclass
class Room:
    name: str
    rects: list            # [[xmin, xmax, ymin, ymax], ...] on wall centre lines
    shared: bool = False


@dataclass
class Box:
    name: str
    center: tuple          # (x, y)
    size: tuple            # (sx, sy)
    height: float          # box spans z in [0, height]
    color: tuple = (0.55, 0.35, 0.18)


@dataclass
class Layout:
    key: str               # folder / file name, e.g. world4_hospital_ward
    world_name: str        # <world name="..."> (Gazebo topics use it)
    title: str
    description: list      # comment lines for the SDF and world.yaml
    bounds: tuple          # building (xmin, xmax, ymin, ymax)
    walls: list            # (x1, y1, x2, y2), axis-aligned, on centre lines
    doors: list
    rooms: list
    boxes: list
    start_rects: list      # [[xmin, xmax, ymin, ymax]]
    explore_seed: tuple
    target_m2: float = 0.0  # intended explorable area (reported only)
    params: dict = field(default_factory=dict)        # template parameters (recorded)


# ---------------------------------------------------------------------------
# Walls: merge collinear segments, cut door gaps, give boxes
# ---------------------------------------------------------------------------

def _r(v: float) -> float:
    return round(v, 6)


def _merge(intervals: list) -> list:
    out = []
    for a, b in sorted(intervals):
        if out and a <= out[-1][1] + EPS:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def wall_boxes(walls: list, doors: list, t: float = WALL_T) -> list:
    """Wall boxes (cx, cy, sx, sy). Collinear segments are merged, door gaps
    cut out. A box end that is not a door edge is extended by t/2 so corners
    and T-junctions close; at a door edge the box ends exactly at the gap,
    so the free width equals the door width."""
    lines = defaultdict(list)
    for x1, y1, x2, y2 in walls:
        if abs(y1 - y2) < EPS:
            lines[('h', _r(y1))].append((min(x1, x2), max(x1, x2)))
        elif abs(x1 - x2) < EPS:
            lines[('v', _r(x1))].append((min(y1, y2), max(y1, y2)))
        else:
            raise ValueError(f"wall ({x1}, {y1}) -> ({x2}, {y2}) is not axis-aligned")

    gaps = defaultdict(list)
    for d in doors:
        key = ('h', _r(d.center[1])) if d.axis == 'x' else ('v', _r(d.center[0]))
        c = d.center[0] if d.axis == 'x' else d.center[1]
        gaps[key].append((c - d.width / 2.0, c + d.width / 2.0, d.name))

    boxes = []
    for key, ivs in sorted(lines.items()):
        merged = _merge(ivs)
        cuts = sorted(gaps.pop(key, []))
        for g0, g1, name in cuts:
            if not any(a + t - EPS <= g0 and g1 <= b - t + EPS for a, b in merged):
                raise ValueError(f"door '{name}' is not inside a wall on line {key} "
                                 f"(it needs at least {t} m of wall on each side)")
        for a, b in merged:
            pieces, start, start_door = [], a, False
            for g0, g1, _ in cuts:
                if a < g0 < b:
                    pieces.append((start, g0, start_door, True))
                    start, start_door = g1, True
            pieces.append((start, b, start_door, False))
            for p0, p1, d0, d1 in pieces:
                e0 = p0 if d0 else p0 - t / 2.0
                e1 = p1 if d1 else p1 + t / 2.0
                if e1 - e0 < EPS:
                    continue
                if key[0] == 'h':
                    boxes.append((_r((e0 + e1) / 2), key[1], _r(e1 - e0), t))
                else:
                    boxes.append((key[1], _r((e0 + e1) / 2), t, _r(e1 - e0)))
    if gaps:
        raise ValueError(f"doors on lines without walls: {[g[2] for v in gaps.values() for g in v]}")
    return boxes


# ---------------------------------------------------------------------------
# SDF
# ---------------------------------------------------------------------------

def _f(v: float) -> str:
    s = f"{v:.4f}".rstrip('0').rstrip('.')
    return '0' if s in ('-0', '') else s


def _model(name: str, cx: float, cy: float, sx: float, sy: float, h: float, color: tuple) -> str:
    c = ' '.join(_f(v) for v in color)
    size = f"{_f(sx)} {_f(sy)} {_f(h)}"
    return (f'    <model name="{name}"><static>true</static><pose>{_f(cx)} {_f(cy)} {_f(h / 2)} 0 0 0</pose>\n'
            f'      <link name="link">\n'
            f'        <collision name="collision"><geometry><box><size>{size}</size></box></geometry></collision>\n'
            f'        <visual name="visual"><geometry><box><size>{size}</size></box></geometry>\n'
            f'          <material><ambient>{c} 1</ambient><diffuse>{c} 1</diffuse></material></visual>\n'
            f'      </link>\n'
            f'    </model>\n')


def to_sdf(lay: Layout) -> str:
    """Same physics, plugins and light as world3; one static model per box."""
    xmin, xmax, ymin, ymax = lay.bounds
    w, h = xmax - xmin, ymax - ymin
    cx, cy = (xmin + xmax) / 2, (ymin + ymax) / 2
    ground = math.ceil(max(w, h) + 40)
    desc = '\n'.join(f'      {line}' for line in lay.description)
    out = [f'''<?xml version="1.0" ?>
<!-- GENERATED by exploration_eval gen_world ({lay.key}). Do not edit by hand:
     change the template in exploration_eval/world_templates.py and regenerate. -->
<sdf version="1.9">
  <world name="{lay.world_name}">

    <physics name="1ms" type="ignored">
      <max_step_size>0.001</max_step_size>
      <real_time_factor>1.0</real_time_factor>
    </physics>

    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
    <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
    <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors">
      <render_engine>ogre2</render_engine>
    </plugin>
    <plugin filename="gz-sim-contact-system" name="gz::sim::systems::Contact"/>

    <light type="directional" name="sun">
      <cast_shadows>true</cast_shadows>
      <pose>0 0 10 0 0 0</pose>
      <diffuse>0.8 0.8 0.8 1</diffuse>
      <specular>0.2 0.2 0.2 1</specular>
      <direction>-0.5 0.1 -0.9</direction>
    </light>

    <model name="ground_plane">
      <static>true</static>
      <link name="link">
        <collision name="collision"><geometry><plane><normal>0 0 1</normal><size>{ground} {ground}</size></plane></geometry></collision>
        <visual name="visual"><geometry><plane><normal>0 0 1</normal><size>{ground} {ground}</size></plane></geometry>
          <material><ambient>0.8 0.8 0.8 1</ambient><diffuse>0.8 0.8 0.8 1</diffuse></material></visual>
      </link>
    </model>

    <model name="floor">
      <static>true</static>
      <pose>{_f(cx)} {_f(cy)} 0.005 0 0 0</pose>
      <link name="link">
        <visual name="visual"><geometry><box><size>{_f(w)} {_f(h)} 0.01</size></box></geometry>
          <material><ambient>0.72 0.71 0.68 1</ambient><diffuse>0.72 0.71 0.68 1</diffuse></material></visual>
      </link>
    </model>

    <!--
      {lay.title}
{desc}
    -->

''']
    for i, (bx, by, sx, sy) in enumerate(wall_boxes(lay.walls, lay.doors)):
        is_outer = (sx == WALL_T and _r(bx) in (_r(xmin), _r(xmax))) or \
                   (sy == WALL_T and _r(by) in (_r(ymin), _r(ymax)))
        col = (0.55, 0.55, 0.55) if is_outer else (0.65, 0.65, 0.65)
        out.append(_model(f'wall_{i:03d}', bx, by, sx, sy, WALL_H, col))
    out.append('\n')
    for b in lay.boxes:
        out.append(_model(b.name, b.center[0], b.center[1], b.size[0], b.size[1], b.height, b.color))
    out.append('\n  </world>\n</sdf>\n')
    return ''.join(out)


# ---------------------------------------------------------------------------
# world.yaml (same keys and style as world3's hand-written file)
# ---------------------------------------------------------------------------

def _num(v: float) -> str:
    return _f(v)


def _rect(r) -> str:
    return '[' + ', '.join(_num(v) for v in r) + ']'


def to_world_yaml(lay: Layout) -> str:
    lines = [f"# Ground-truth config for {lay.key}: {lay.title}",
             "# GENERATED by exploration_eval gen_world. Do not edit by hand: change the",
             "# template in exploration_eval/world_templates.py and regenerate.",
             "# Coordinates: world frame == global_odom. Rectangles on wall centre lines.",
             "#"]
    lines += [f"# {d}" for d in lay.description]
    if lay.params:
        lines.append("# Template parameters: " + ', '.join(f"{k}={v}" for k, v in lay.params.items()))
    lines += ["",
              f"world_file: {lay.key}.sdf    # in diffrobot_decentralized/worlds/",
              "world_package: diffrobot_decentralized",
              f"world_name: {lay.world_name}",
              "",
              "resolution: 0.05",
              "scan_height: 0.18",
              "robot_radius: 0.125",
              "boundary_margin: 0.075",
              "max_doorway_area: 1.0",
              f"explore_seed: [{_num(lay.explore_seed[0])}, {_num(lay.explore_seed[1])}]",
              "",
              "rooms:"]
    for r in lay.rooms:
        shared = ' shared: true,' if r.shared else ''
        lines.append(f"  - {{name: {r.name},{shared} rects: [{', '.join(_rect(x) for x in r.rects)}]}}")
    lines += ["", "door_checks:"]
    for d in lay.doors:
        lines.append(f"  - {{name: {d.name}, center: [{_num(d.center[0])}, {_num(d.center[1])}], "
                     f"axis: {d.axis}, width: {_num(d.width)}}}")
    lines += ["", "start_area:",
              f"  rects: [{', '.join(_rect(r) for r in lay.start_rects)}]",
              "  clearance: 0.4",
              "  spacing: 1.0", ""]
    return '\n'.join(lines)


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------

@dataclass
class CheckResult:
    name: str
    ok: bool
    detail: str


def _bbox(b: Box) -> tuple:
    return (b.center[0] - b.size[0] / 2, b.center[0] + b.size[0] / 2,
            b.center[1] - b.size[1] / 2, b.center[1] + b.size[1] / 2)


def door_zone(d: Door, depth: float = 1.0) -> tuple:
    """Rectangle in front of and behind a door that must stay free."""
    x, y = d.center
    if d.axis == 'x':
        return (x - d.width / 2, x + d.width / 2, y - depth, y + depth)
    return (x - depth, x + depth, y - d.width / 2, y + d.width / 2)


def _overlap(a: tuple, b: tuple) -> bool:
    return a[0] < b[1] - EPS and b[0] < a[1] - EPS and a[2] < b[3] - EPS and b[2] < a[3] - EPS


def visible_fraction(gt, step: float = 0.75, n_rays: int = 360, rng_m: float = 12.0) -> tuple:
    """Share of explorable cells seen from navigable points on a lattice."""
    from .metrics_core import RayCaster, ScanParams
    g = gt.grid
    k = max(1, int(round(step / g.res)))
    pts = np.zeros_like(gt.navigable)
    pts[::k, ::k] = True
    pts &= gt.navigable
    scan = ScanParams(-math.pi, math.pi - 2 * math.pi / n_rays, 2 * math.pi / n_rays, 0.05, rng_m)
    caster = RayCaster(g, gt.occupied, scan)
    seen = np.zeros_like(gt.explorable)
    for r, c in zip(*np.nonzero(pts)):
        rows, cols = caster.cast(g.x0 + c * g.res, g.y0 + r * g.res, 0.0)
        seen[rows, cols] = True
    seen &= gt.explorable
    unseen = gt.explorable & ~seen
    return float(seen.sum()) / max(1, int(gt.explorable.sum())), unseen


def run_checks(lay: Layout, gt, min_door_width: float = 1.0, passage_width: float = 0.8,
               n_start: int = 6, seeds=range(1, 21)) -> list:
    res = []
    res.append(CheckResult('gt', not gt.errors,
                           'sdf_to_gt validation passed' if not gt.errors else '; '.join(gt.errors)))

    narrow = [f"{d.name} {d.width} m" for d in lay.doors if d.width < min_door_width - EPS]
    res.append(CheckResult('doors', not narrow,
                           f"{len(lay.doors)} doors, narrowest {min(d.width for d in lay.doors):.2f} m"
                           if not narrow else f"narrower than {min_door_width} m: {narrow}"))

    g = gt.grid
    blocked = ground_truth.dilate_disk(gt.occupied, (passage_width / 2 - g.res / 2) / g.res)
    seed = g.cell_of(*lay.explore_seed)
    wide = ground_truth.flood_fill(~blocked, seed) if not blocked[seed] else np.zeros_like(blocked)
    bad = [n for k, n in enumerate(gt.room_names, start=1) if not (wide & (gt.labels == k)).any()]
    res.append(CheckResult('passages', not bad,
                           f"every room reachable through >= {passage_width} m passages"
                           if not bad else f"not reachable with {passage_width} m passages: {bad}"))

    probs = []
    below = gt.stats['shapes']['below_or_above_scan']
    if below:
        probs.append(f"not crossing the LiDAR plane: {below}")
    for b in lay.boxes:
        for d in lay.doors:
            if _overlap(_bbox(b), door_zone(d)):
                probs.append(f"{b.name} blocks door {d.name}")
    res.append(CheckResult('furniture', not probs,
                           f"{len(lay.boxes)} boxes, all visible to the LiDAR, door zones free"
                           if not probs else '; '.join(probs)))

    from .run_batch import sample_start_poses
    layers = {'grid': g, 'navigable': gt.navigable, 'occupied': gt.occupied}
    fails = []
    for s in seeds:
        try:
            sample_start_poses(layers, {'rects': lay.start_rects, 'clearance': 0.4, 'spacing': 1.0}, n_start, s)
        except ValueError as e:
            fails.append(f"seed {s}: {e}")
    res.append(CheckResult('start', not fails,
                           f"{n_start} robots placed for seeds {seeds[0]}..{seeds[-1]}"
                           if not fails else '; '.join(fails[:3])))

    frac, unseen = visible_fraction(gt)
    detail = f"{100 * frac:.2f} % of the explorable area visible from navigable points"
    if frac < 0.995:
        rr, cc = np.nonzero(unseen)
        detail += f"; unseen cells around x={g.x0 + cc.mean() * g.res:.1f}, y={g.y0 + rr.mean() * g.res:.1f}"
    res.append(CheckResult('visibility', frac >= 0.995, detail))
    return res


# ---------------------------------------------------------------------------
# Preview with names, doors, start area and a scale bar
# ---------------------------------------------------------------------------

def layout_preview(lay: Layout, gt, path: str):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    g = gt.grid
    img = np.full(gt.occupied.shape + (3,), 0.80)
    img[gt.explorable] = (1.0, 1.0, 1.0)
    shared = [k for k, s in enumerate(gt.room_shared, start=1) if s]
    for k in shared:
        img[gt.labels == k] = (0.92, 0.95, 1.0)
    img[gt.occupied] = (0.15, 0.15, 0.15)
    for b in lay.boxes:
        x0, x1, y0, y1 = _bbox(b)
        c0, c1 = int(round((x0 - g.x0) / g.res)), int(round((x1 - g.x0) / g.res))
        r0, r1 = int(round((y0 - g.y0) / g.res)), int(round((y1 - g.y0) / g.res))
        img[max(0, r0):r1 + 1, max(0, c0):c1 + 1][gt.occupied[max(0, r0):r1 + 1, max(0, c0):c1 + 1]] = b.color

    w_m = g.width * g.res
    fig_w = min(16.0, max(8.0, w_m / 4.0))
    fig, ax = plt.subplots(figsize=(fig_w, fig_w * g.height / g.width + 0.8))
    ext = (g.origin[0], g.origin[0] + g.width * g.res, g.origin[1], g.origin[1] + g.height * g.res)
    ax.imshow(img, origin='lower', extent=ext, interpolation='nearest')
    fs = 7 if w_m > 40 else 8
    for k, room in enumerate(lay.rooms, start=1):
        if room.shared:
            continue
        x0, x1, y0, y1 = room.rects[0]
        a = gt.stats['rooms'][room.name]['explorable_m2']
        ax.text((x0 + x1) / 2, (y0 + y1) / 2, f"{room.name}\n{a:.0f} m²", ha='center', va='center', fontsize=fs)
    for d in lay.doors:
        ax.plot(*d.center, marker='s', ms=4, color='tab:green')
    for x0, x1, y0, y1 in lay.start_rects:
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec='tab:blue', lw=1.5, ls='--'))
    ax.plot(*lay.explore_seed, 'o', color='tab:blue', ms=4)
    bx, by = ext[0] + 1.0, ext[2] + 0.3
    ax.plot([bx, bx + 5], [by, by], color='k', lw=2)
    ax.text(bx + 2.5, by + 0.3, '5 m', ha='center', fontsize=fs)
    s = gt.stats
    ax.set_title(f"{lay.key}: {lay.title}\nexplorable {s['explorable_m2']:.0f} m², "
                 f"{sum(1 for r in lay.rooms if not r.shared)} rooms, {len(lay.doors)} doors "
                 f"(green), start area (blue)", fontsize=10)
    ax.set_xlabel('x [m]')
    ax.set_ylabel('y [m]')
    ax.set_aspect('equal')
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Top level
# ---------------------------------------------------------------------------

def generate(lay: Layout, sdf_dir: str, cfg_root: str, preview: bool = True, checks: bool = True) -> dict:
    os.makedirs(sdf_dir, exist_ok=True)
    cfg_dir = os.path.join(cfg_root, lay.key)
    os.makedirs(cfg_dir, exist_ok=True)
    sdf_path = os.path.join(sdf_dir, f'{lay.key}.sdf')
    cfg_path = os.path.join(cfg_dir, 'world.yaml')
    with open(sdf_path, 'w') as f:
        f.write(to_sdf(lay))
    with open(cfg_path, 'w') as f:
        f.write(to_world_yaml(lay))

    import yaml
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    gt = ground_truth.build(sdf_path, cfg)
    gt_dir = os.path.join(cfg_dir, 'gt')
    gt_io.write_all(gt, gt_dir, sdf_path, cfg_path)
    results = run_checks(lay, gt) if checks else []
    if preview:
        layout_preview(lay, gt, os.path.join(gt_dir, 'layout_preview.png'))
    return {'sdf': sdf_path, 'config': cfg_path, 'gt_dir': gt_dir, 'gt': gt, 'checks': results}


def main(argv=None) -> int:
    from . import world_templates
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('template', nargs='?', help="template name or 'all'")
    ap.add_argument('--ws', default=os.getcwd(), help='workspace root (default: current folder)')
    ap.add_argument('--list', action='store_true', help='list the templates')
    args = ap.parse_args(argv)

    if args.list or not args.template:
        for name, fn in world_templates.TEMPLATES.items():
            lay = fn()
            print(f"{name:<12} {lay.key:<26} {lay.title}")
        return 0
    names = list(world_templates.TEMPLATES) if args.template == 'all' else [args.template]
    unknown = [n for n in names if n not in world_templates.TEMPLATES]
    if unknown:
        print(f"unknown template(s) {unknown}; choose from {list(world_templates.TEMPLATES)} or 'all'")
        return 2

    sdf_dir = os.path.join(args.ws, 'src', 'diffrobot_decentralized', 'worlds')
    cfg_root = os.path.join(args.ws, 'src', 'exploration_eval', 'worlds')
    failed = False
    for n in names:
        lay = world_templates.TEMPLATES[n]()
        out = generate(lay, sdf_dir, cfg_root)
        s = out['gt'].stats
        rooms = [r for r in lay.rooms if not r.shared]
        print(f"\n== {lay.key} ({lay.title})")
        print(f"   explorable {s['explorable_m2']:.0f} m^2 (target ~{lay.target_m2:.0f}), "
              f"{len(rooms)} rooms, {len(lay.doors)} doors, {len(lay.boxes)} boxes, "
              f"building {lay.bounds[1] - lay.bounds[0]:.1f} x {lay.bounds[3] - lay.bounds[2]:.1f} m")
        for c in out['checks']:
            print(f"   [{'ok' if c.ok else 'FAIL'}] {c.name:<10} {c.detail}")
            failed |= not c.ok
        print(f"   {out['sdf']}\n   {out['config']}\n   {out['gt_dir']}/ (layout_preview.png)")
    print("\nNext: colcon build --merge-install --packages-select diffrobot_decentralized exploration_eval")
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
