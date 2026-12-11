"""Check that a robot's SLAM map lines up with the ground truth.

  ros2 run nav2_map_server map_saver_cli -t /robot1/map -f robot1_map    # during/after a run
  ros2 run exploration_eval check_map_alignment --gt <gt folder> --map robot1_map.yaml

Reports which fraction of the map's walls fall on ground-truth walls (within
one cell) as saved, and searches for the translation that fits best. If the
map frame equals the world frame, the best shift is ~0. If it is, e.g., the
robot's spawn pose, the best shift equals that pose. Writes an overlay PNG:
ground-truth walls grey, map walls red (as saved) and green (best shift).
Rotations are not searched (spawn yaw is 0 in the current setups).
"""

from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np
import yaml
from PIL import Image

from . import gt_io
from .ground_truth import dilate_disk
from .metrics_core import best_shift_multi, shifted


def load_ros_map(yaml_path: str) -> dict:
    """Read a map_saver map. Returns occupied mask (row 0 = lowest y) and geometry."""
    with open(yaml_path) as f:
        meta = yaml.safe_load(f)
    img_path = meta['image']
    if not os.path.isabs(img_path):
        img_path = os.path.join(os.path.dirname(os.path.abspath(yaml_path)), img_path)
    pix = np.array(Image.open(img_path).convert('L'), dtype=np.float64)
    p = pix / 255.0 if int(meta.get('negate', 0)) else (255.0 - pix) / 255.0
    occ = p > float(meta.get('occupied_thresh', 0.65))
    free = p < float(meta.get('free_thresh', 0.196))
    if meta.get('mode', 'trinary') == 'trinary':
        free &= pix != 205                     # map_saver's "unknown" grey, whatever free_thresh says
    occ, free = np.flipud(occ), np.flipud(free)
    origin = meta['origin']
    return {'occupied': occ, 'free': free, 'res': float(meta['resolution']),
            'ox': float(origin[0]), 'oy': float(origin[1]), 'oyaw': float(origin[2]) if len(origin) > 2 else 0.0}


def map_to_gt_cells(m: dict, grid, layer: str = 'occupied') -> np.ndarray:
    """Project the map's occupied (or free) cells into a boolean array on the GT grid."""
    rr, cc = np.nonzero(m[layer])
    lx, ly = (cc + 0.5) * m['res'], (rr + 0.5) * m['res']
    c, s = math.cos(m['oyaw']), math.sin(m['oyaw'])
    x, y = m['ox'] + c * lx - s * ly, m['oy'] + s * lx + c * ly
    col = np.round((x - grid.x0) / grid.res).astype(int)
    row = np.round((y - grid.y0) / grid.res).astype(int)
    out = np.zeros((grid.height, grid.width), dtype=bool)
    ok = (row >= 0) & (row < grid.height) & (col >= 0) & (col < grid.width)
    out[row[ok], col[ok]] = True
    return out


def check(gt_dir: str, map_yaml: str, max_shift_m: float = 15.0) -> dict:
    layers = gt_io.load_layers(os.path.join(gt_dir, 'gt_layers.npz'))
    grid = layers['grid']
    gt_occ = layers['occupied']
    near_wall = dilate_disk(gt_occ, 1.0)          # within one cell of a GT wall
    m = load_ros_map(map_yaml)
    robot = map_to_gt_cells(m, grid)
    n = int(robot.sum())
    if n == 0:
        raise ValueError("the map has no occupied cells inside the ground-truth grid")
    score0 = float((robot & near_wall).sum()) / n
    free = map_to_gt_cells(m, grid, 'free')
    dr, dc = best_shift_multi([(gt_occ, robot.astype(float)), (layers['explorable'], free.astype(float))],
                              int(round(max_shift_m / grid.res)))
    score_best = float((shifted(robot, dr, dc) & near_wall).sum()) / n
    return {'map_cells': n, 'score_as_saved': score0,
            'best_shift_m': (dc * grid.res, dr * grid.res), 'score_best': score_best,
            'robot': robot, 'gt_occ': gt_occ, 'shift_cells': (dr, dc)}


def overlay(res: dict, scale: int = 2) -> Image.Image:
    gt_occ, robot = res['gt_occ'], res['robot']
    h, w = gt_occ.shape
    rgb = np.full((h, w, 3), 255, dtype=np.uint8)
    rgb[gt_occ] = (170, 170, 170)
    rgb[shifted(robot, *res['shift_cells'])] = (0, 170, 0)
    rgb[robot] = (220, 0, 0)
    return Image.fromarray(np.flipud(rgb), mode='RGB').resize((w * scale, h * scale), Image.NEAREST)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--gt', required=True, help='ground-truth folder (with gt_layers.npz) or world key')
    ap.add_argument('--map', required=True, help='map_saver yaml of a robot map')
    ap.add_argument('--max-shift', type=float, default=15.0, help='search range in metres')
    ap.add_argument('--out', help='overlay PNG (default: next to the map)')
    args = ap.parse_args(argv)

    try:
        gt_dir = gt_io.resolve_gt_dir(args.gt)
        if not os.path.isfile(args.map):
            raise FileNotFoundError(f"map file not found: {os.path.abspath(args.map)}")
    except FileNotFoundError as e:
        print(f"ERROR: {e}")
        return 2
    r = check(gt_dir, args.map, args.max_shift)
    out = args.out or os.path.splitext(args.map)[0] + '_overlay.png'
    overlay(r).save(out)
    dx, dy = r['best_shift_m']
    print(f"map walls: {r['map_cells']} cells")
    print(f"on ground-truth walls as saved : {100 * r['score_as_saved']:.1f}%")
    print(f"best shift dx={dx:+.2f} m dy={dy:+.2f} m : {100 * r['score_best']:.1f}%"
          f"  (= map frame origin in the world frame)")
    aligned = abs(dx) <= 0.1 and abs(dy) <= 0.1 and r['score_as_saved'] >= 0.8
    print("ALIGNED: map frame == world frame" if aligned else
          "NOT ALIGNED: the logger must apply the shift above (or the map is poor)")
    print(f"overlay written to {out}")
    return 0 if aligned else 1


if __name__ == '__main__':
    sys.exit(main())
