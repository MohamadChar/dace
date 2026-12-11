"""Generate ground truth for one world.

  ros2 run exploration_eval sdf_to_gt --config <world.yaml | world key> [--world <file.sdf>] [--out <dir>]

--config  path to a world config, or a key such as 'world3_multi_room_complex'
          (looked up in this package's installed worlds/ folder)
--world   SDF file. Default: the config's world_file in the
          diffrobot_decentralized package's worlds/ folder
--out     output folder. Default: <config folder>/gt

Outputs are always written (so the preview can be inspected); the exit
code is 1 if validation found errors.
"""

from __future__ import annotations

import argparse
import os
import sys

import yaml

from . import ground_truth, gt_io


def _share(pkg: str) -> str | None:
    try:
        from ament_index_python.packages import get_package_share_directory
        return get_package_share_directory(pkg)
    except Exception:  # not in a ROS environment or package not installed
        return None


def resolve_config(arg: str) -> str:
    if os.path.isfile(arg):
        return arg
    share = _share('exploration_eval')
    if share:
        cand = os.path.join(share, 'worlds', arg, 'world.yaml')
        if os.path.isfile(cand):
            return cand
    raise FileNotFoundError(f"config '{arg}' is neither a file nor an installed world key")


def resolve_world(arg: str | None, config: dict) -> str:
    if arg:
        return arg
    share = _share(config.get('world_package', 'diffrobot_decentralized'))
    if share:
        cand = os.path.join(share, 'worlds', config['world_file'])
        if os.path.isfile(cand):
            return cand
    raise FileNotFoundError(f"cannot find {config['world_file']}; pass --world")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', required=True)
    ap.add_argument('--world')
    ap.add_argument('--out')
    args = ap.parse_args(argv)

    config_path = resolve_config(args.config)
    with open(config_path) as f:
        config = yaml.safe_load(f)
    sdf_path = resolve_world(args.world, config)
    out_dir = args.out or os.path.join(os.path.dirname(os.path.abspath(config_path)), 'gt')

    gt = ground_truth.build(sdf_path, config)
    gt_io.write_all(gt, out_dir, sdf_path, config_path)

    s = gt.stats
    print(f"world '{s['world_name']}': grid {s['grid']['width']}x{s['grid']['height']} @ {s['resolution']} m")
    print(f"  explorable {s['explorable_m2']:.2f} m^2, navigable {s['navigable_m2']:.2f} m^2, "
          f"doorways {s['doorway_m2']:.2f} m^2, {len(s['doorway_components'])} doorway strips")
    for name, r in s['rooms'].items():
        print(f"  {name:<22} {r['explorable_m2']:8.2f} m^2{'  (shared)' if r['shared'] else ''}")
    for d in s['door_checks']:
        print(f"  door {d['name']:<18} expected {d['expected_m']:.2f}  measured {d['measured_m']:.2f}  "
              f"{'ok' if d['ok'] else 'FAIL'}")
    for w in gt.warnings:
        print(f"  warning: {w}")
    for e in gt.errors:
        print(f"  ERROR: {e}")
    print(f"written to {out_dir}")
    return 1 if gt.errors else 0


if __name__ == '__main__':
    sys.exit(main())
