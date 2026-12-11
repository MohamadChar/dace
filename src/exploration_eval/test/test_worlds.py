"""Integration tests: the shipped world configs against the real SDF files.

The SDFs live in diffrobot_decentralized/worlds/. They are found through the
ament index, or through EXPLORATION_EVAL_WORLDS_DIR (a folder with the .sdf
files). Tests are skipped when a world file is not found.
"""

import os

import numpy as np
import pytest
import yaml

from exploration_eval import ground_truth as gt

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIGS = os.path.join(HERE, '..', 'worlds')


def find_world(fname):
    env = os.environ.get('EXPLORATION_EVAL_WORLDS_DIR')
    if env and os.path.isfile(os.path.join(env, fname)):
        return os.path.join(env, fname)
    try:
        from ament_index_python.packages import get_package_share_directory
        p = os.path.join(get_package_share_directory('diffrobot_decentralized'), 'worlds', fname)
        return p if os.path.isfile(p) else None
    except Exception:
        return None


def load(key):
    with open(os.path.join(CONFIGS, key, 'world.yaml')) as f:
        cfg = yaml.safe_load(f)
    sdf = find_world(cfg['world_file'])
    if sdf is None:
        pytest.skip(f"{cfg['world_file']} not found")
    return gt.build(sdf, cfg)


def rect_area(xmin, xmax, ymin, ymax, res=0.05):
    """Area of the free cells strictly inside walls of 0.15 m on the rectangle edges."""
    nx = round((xmax - xmin - 0.15) / res)
    ny = round((ymax - ymin - 0.15) / res)
    return nx * ny * res * res


def obstacle_area(sx, sy, res=0.05):
    """Cells covered by an axis-aligned box with edges on cell centers (boundary included)."""
    return (round(sx / res) + 1) * (round(sy / res) + 1) * res * res


def test_world3():
    b = load('world3_multi_room_complex')
    assert not b.errors, b.errors
    s = b.stats
    assert s['world_name'] == 'multi_room_complex'
    assert len(s['door_checks']) == 13 and all(d['ok'] for d in s['door_checks'])
    assert len(s['doorway_components']) == 13          # one strip per door
    assert s['notches_merged'] == 4                    # corners of the central hall
    assert all(len(d['connects']) == 2 for d in s['doorway_components'])
    # Hand-computed areas (walls and obstacles from the SDF).
    rooms = s['rooms']
    assert rooms['R3_alcove']['explorable_m2'] == pytest.approx(rect_area(-2, 2, 6, 10) - obstacle_area(1.0, 0.5))
    assert rooms['R10_central']['explorable_m2'] == pytest.approx(rect_area(-6, 6, -4, 4) - obstacle_area(1.5, 1.0))
    assert rooms['R9_office']['explorable_m2'] == pytest.approx(rect_area(8, 12.5, -6, 0) - obstacle_area(1.0, 0.5))
    # Every room is reachable by the robot.
    assert all(r['navigable_m2'] > 0 for r in rooms.values())
    # All explorable cells are labeled (room or doorway); none outside the building.
    assert np.all(b.labels[b.explorable] >= 0)
    g = b.grid
    assert not b.explorable[g.cell_of(-12.4, 10.4)]   # outside the north-west corner


