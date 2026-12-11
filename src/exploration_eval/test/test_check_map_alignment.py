"""Tests for check_map_alignment on a simulated SLAM map."""

import numpy as np
import pytest
import yaml
from PIL import Image

from exploration_eval import check_map_alignment as cma
from exploration_eval import ground_truth as gt
from exploration_eval import gt_io
from test_ground_truth import box, square_room, world, write, config


def save_ros_map(path_stem, occupied_world_xy, res, origin):
    """Write a map_saver style map with the given occupied world points."""
    xs, ys = occupied_world_xy
    w = int(np.ceil((xs.max() - origin[0]) / res)) + 5
    h = int(np.ceil((ys.max() - origin[1]) / res)) + 5
    img = np.full((h, w), 205, dtype=np.uint8)
    col = np.floor((xs - origin[0]) / res).astype(int)
    row = np.floor((ys - origin[1]) / res).astype(int)
    ok = (col >= 0) & (row >= 0)
    img[row[ok], col[ok]] = 0
    Image.fromarray(np.flipud(img), mode='L').save(f'{path_stem}.pgm')
    with open(f'{path_stem}.yaml', 'w') as f:
        yaml.safe_dump({'image': f'{path_stem}.pgm', 'mode': 'trinary', 'resolution': res,
                        'origin': [float(origin[0]), float(origin[1]), 0.0], 'negate': 0,
                        'occupied_thresh': 0.65, 'free_thresh': 0.196}, f)


@pytest.fixture
def gt_dir(tmp_path):
    walls = square_room(half=3.0) + [box('p', -1.5, 1.5, 0.5, 0.6, 0.6, 1), box('q', 1.0, -1.0, 0.5, 1.2, 0.4, 1)]
    sdf = write(tmp_path, world(*walls))
    built = gt.build(sdf, config())
    gt_io.write_all(built, str(tmp_path / 'gt'), sdf)
    return tmp_path, built


@pytest.mark.parametrize('frame_offset', [(0.0, 0.0), (-2.25, 1.0)])
def test_detects_frame_offset(gt_dir, frame_offset):
    tmp_path, built = gt_dir
    g = built.grid
    rng = np.random.default_rng(0)
    rr, cc = np.nonzero(built.occupied)
    keep = rng.random(rr.size) < 0.7                   # partly explored
    xs, ys = g.x0 + cc[keep] * g.res, g.y0 + rr[keep] * g.res
    noise = rng.random(rr.size) < 0.03                 # 3% spurious cells
    xs = np.concatenate([xs, rng.uniform(-2.5, 2.5, noise.sum())])
    ys = np.concatenate([ys, rng.uniform(-2.5, 2.5, noise.sum())])
    # The map frame origin is at frame_offset in the world: map coords = world - offset.
    mx, my = xs - frame_offset[0], ys - frame_offset[1]
    stem = str(tmp_path / 'robot1_map')
    save_ros_map(stem, (mx, my), 0.05, (mx.min() - 0.37, my.min() - 0.21))   # origin not on the GT lattice

    r = cma.check(str(tmp_path / 'gt'), stem + '.yaml', max_shift_m=5.0)
    assert r['best_shift_m'] == pytest.approx(frame_offset, abs=0.051)
    assert r['score_best'] > 0.9
    if frame_offset == (0.0, 0.0):
        assert r['score_as_saved'] > 0.9
    else:
        assert r['score_as_saved'] < 0.5
    assert cma.main(['--gt', str(tmp_path / 'gt'), '--map', stem + '.yaml', '--max-shift', '5']) == \
        (0 if frame_offset == (0.0, 0.0) else 1)


def test_missing_ground_truth_gives_clear_error(tmp_path, capsys):
    rc = cma.main(['--gt', str(tmp_path / 'nope'), '--map', str(tmp_path / 'm.yaml')])
    assert rc == 2
    assert 'ground truth not found' in capsys.readouterr().out


def test_missing_map_gives_clear_error(gt_dir, capsys):
    tmp_path, _ = gt_dir
    rc = cma.main(['--gt', str(tmp_path / 'gt'), '--map', str(tmp_path / 'missing.yaml')])
    assert rc == 2
    assert 'map file not found' in capsys.readouterr().out
