"""Unit tests for ground_truth.py and gt_io.py on small synthetic worlds."""

import math
import os

import numpy as np
import pytest
import yaml
from PIL import Image

from exploration_eval import ground_truth as gt
from exploration_eval import gt_io

RES = 0.05


def box(name, x, y, z, sx, sy, sz, yaw=0.0, static=True, extra=''):
    return (f'<model name="{name}"><static>{str(static).lower()}</static><pose>{x} {y} {z} 0 0 {yaw}</pose>'
            f'<link name="link"><collision name="c"><geometry><box><size>{sx} {sy} {sz}</size></box>'
            f'</geometry></collision></link>{extra}</model>')


def world(*models, name='test'):
    return f'<?xml version="1.0"?><sdf version="1.9"><world name="{name}">{"".join(models)}</world></sdf>'


def write(tmp_path, text, fname='w.sdf'):
    p = tmp_path / fname
    p.write_text(text)
    return str(p)


def square_room(half=2.0, door=None, t=0.15):
    """Closed square room of side 2*half centered at 0, optional door gap in the east wall."""
    walls = [box('n', 0, half, 1, 2 * half + t, t, 2), box('s', 0, -half, 1, 2 * half + t, t, 2),
             box('w', -half, 0, 1, t, 2 * half + t, 2)]
    if door is None:
        walls.append(box('e', half, 0, 1, t, 2 * half + t, 2))
    else:
        seg = (2 * half + t - door) / 2.0
        walls.append(box('e1', half, -half - t / 2 + seg / 2, 1, t, seg, 2))
        walls.append(box('e2', half, half + t / 2 - seg / 2, 1, t, seg, 2))
    return walls


def config(**kw):
    c = {'resolution': RES, 'scan_height': 0.18, 'robot_radius': 0.125, 'boundary_margin': 0.075,
         'explore_seed': [0.0, 0.0], 'rooms': []}
    c.update(kw)
    return c


# --- parsing --------------------------------------------------------------

def test_pose_composition_model_link_collision(tmp_path):
    # Model at (1, 0) rotated 90 deg; link offset (2, 0) -> world (1, 2).
    m = ('<model name="m"><static>true</static><pose>1 0 0.5 0 0 1.5707963267948966</pose>'
         '<link name="l"><pose>2 0 0 0 0 0</pose><collision name="c"><pose>0 0 0.1 0 0 0</pose>'
         '<geometry><box><size>1 1 1</size></box></geometry></collision></link></model>')
    w = gt.parse_sdf(write(tmp_path, world(m)))
    s = w.shapes[0]
    assert s.pose.x == pytest.approx(1.0)
    assert s.pose.y == pytest.approx(2.0)
    assert s.pose.z == pytest.approx(0.6)
    assert s.pose.yaw == pytest.approx(math.pi / 2)


def test_pose_in_degrees(tmp_path):
    m = ('<model name="m"><static>true</static><pose degrees="true">0 0 0 0 0 90</pose>'
         '<link name="l"><collision name="c"><geometry><box><size>1 1 1</size></box></geometry>'
         '</collision></link></model>')
    assert gt.parse_sdf(write(tmp_path, world(m))).shapes[0].pose.yaw == pytest.approx(math.pi / 2)


def test_nested_model_and_static_inheritance(tmp_path):
    inner = box('inner', 1, 0, 0, 1, 1, 1, static=False)
    outer = box('outer', 0, 2, 1, 1, 1, 1, extra=inner)
    w = gt.parse_sdf(write(tmp_path, world(outer)))
    nested = [s for s in w.shapes if 'inner' in s.name][0]
    assert nested.pose.x == pytest.approx(1.0) and nested.pose.y == pytest.approx(2.0)
    assert nested.static  # inherits <static> from the parent


def test_mesh_and_include_are_reported_unsupported(tmp_path):
    mesh = ('<model name="b"><static>true</static><link name="l"><collision name="c"><geometry>'
            '<mesh><uri>x.stl</uri></mesh></geometry></collision></link></model>')
    inc = '<include><uri>model://thing</uri></include>'
    w = gt.parse_sdf(write(tmp_path, world(mesh, inc)))
    assert len(w.unsupported) == 2
    built = gt.build(write(tmp_path, world(mesh, *square_room()), 'b.sdf'), config())
    assert any('unsupported geometry' in e for e in built.errors)


def test_non_static_model_warns(tmp_path):
    w = gt.parse_sdf(write(tmp_path, world(box('crate', 0, 0, 0.3, 1, 1, 0.6, static=False))))
    assert any('not static' in m for m in w.warnings)


# --- rasterization --------------------------------------------------------

def test_wall_is_three_cells_and_door_loses_half_cell_per_side(tmp_path):
    built = gt.build(write(tmp_path, world(*square_room(door=1.0))), config())
    g = built.grid
    # Wall at x = 2.0, 0.15 thick: occupied cells at x = 1.95, 2.0, 2.05.
    row = g.cell_of(0.0, -1.0)[0]
    cols = [c for c in range(g.width) if built.occupied[row, c] and g.x0 + c * RES > 1.0]
    assert [round(g.x0 + c * RES, 3) for c in cols] == [1.95, 2.0, 2.05]
    assert gt.measure_gap(g, ~built.occupied, (2.0, 0.0), 'y') == pytest.approx(0.95)


def test_height_filter(tmp_path):
    low = box('low', 0, 0, 0.05, 1, 1, 0.1)        # z 0 .. 0.1: below the scan
    high = box('high', 3, 0, 1.5, 1, 1, 1)         # z 1 .. 2: above the scan
    hit = box('hit', 6, 0, 0.3, 1, 1, 0.6)         # z 0 .. 0.6: crosses 0.18
    w = gt.parse_sdf(write(tmp_path, world(low, high, hit)))
    keep, skip = gt.shapes_at_height(w.shapes, 0.18)
    assert [s.name.split('/')[0] for s in keep] == ['hit']
    assert sorted(s.name.split('/')[0] for s in skip) == ['high', 'low']


def test_rotated_box_area(tmp_path):
    w = gt.parse_sdf(write(tmp_path, world(box('r', 0, 0, 0.5, 2.0, 1.0, 1, yaw=math.pi / 4))))
    grid = gt.make_grid(w.shapes, RES, 0.5)
    occ, _ = gt.rasterize(grid, w.shapes)
    assert occ.sum() * RES ** 2 == pytest.approx(2.0, rel=0.06)


def test_cylinder_area(tmp_path):
    m = ('<model name="p"><static>true</static><pose>1 1 0.5 0 0 0</pose><link name="l">'
         '<collision name="c"><geometry><cylinder><radius>0.5</radius><length>1</length></cylinder>'
         '</geometry></collision></link></model>')
    w = gt.parse_sdf(write(tmp_path, world(m)))
    grid = gt.make_grid(w.shapes, RES, 0.5)
    occ, _ = gt.rasterize(grid, w.shapes)
    assert occ.sum() * RES ** 2 == pytest.approx(math.pi * 0.25, rel=0.06)


def test_thin_shape_is_not_lost(tmp_path):
    # 0.02 m thick, placed between cell centers: no center falls inside.
    w = gt.parse_sdf(write(tmp_path, world(box('thin', 0.0, 0.025, 0.5, 1.0, 0.02, 1))))
    grid = gt.make_grid(w.shapes, RES, 0.5)
    occ, thin = gt.rasterize(grid, w.shapes)
    assert thin and occ.sum() >= 20  # a continuous line across 1 m


# --- connectivity, rooms, validation -------------------------------------

def test_closed_room_explorable_area(tmp_path):
    built = gt.build(write(tmp_path, world(*square_room())), config())
    assert not built.errors
    # Interior 3.85 x 3.85 m (centers strictly inside the walls): 77 x 77 cells.
    assert built.explorable.sum() == 77 * 77
    assert any('no rooms configured' in w for w in built.warnings)


def test_open_building_is_an_error(tmp_path):
    built = gt.build(write(tmp_path, world(*square_room(door=1.0))), config())
    assert any('not closed' in e for e in built.errors)


def test_seed_inside_obstacle_raises(tmp_path):
    with pytest.raises(ValueError):
        gt.build(write(tmp_path, world(*square_room())), config(explore_seed=[2.0, 0.0]))


def two_rooms(door):
    """Two 4 x 4 m rooms side by side, joined by a door in the wall at x = 0."""
    t = 0.15
    walls = [box('n', 0, 2, 1, 8 + t, t, 2), box('s', 0, -2, 1, 8 + t, t, 2),
             box('w', -4, 0, 1, t, 4 + t, 2), box('e', 4, 0, 1, t, 4 + t, 2)]
    seg = (4 - door) / 2.0
    walls += [box('m1', 0, -2 + seg / 2, 1, t, seg, 2), box('m2', 0, 2 - seg / 2, 1, t, seg, 2)]
    return walls


TWO_ROOMS = [{'name': 'A', 'rects': [[-4, 0, -2, 2]]}, {'name': 'B', 'rects': [[0, 4, -2, 2]]}]


def test_rooms_and_doorway_strip(tmp_path):
    built = gt.build(write(tmp_path, world(*two_rooms(1.0))), config(explore_seed=[-2, 0], rooms=TWO_ROOMS))
    assert not built.errors, built.errors
    doors = built.stats['doorway_components']
    assert len(doors) == 1 and doors[0]['connects'] == ['A', 'B']
    assert built.stats['rooms']['A']['explorable_m2'] == pytest.approx(built.stats['rooms']['B']['explorable_m2'])


def test_wrong_room_rectangle_is_flagged(tmp_path):
    rooms = [{'name': 'A', 'rects': [[-4, -1, -2, 2]]}, {'name': 'B', 'rects': [[0, 4, -2, 2]]}]
    built = gt.build(write(tmp_path, world(*two_rooms(1.0))), config(explore_seed=[-2, 0], rooms=rooms))
    assert any('unlabeled area' in e for e in built.errors)


def test_overlapping_rooms_are_flagged(tmp_path):
    rooms = [{'name': 'A', 'rects': [[-4, 1, -2, 2]]}, {'name': 'B', 'rects': [[0, 4, -2, 2]]}]
    built = gt.build(write(tmp_path, world(*two_rooms(1.0))), config(explore_seed=[-2, 0], rooms=rooms))
    assert any('overlaps' in e for e in built.errors)


def test_notch_is_merged_into_room(tmp_path):
    # Miniature of world3: an inner room whose walls end exactly at the corner
    # lines (no overlap) inside a corridor ring. Each outer corner of the inner
    # room leaves one free cell outside every rectangle: 4 notches.
    t = 0.15
    seg = (4 - 1.0) / 2.0
    inner = [box('in_n', 0, 2, 1, 4, t, 2), box('in_s', 0, -2, 1, 4, t, 2), box('in_w', -2, 0, 1, t, 4, 2),
             box('in_e1', 2, -2 + seg / 2, 1, t, seg, 2), box('in_e2', 2, 2 - seg / 2, 1, t, seg, 2)]
    outer = [box('o_n', 0, 4, 1, 8 + t, t, 2), box('o_s', 0, -4, 1, 8 + t, t, 2),
             box('o_w', -4, 0, 1, t, 8 + t, 2), box('o_e', 4, 0, 1, t, 8 + t, 2)]
    rooms = [{'name': 'corridor', 'shared': True,
              'rects': [[-4, 4, 2, 4], [-4, 4, -4, -2], [-4, -2, -4, 4], [2, 4, -4, 4]]},
             {'name': 'A', 'rects': [[-2, 2, -2, 2]]}]
    built = gt.build(write(tmp_path, world(*inner, *outer)), config(explore_seed=[-3, 0], rooms=rooms))
    assert not built.errors, built.errors
    assert built.stats['notches_merged'] == 4
    assert len(built.stats['doorway_components']) == 1
    assert built.labels[built.grid.cell_of(-2.05, 2.05)] == 1   # notch now belongs to the corridor


def test_door_narrower_than_robot_makes_room_unreachable(tmp_path):
    built = gt.build(write(tmp_path, world(*two_rooms(0.2))), config(explore_seed=[-2, 0], rooms=TWO_ROOMS))
    assert any("'B' is not reachable" in e for e in built.errors)
    assert built.explorable[built.grid.cell_of(2, 0)]       # the LiDAR can still see it


def test_door_check_failure(tmp_path):
    cfg = config(explore_seed=[-2, 0], rooms=TWO_ROOMS,
                 door_checks=[{'name': 'mid', 'center': [0, 0], 'axis': 'y', 'width': 1.5}])
    built = gt.build(write(tmp_path, world(*two_rooms(1.0))), cfg)
    assert any("door 'mid'" in e for e in built.errors)


def test_world_name_mismatch(tmp_path):
    built = gt.build(write(tmp_path, world(*square_room())), config(world_name='other'))
    assert any('world name' in e for e in built.errors)


# --- outputs --------------------------------------------------------------

def test_outputs_roundtrip_and_ros_map_orientation(tmp_path):
    # A pillar in the north-west corner must appear top-left in the image.
    walls = square_room() + [box('p', -1.5, 1.5, 0.5, 0.4, 0.4, 1)]
    sdf = write(tmp_path, world(*walls))
    built = gt.build(sdf, config())
    out = tmp_path / 'out'
    gt_io.write_all(built, str(out), sdf)

    meta = yaml.safe_load((out / 'gt_map.yaml').read_text())
    img = np.array(Image.open(out / 'gt_map.pgm'))
    h = img.shape[0]

    def pixel(x, y):  # map_server convention: image row 0 is the top
        col = int(math.floor((x - meta['origin'][0]) / meta['resolution']))
        row = h - 1 - int(math.floor((y - meta['origin'][1]) / meta['resolution']))
        return img[row, col]

    assert pixel(-1.5, 1.5) == gt_io.PGM_OCC       # pillar
    assert pixel(1.5, -1.5) == gt_io.PGM_FREE      # empty corner
    assert pixel(2.3, 0.0) == gt_io.PGM_UNKNOWN     # just outside the east wall

    def decoded(x, y):  # map_server trinary decoding with the thresholds from the yaml
        p = (255 - int(pixel(x, y))) / 255.0
        return 'occ' if p > meta['occupied_thresh'] else 'free' if p < meta['free_thresh'] else 'unknown'

    assert (decoded(2.3, 0.0), decoded(1.5, -1.5), decoded(-1.5, 1.5)) == ('unknown', 'free', 'occ')
    assert pixel(2.0, 0.0) == gt_io.PGM_OCC         # the east wall itself

    layers = gt_io.load_layers(str(out / 'gt_layers.npz'))
    assert np.array_equal(layers['explorable'], built.explorable)
    assert layers['grid'] == built.grid
    stats = yaml.safe_load((out / 'gt_stats.yaml').read_text())
    assert len(stats['inputs']['sdf_sha256']) == 64
    assert os.path.isfile(out / 'gt_preview.png')
