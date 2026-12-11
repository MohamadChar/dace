"""World generator: wall building, file formats, and the three generated worlds."""

import os

import pytest
import yaml

from exploration_eval import ground_truth as gt
from exploration_eval import world_templates
from exploration_eval.world_gen import WALL_T, Box, Door, Layout, Room, generate, to_sdf, wall_boxes


def test_wall_boxes_door_gap_and_ends():
    # One 10 m wall with a 1.2 m door at x=3: two boxes, the gap is exactly the door,
    # the outer ends are extended by half a wall thickness.
    boxes = wall_boxes([(0, 0, 10, 0)], [Door('d', (3.0, 0.0), 'x', 1.2)])
    assert len(boxes) == 2
    (cx1, _, sx1, sy1), (cx2, _, sx2, _) = sorted(boxes)
    assert sy1 == WALL_T
    assert cx1 - sx1 / 2 == pytest.approx(-WALL_T / 2) and cx1 + sx1 / 2 == pytest.approx(2.4)
    assert cx2 - sx2 / 2 == pytest.approx(3.6) and cx2 + sx2 / 2 == pytest.approx(10 + WALL_T / 2)


def test_wall_boxes_merges_collinear_segments():
    boxes = wall_boxes([(0, 0, 4, 0), (4, 0, 9, 0), (2, 0, 6, 0)], [])
    assert boxes == [(4.5, 0.0, 9 + WALL_T, WALL_T)]


def test_wall_boxes_rejects_bad_doors():
    with pytest.raises(ValueError):          # door too close to the wall end
        wall_boxes([(0, 0, 2, 0)], [Door('d', (0.5, 0.0), 'x', 1.0)])
    with pytest.raises(ValueError):          # door on a line without a wall
        wall_boxes([(0, 0, 5, 0)], [Door('d', (2.0, 1.0), 'x', 1.0)])
    with pytest.raises(ValueError):          # diagonal wall
        wall_boxes([(0, 0, 3, 3)], [])


def _tiny_layout():
    walls = [(0, 0, 8, 0), (0, 5, 8, 5), (0, 0, 0, 5), (8, 0, 8, 5), (4, 0, 4, 5)]
    return Layout(key='tiny', world_name='tiny', title='two rooms', description=['test'],
                  bounds=(0, 8, 0, 5), walls=walls, doors=[Door('B', (4.0, 2.5), 'y', 1.0)],
                  rooms=[Room('A', [[0, 4, 0, 5]]), Room('B', [[4, 8, 0, 5]])],
                  boxes=[Box('table', (6.0, 4.0), (1.0, 0.6), 0.8)],
                  start_rects=[[0.8, 3.2, 0.8, 4.2]], explore_seed=(2.0, 2.5))


def test_generate_tiny_world(tmp_path):
    out = generate(_tiny_layout(), str(tmp_path / 'sdf'), str(tmp_path / 'cfg'), preview=False)
    b = out['gt']
    assert not b.errors, b.errors
    assert all(c.ok for c in out['checks']), [c for c in out['checks'] if not c.ok]
    s = b.stats
    assert s['door_checks'][0]['measured_m'] == pytest.approx(0.95)       # 1.0 m door, half a cell lost per side
    inner = round((4 - WALL_T) / 0.05) * round((5 - WALL_T) / 0.05) * 0.05 ** 2
    assert s['rooms']['A']['explorable_m2'] == pytest.approx(inner, abs=1e-3)
    assert s['rooms']['B']['explorable_m2'] == pytest.approx(inner - 21 * 13 * 0.05 ** 2, abs=1e-3)   # table cells
    cfg = yaml.safe_load(open(out['config']))
    assert cfg['world_file'] == 'tiny.sdf' and cfg['start_area']['spacing'] == 1.0


def test_furniture_in_door_zone_fails(tmp_path):
    lay = _tiny_layout()
    lay.boxes = [Box('blocker', (4.6, 2.5), (0.4, 0.4), 0.8)]
    out = generate(lay, str(tmp_path / 'sdf'), str(tmp_path / 'cfg'), preview=False)
    furn = next(c for c in out['checks'] if c.name == 'furniture')
    assert not furn.ok and 'blocks door B' in furn.detail


def test_templates_are_deterministic():
    for fn in world_templates.TEMPLATES.values():
        assert to_sdf(fn()) == to_sdf(fn())


@pytest.mark.parametrize('name,area', [('hospital', 1000), ('university', 1400), ('warehouse', 2000)])
def test_generated_worlds_pass_all_checks(tmp_path, name, area):
    lay = world_templates.TEMPLATES[name]()
    out = generate(lay, str(tmp_path / 'sdf'), str(tmp_path / 'cfg'), preview=True)
    failed = [f'{c.name}: {c.detail}' for c in out['checks'] if not c.ok]
    assert not failed, failed
    s = out['gt'].stats
    assert s['explorable_m2'] == pytest.approx(area, rel=0.05)
    assert all(d['ok'] for d in s['door_checks'])
    assert all(len(d['connects']) >= 2 for d in s['doorway_components'])
    assert os.path.isfile(os.path.join(out['gt_dir'], 'layout_preview.png'))
    # The SDF parses back into exactly the boxes of the layout (walls + furniture).
    world = gt.parse_sdf(out['sdf'])
    assert world.name == lay.world_name and not world.unsupported
    n_walls = len(wall_boxes(lay.walls, lay.doors))
    assert len([sh for sh in world.shapes if sh.kind == 'box']) == n_walls + len(lay.boxes)
