"""Tests for metrics_core: each tracker on its own, then full replays."""

import csv
import json
import math
import os
from collections import deque

import numpy as np
import pytest
import yaml

from exploration_eval import ground_truth as gt
from exploration_eval import gt_io
from exploration_eval import metrics_core as mc
from test_ground_truth import TWO_ROOMS, config, square_room, two_rooms, world, write


def layers_for(tmp_path, walls, **cfg):
    sdf = write(tmp_path, world(*walls))
    built = gt.build(sdf, config(**cfg))
    gt_io.write_all(built, str(tmp_path / 'gt'), sdf)
    return gt_io.load_layers(str(tmp_path / 'gt' / 'gt_layers.npz'))


SCAN = mc.ScanParams(-math.pi, math.pi - math.radians(1), math.radians(1), 0.1, 10.0, 'lidar_link')


# --- geometry -------------------------------------------------------------

def test_resolve_chain_both_directions():
    tfs = [('base_footprint', 'base_link', 0.0, 0.0, 0.0),
           ('base_link', 'lidar_link', 0.1, 0.0, math.pi / 2)]
    m = mc.resolve_chain(tfs, 'base_footprint', 'lidar_link')
    assert (m.x, m.y, m.yaw) == pytest.approx((0.1, 0.0, math.pi / 2))
    inv = mc.resolve_chain(tfs, 'lidar_link', 'base_footprint')
    back = m.compose(inv)
    assert (back.x, back.y, back.yaw) == pytest.approx((0, 0, 0), abs=1e-12)
    assert mc.resolve_chain(tfs, 'base_footprint', 'camera') is None


def test_yaw_from_quat():
    assert mc.yaw_from_quat(0, 0, math.sin(0.35), math.cos(0.35)) == pytest.approx(0.7)


# --- ray casting / coverage ----------------------------------------------

def test_raycast_sees_closed_room(tmp_path):
    L = layers_for(tmp_path, square_room())
    rc = mc.RayCaster(L['grid'], L['occupied'], SCAN)
    rows, cols = rc.cast(0.3, -0.2, 0.0)
    seen = np.zeros_like(L['explorable'])
    seen[rows, cols] = True
    assert not (seen & L['occupied']).any()                     # never "sees" wall cells as free
    assert (seen & L['explorable']).sum() / L['explorable'].sum() > 0.97


def test_raycast_is_blocked_by_walls(tmp_path):
    L = layers_for(tmp_path, two_rooms(1.0), explore_seed=[-2, 0], rooms=TWO_ROOMS)
    rc = mc.RayCaster(L['grid'], L['occupied'], SCAN)
    rows, cols = rc.cast(-3.5, 1.5, 0.0)                         # far corner of room A
    seen = np.zeros_like(L['explorable'])
    seen[rows, cols] = True
    in_b = L['labels'] == 2
    assert (seen & in_b).sum() / in_b.sum() < 0.25              # only a wedge through the door


def test_raycast_max_rays(tmp_path):
    L = layers_for(tmp_path, square_room())
    dense = mc.ScanParams(-math.pi, math.pi - 2 * math.pi / 1600, 2 * math.pi / 1600, 0.1, 12.0)
    all_rays = mc.RayCaster(L['grid'], L['occupied'], dense)
    few = mc.RayCaster(L['grid'], L['occupied'], dense, max_rays=400)
    assert all_rays.rel.size == 1600 and few.rel.size == 400
    seen = lambda rc: len(set(zip(*map(list, rc.cast(0.3, -0.2, 0.0)))))  # noqa: E731
    assert seen(few) / seen(all_rays) > 0.97                               # small room: almost no gaps


def test_raycast_range_limit(tmp_path):
    L = layers_for(tmp_path, square_room(half=4.0))
    rc = mc.RayCaster(L['grid'], L['occupied'], SCAN, sensor_range=1.0)
    rows, cols = rc.cast(0.0, 0.0, 0.0)
    area = len(set(zip(rows.tolist(), cols.tolist()))) * 0.05 ** 2
    assert area == pytest.approx(math.pi, rel=0.12)             # 1 deg rays leave small gaps at 1 m


def test_coverage_overlap_and_times():
    explorable = np.ones((10, 10), dtype=bool)
    c = mc.Coverage(explorable)
    c.add('a', np.array([0, 0, 0, 1]), np.array([0, 1, 1, 0]), t=1.0)   # duplicate cell (0,1)
    c.add('b', np.array([0, 5]), np.array([0, 5]), t=2.0)
    c.add('a', np.array([0]), np.array([0]), t=3.0)                      # already seen by a
    assert c.fraction() == pytest.approx(4 / 100)
    assert c.count[0, 0] == 2 and c.count[0, 1] == 1
    assert c.overlap() == pytest.approx(1 / 4)
    assert c.overlap(1.5) == 0.0
    assert c.fraction(1.5) == pytest.approx(3 / 100)
    assert c.time_to(0.03) == 1.0 and c.time_to(0.04) == 2.0 and c.time_to(0.05) is None
    assert c.robot_fraction('a') == pytest.approx(3 / 100)


# --- rooms, motion, goals, finish ----------------------------------------

def test_room_entries_need_depth(tmp_path):
    L = layers_for(tmp_path, two_rooms(1.0), explore_seed=[-2, 0], rooms=TWO_ROOMS)
    rt = mc.RoomTracker(L['grid'], L['labels'], L['room_names'], list(L['room_shared']), 0.5)
    ev, x_at = [], {}
    t = 0.0
    for x in np.arange(-2.0, 2.01, 0.05):                       # A -> door at x=0 -> B
        t = round(t + 0.2, 6)
        x_at[t] = float(x)
        ev += rt.update('r1', float(x), 0.0, t, 0.2)
    assert [e[3] for e in ev] == ['A', 'B']
    x_entry_b = x_at[ev[1][0]]
    assert 0.55 <= x_entry_b <= 0.7                              # 0.5 m past the strip (which ends at 0.05)
    assert rt.time_in['A']['r1'] + rt.time_in['B']['r1'] == pytest.approx(t - 0.2, abs=0.21)
    assert rt.multi_entered() == []
    rt.update('r2', 2.0, 0.0, t, 0.2)
    assert rt.multi_entered() == ['B']


def test_motion_path_idle_and_first_motion():
    mt = mc.MotionTracker(jitter=0.01, idle_speed=0.02)
    t = 0.0
    mt.update('r', 0.0, 0.0, t, True)
    for _ in range(50):                                          # 10 s still, jitter 3 mm
        t += 0.2
        mt.update('r', 0.003 * (-1) ** int(t * 5), 0.0, t, True)
    m = mt.r['r']
    assert m.path == 0.0 and m.first_motion is None and m.idle == 0.0   # no idle before first motion
    for i in range(1, 51):                                       # 5 m at 0.5 m/s
        t += 0.2
        mt.update('r', 0.1 * i, 0.0, t, True)
    assert m.path == pytest.approx(5.0, abs=0.02)
    assert m.first_motion is not None
    for _ in range(25):                                          # 5 s idle
        t += 0.2
        mt.update('r', 5.0, 0.0, t, True)
    # Speed is smoothed, so idle starts ~1 s after an abrupt stop from 0.5 m/s.
    assert 4.0 <= m.idle <= 5.0


def test_goal_tracker():
    g = mc.GoalTracker(preempt_window=0.5)
    assert g.update('r', [('aa', mc.EXECUTING)], 1.0) == []
    assert g.active('r')
    ev = g.update('r', [('aa', mc.SUCCEEDED), ('bb', mc.EXECUTING)], 2.0)
    assert [e[2] for e in ev] == ['goal_succeeded']
    assert g.update('r', [('aa', mc.SUCCEEDED), ('bb', mc.ABORTED)], 3.0) == []   # pending: wait for a new goal
    ev = g.update('r', [('bb', mc.ABORTED)], 4.0)               # none came: real failure
    assert [e[2] for e in ev] == ['goal_aborted']
    g.update('r', [('bb', mc.ABORTED)], 5.0)                    # repeated status: no double count
    assert g.counts['r'] == {'sent': 2, 'succeeded': 1, 'preempted': 0, 'canceled': 0, 'aborted': 1}
    assert not g.active('r') and g.done('r') == 2


def test_goal_preemption():
    g = mc.GoalTracker(preempt_window=0.5)
    g.update('r', [('a', mc.EXECUTING)], 1.0)
    ev = g.update('r', [('a', mc.ABORTED), ('b', mc.EXECUTING)], 2.0)      # replaced in the same message
    assert [e[2] for e in ev] == ['goal_preempted']
    g.update('r', [('b', mc.ABORTED)], 3.0)                                 # abort first ...
    ev = g.update('r', [('b', mc.ABORTED), ('c', mc.ACCEPTED)], 3.3)       # ... new goal 0.3 s later
    assert [e[2] for e in ev] == ['goal_preempted']
    g.update('r', [('c', mc.ABORTED)], 10.0)                                # no new goal at all
    assert g.tick(10.2) == [] and [e[2] for e in g.tick(10.6)] == ['goal_aborted']
    g.update('r', [('d', mc.EXECUTING)], 20.0)
    g.update('r', [('d', mc.ABORTED)], 21.0)
    assert [e[2] for e in g.finalize(21.1)] == ['goal_aborted']           # end of run: unresolved = aborted
    assert g.counts['r'] == {'sent': 4, 'succeeded': 0, 'preempted': 2, 'canceled': 0, 'aborted': 2}


def test_room_entries_only_during_exploration(tmp_path):
    L = layers_for(tmp_path, two_rooms(1.0), explore_seed=[-2, 0], rooms=TWO_ROOMS)
    rt = mc.RoomTracker(L['grid'], L['labels'], L['room_names'], list(L['room_shared']), 0.5)
    ev = rt.update('r', -2.0, 0.0, 1.0, 0.2, counting=False)               # start room, not moving yet
    ev += rt.update('r', 2.0, 0.0, 2.0, 0.2, counting=True)                # exploring
    ev += rt.update('r', -2.0, 0.0, 3.0, 0.2, counting=False)              # after finish: trip home
    assert [(e[2], e[3]) for e in ev] == [('room_entry_uncounted', 'A'), ('room_entry', 'B'),
                                          ('room_entry_uncounted', 'A')]
    assert rt.entries['A'] == {} and list(rt.entries['B']) == ['r']
    assert rt.time_in['A'] == {} and rt.time_in['B']['r'] == pytest.approx(0.2)


def test_finish_by_heartbeat_and_home():
    f = mc.FinishTracker(idle_finish_sec=30, home_radius=0.5, hb_timeout=5)
    assert f.on_heartbeat('r', False, 0.0) == []                # not yet participating
    f.on_heartbeat('r', True, 1.0)
    ev = f.on_heartbeat('r', False, 100.0)
    assert ev[0][2] == 'finished' and f.get('r').finished == 100.0
    f.on_heartbeat('r', False, 101.0)
    assert f.update('r', 110.0, moving=True, active_goal=True, dist_home=3.0, goals_done=5) == []
    ev = f.update('r', 130.0, moving=False, active_goal=False, dist_home=0.2, goals_done=6)
    assert ev[0][2] == 'home' and f.get('r').home == 130.0


def test_heartbeat_lost():
    f = mc.FinishTracker(hb_timeout=5)
    f.on_heartbeat('r', True, 1.0)
    assert f.update('r', 4.0, True, True, 5.0, 0) == []
    ev = f.update('r', 7.0, True, True, 5.0, 0)
    assert ev[0][2] == 'heartbeat_lost' and f.get('r').lost


def test_finish_by_idle_fallback_and_resume():
    f = mc.FinishTracker(idle_finish_sec=30, home_radius=0.5)
    assert f.update('r', 10.0, False, False, 5.0, goals_done=0) == []   # no goal yet: never finished
    assert f.update('r', 50.0, False, False, 5.0, goals_done=0) == []
    f.update('r', 60.0, True, True, 5.0, goals_done=1)                   # moving again
    f.update('r', 70.0, False, False, 5.0, goals_done=2)                 # idle from 70
    assert f.get('r').finished is None
    ev = f.update('r', 100.0, False, False, 5.0, goals_done=2)
    assert ev[0][2] == 'finished' and f.get('r').finished == 70.0 and f.get('r').mode == 'idle'
    ev = f.update('r', 105.0, True, True, 5.0, goals_done=2)
    assert ev[0][2] == 'resumed' and f.get('r').finished is None


# --- maps -----------------------------------------------------------------

def perfect_map(L, shift_cells=(0, 0)):
    """A SLAM-like map from ground truth: explorable free, wall surface occupied."""
    ev = mc.MapEvaluator(L['occupied'], L['explorable'])
    data = np.full(L['occupied'].shape, -1, dtype=np.int8)
    data[L['explorable']] = 0
    data[ev.region & L['occupied']] = 100
    data = np.roll(data, shift_cells, axis=(0, 1))
    g = L['grid']
    return ev, data, g.res, g.origin[0], g.origin[1]


def test_map_evaluator_perfect_and_shifted(tmp_path):
    L = layers_for(tmp_path, two_rooms(1.0), explore_seed=[-2, 0], rooms=TWO_ROOMS)
    ev, data, res, ox, oy = perfect_map(L)
    m = ev.evaluate(mc.project_map(L['grid'], data, res, ox, oy))
    assert m['coverage'] == 1.0 and m['occ_precision'] == 1.0 and m['false_free_cells'] == 0
    assert m['accuracy'] == 1.0 and m['ssim'] == pytest.approx(1.0)
    assert m['align_shift_m'] == [0.0, 0.0] and m['occ_precision_aligned'] == 1.0
    _, data2, *_ = perfect_map(L, shift_cells=(3, 3))   # diagonal: every wall moves off
    m2 = ev.evaluate(mc.project_map(L['grid'], data2, res, ox, oy))
    assert m2['occ_precision'] < 0.7 and m2['ssim'] < m['ssim'] - 0.1 and m2['false_free_cells'] > 0
    # The offset is found and separated from wall quality: content moved +3 cells in x and y.
    assert m2['align_shift_m'] == [-0.15, -0.15] and m2['occ_precision_aligned'] == 1.0


def test_best_shift_prefers_zero_on_ties():
    a = np.zeros((40, 40))
    a[10:30, 20] = 1                                     # a vertical line: shifting along it changes little
    assert mc.best_shift(a, a, 5) == (0, 0)
    assert mc.best_shift(a, mc.shifted(a, 0, 2), 5) == (0, -2)


def test_project_map_with_offset_origin(tmp_path):
    # Same map stored with an origin that is not on the GT lattice (like slam_toolbox):
    # cells are re-indexed but the content lands on the same GT cells.
    L = layers_for(tmp_path, two_rooms(1.0), explore_seed=[-2, 0], rooms=TWO_ROOMS)
    ev, data, res, ox, oy = perfect_map(L)
    padded = np.full((data.shape[0] + 7, data.shape[1] + 9), -1, dtype=np.int8)
    padded[7:, 9:] = data
    m = ev.evaluate(mc.project_map(L['grid'], padded, res, ox - 9 * res + 0.012, oy - 7 * res - 0.013))
    assert m['coverage'] == 1.0 and m['occ_precision'] == 1.0 and m['accuracy'] == 1.0


def test_ssim_matches_skimage():
    sk = pytest.importorskip('skimage.metrics')
    rng = np.random.default_rng(3)
    a = rng.choice([0.0, 0.5, 1.0], size=(60, 80))
    b = a.copy()
    b[rng.random(a.shape) < 0.2] = 0.5
    ref = sk.structural_similarity(a, b, win_size=7, data_range=1.0)
    assert mc.ssim(a, b) == pytest.approx(ref, abs=1e-9)
    assert mc.ssim(a, a) == pytest.approx(1.0)


# --- comms, cpu, health ---------------------------------------------------

def test_comms_tracker():
    c = mc.CommsTracker()
    c.register('/frontier_bids', 'coordination', 'diffrobot_interfaces/msg/FrontierBid')
    c.register('/robot1/localized_scan', 'mapping', 'slam_toolbox/msg/LocalizedLaserScan')
    c.add('/frontier_bids', 100)
    c.add('/frontier_bids', 50)
    c.add('/robot1/localized_scan', 2000)
    assert c.take_window() == {'coordination': 150, 'mapping': 2000}
    assert c.take_window() == {}
    assert c.group_totals()['coordination'] == {'bytes': 150, 'msgs': 2}


def test_classify_process():
    f = mc.classify_process
    assert f('/ws/install/lib/multi_diffrobot_exploration/frontier_auction --ros-args -r __node:=frontier_auction '
             '-r __ns:=/robot2 --params-file /tmp/x.yaml') == ('exploration', 'robot2')
    assert f('/opt/ros/kilted/lib/slam_toolbox/async_slam_toolbox_node --ros-args -r __ns:=/robot1') == \
        ('slam', 'robot1')
    assert f('/opt/ros/kilted/lib/nav2_controller/controller_server --ros-args -r __ns:=/robot1')[0] == 'nav2'
    assert f('ruby /usr/bin/gz sim -r -s world3.sdf') == ('gazebo', 'shared')
    assert f('/usr/bin/python3 /opt/ros/kilted/bin/ros2 launch x y') == ('other', 'shared')


def test_cpu_tracker():
    c = mc.CpuTracker()
    c.add([{'cmdline': 'frontier_auction -r __ns:=/robot1', 'cpu': 10.0, 'rss': 50e6},
           {'cmdline': 'frontier_detection -r __ns:=/robot1', 'cpu': 20.0, 'rss': 60e6},
           {'cmdline': 'gz sim -s', 'cpu': 150.0, 'rss': 900e6}])
    c.add([{'cmdline': 'frontier_auction -r __ns:=/robot1', 'cpu': 40.0, 'rss': 50e6}])
    s = c.summary()
    assert s['exploration']['robot1'] == {'cpu_mean': 35.0, 'cpu_max': 40.0, 'rss_mb_mean': 80.0, 'rss_mb_max': 110.0}
    assert c.latest_total() == 40.0


def test_health_rtf_and_stall():
    h = mc.HealthTracker(window=2, stall_sec=5)
    for i in range(5):
        h.update(sim=i * 0.5, wall=float(i))
    assert h.rtf() == pytest.approx(0.5)
    ev = []
    for i in range(5, 12):
        ev += h.update(sim=2.0, wall=float(i))
    assert [e[2] for e in ev] == ['clock_stall'] and h.stalls == 1


# --- full replay ----------------------------------------------------------

def bfs_path(nav, grid, start, goal):
    s, gl = grid.cell_of(*start), grid.cell_of(*goal)
    assert nav[s] and nav[gl], (start, goal)
    prev = {s: None}
    q = deque([s])
    while q:
        c = q.popleft()
        if c == gl:
            break
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            n = (c[0] + dr, c[1] + dc)
            if grid.inside(*n) and nav[n] and n not in prev:
                prev[n] = c
                q.append(n)
    path, c = [], gl
    while c is not None:
        path.append((grid.x0 + c[1] * grid.res, grid.y0 + c[0] * grid.res))
        c = prev[c]
    return path[::-1]


def replay(L, routes, scan, tick=0.2, cells_per_tick=1, with_maps=True):
    """Drive the engine like the ROS node would. routes: robot -> list of waypoints.
    Each leg is one Nav2 goal; heartbeats on during exploration, off before the
    return leg (the last waypoint, = home)."""
    eng = mc.MetricsEngine(L, {'sample_period': 1.0, 'map_eval_period': 10.0})
    g = L['grid']
    nav = L['navigable']
    plans = {}
    for r, wps in routes.items():
        legs = [bfs_path(nav, g, a, b) for a, b in zip(wps[:-1], wps[1:])]
        plans[r] = legs
        eng.on_scan_info(r, scan)
        eng.on_static_tf(r, [('base_footprint', 'base_link', 0.0, 0.0, 0.0),
                             ('base_link', 'lidar_link', 0.05, 0.0, 0.0)])
    t = 100.0
    state = {r: {'leg': 0, 'i': 0, 'status': {}} for r in routes}
    for r in routes:                                       # still for 2 s first (bring-up)
        eng.on_pose(r, *routes[r][0], 0.0, t)
    for _ in range(10):
        t += tick
        for r in routes:
            eng.on_pose(r, *routes[r][0], 0.0, t)
            eng.on_heartbeat(r, True, t)
        eng.tick(t)
    route_len = {r: sum(len(leg) - 1 for leg in plans[r]) * g.res for r in routes}
    done = set()
    while len(done) < len(routes):
        t += tick
        for r in routes:
            st = state[r]
            if r in done:
                eng.on_pose(r, *routes[r][-1], 0.0, t)
                continue
            leg = plans[r][st['leg']]
            uuid = f'{r}-goal-{st["leg"]:03d}'
            st['status'][uuid] = mc.EXECUTING
            st['i'] = min(st['i'] + cells_per_tick, len(leg) - 1)
            p0, p1 = leg[max(0, st['i'] - 1)], leg[st['i']]
            yaw = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
            eng.on_pose(r, p1[0], p1[1], yaw, t)
            if st['i'] == len(leg) - 1:
                st['status'][uuid] = mc.SUCCEEDED
                st['leg'] += 1
                st['i'] = 0
                if st['leg'] == len(plans[r]) - 1:
                    eng.on_heartbeat(r, False, t)           # exploration done; next leg goes home
                if st['leg'] == len(plans[r]):
                    done.add(r)
            elif st['leg'] < len(plans[r]) - 1:
                eng.on_heartbeat(r, True, t)
            eng.on_goal_status(r, list(st['status'].items()), t)
            eng.on_comm('/frontier_bids', 120)
        eng.tick(t)
    for _ in range(10):                                    # settle at home
        t += tick
        for r in routes:
            eng.on_pose(r, *routes[r][-1], 0.0, t)
        eng.tick(t)
    if with_maps:
        ev, data, res, ox, oy = perfect_map(L)
        for r in routes:
            eng.on_map(r, data, res, ox, oy)
        eng.evaluate_maps(t)
    return eng, route_len


def test_replay_two_rooms(tmp_path):
    L = layers_for(tmp_path, two_rooms(1.0), explore_seed=[-2, 0], rooms=TWO_ROOMS)
    routes = {'robot1': [(-3.0, 0.5), (-1.5, -1.0), (-3.0, 0.5)],
              'robot2': [(-2.5, -1.0), (2.0, 0.5), (-2.5, -1.0)]}
    eng, route_len = replay(L, routes, SCAN)
    eng.comms.register('/frontier_bids', 'coordination', 'x')    # registered late: earlier bytes ignored
    s = eng.summary()
    assert s['coverage']['final'] > 0.98
    assert eng.status()['t0'] == s['t0_sim'] > 100.0          # status carries t0 = first motion (run_batch failure)
    # robot1 never leaves its start room A; robot2 enters B while exploring and
    # returns to A only after finishing: neither counts as an entry of A.
    assert s['rooms']['A']['entered_by'] == []
    assert s['rooms']['B']['entered_by'] == ['robot2']
    assert s['rooms_multi_entered'] == []
    for r in routes:
        assert s['per_robot'][r]['path_m'] == pytest.approx(route_len[r], rel=0.02)
        assert s['per_robot'][r]['finish_mode'] == 'heartbeat'
        assert s['per_robot'][r]['t_home'] is not None
        assert s['per_robot'][r]['sensor']['mount'] == [0.05, 0.0, 0.0]
    assert s['all_finished']


def test_replay_world3_and_outputs(tmp_path):
    from test_worlds import find_world
    sdf = find_world('world3_multi_room_complex.sdf')
    if sdf is None:
        pytest.skip('world3 not found')
    cfg = yaml.safe_load(open(os.path.join(os.path.dirname(__file__), '..', 'worlds',
                                           'world3_multi_room_complex', 'world.yaml')))
    built = gt.build(sdf, cfg)
    gt_io.write_all(built, str(tmp_path / 'gt'), sdf)
    L = gt_io.load_layers(str(tmp_path / 'gt' / 'gt_layers.npz'))
    home1, home2 = (-2.25, 0.0), (-2.25, 1.0)
    routes = {  # north/east rooms vs west/south rooms
        'robot1': [home1, (0.0, 5.0), (-9.0, 9.0), (0.0, 9.3), (9.5, 9.0), (10.5, 2.0), (3.0, 2.5), home1],
        'robot2': [home2, (-7.0, 0.0), (-10.0, -2.0), (-10.0, -9.0), (0.0, -9.5), (9.0, -9.0), (10.5, -4.5),
                   (3.0, -2.5), home2]}
    scan = mc.ScanParams(-math.pi, math.pi - math.radians(2), math.radians(2), 0.12, 6.0, 'lidar_link')
    eng, route_len = replay(L, routes, scan, cells_per_tick=2)
    s = eng.summary()

    assert s['coverage']['final'] > 0.97
    assert s['coverage']['t50'] < s['coverage']['t90']
    assert 0.0 < s['overlap']['at_t90'] < 0.6
    entered = {n: v['entered_by'] for n, v in s['rooms'].items()}
    assert entered['R1_grand_hall'] == ['robot1'] and entered['R4_workshop'] == ['robot2']
    # Both start in R10 (not counted) but come back through it while still exploring
    # (last waypoint before home), so R10 is entered by both; the corridor is shared.
    assert entered['R10_central'] == ['robot1', 'robot2']
    assert s['rooms_multi_entered'] == ['R10_central']
    for r in routes:
        pr = s['per_robot'][r]
        assert pr['path_m'] == pytest.approx(route_len[r], rel=0.02)
        assert pr['goals']['succeeded'] == len(routes[r]) - 1
        assert pr['t_finished'] is not None and pr['t_home'] > pr['t_finished']
        assert pr['map']['occ_precision'] == 1.0 and pr['map']['ssim'] > 0.99

    out = tmp_path / 'run'
    eng.write(str(out), meta={'test': True}, final=True)
    js = json.loads((out / 'summary.json').read_text())
    assert js['status'] == 'final' and js['meta'] == {'test': True}
    rows = list(csv.DictReader(open(out / 'timeseries.csv')))
    assert len(rows) >= s['duration_s'] - 2
    assert float(rows[-1]['coverage']) == pytest.approx(s['coverage']['final'], abs=1e-4)
    # Positions: the last row has each robot back home; yaw is wrapped to [-pi, pi].
    assert (float(rows[-1]['robot1_x']), float(rows[-1]['robot1_y'])) == pytest.approx(home1, abs=0.06)
    assert (float(rows[-1]['robot2_x']), float(rows[-1]['robot2_y'])) == pytest.approx(home2, abs=0.06)
    assert all(abs(float(r['robot1_yaw'])) <= round(math.pi, 3) for r in rows if r['robot1_yaw'] != '')
    t90_rows = [float(r['t_rel']) for r in rows if float(r['coverage']) >= 0.9]
    assert t90_rows[0] == pytest.approx(s['coverage']['t90'], abs=1.01)
    events = list(csv.DictReader(open(out / 'events.csv')))
    assert sum(e['event'] == 'finished' for e in events) == 2
    for f in ('coverage.png', 'coverage_layers.npz', 'maps/robot1_map.pgm', 'maps/robot1_map.yaml'):
        assert (out / f).is_file(), f
