"""Tests for run_batch: unit tests, then whole runs with fake processes
(test/fakes) standing in for the simulation, the logger and the exploration."""

import csv
import json
import math
import os
import signal
import socket
import subprocess
import sys
import threading
import time

import psutil
import pytest
import yaml

from exploration_eval import ground_truth as gt
from exploration_eval import gt_io, sdf_to_gt
from exploration_eval import run_batch as rb
from test_ground_truth import TWO_ROOMS, config, two_rooms, world, write

FAKES = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fakes')
START = {'rects': [[-3.5, -0.5, -1.5, 1.5]], 'clearance': 0.4, 'spacing': 1.0}   # inside room A


@pytest.fixture
def setup(tmp_path, monkeypatch):
    """A two-room world with ground truth, a fake installed exploration package,
    and the resolvers pointed at them."""
    sdf = write(tmp_path, world(*two_rooms(1.0)))
    cfg = config(explore_seed=[-2, 0], rooms=TWO_ROOMS, start_area=START, world_file='w.sdf')
    (tmp_path / 'world.yaml').write_text(yaml.safe_dump(cfg))
    gt_io.write_all(gt.build(sdf, cfg), str(tmp_path / 'gt'), sdf)
    share = tmp_path / 'share'
    (share / 'config').mkdir(parents=True)
    (share / 'launch').mkdir()
    (share / 'config' / 'explore_params.yaml').write_text(yaml.safe_dump({
        '/**': {'ros__parameters': {'use_sim_time': True}},
        '$(var namespace)/frontier_selection': {'ros__parameters': {'distance_weight': 2.5}}}))
    (share / 'launch' / 'explore.launch.py').write_text("DeclareLaunchArgument('params_file', default_value=x)")
    monkeypatch.setattr(sdf_to_gt, 'resolve_config', lambda key: str(tmp_path / 'world.yaml'))
    monkeypatch.setattr(sdf_to_gt, 'resolve_world', lambda arg, c: sdf)
    monkeypatch.setattr(gt_io, 'resolve_gt_dir', lambda key: str(tmp_path / 'gt'))
    monkeypatch.setattr(rb, 'explore_share', lambda ws, pkg: str(share))
    return tmp_path


def free_port():
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]


PORT = free_port()     # the fake router's port for this test session (never the real 7447)


def experiment(tmp_path, **kw):
    exp = {
        'name': 'test', 'out_root': str(tmp_path / 'runs'), 'worlds': ['two_rooms'], 'robots': [2], 'seeds': [1],
        'methods': {'ours': {}}, 'timeout_s': 60, 'home_cap_s': 10, 'startup_timeout_s': 15,
        'logger_timeout_s': 10, 'stall_timeout_s': 3, 'settle_s': 0.2,
        # never touch the real router or real ROS processes on the machine running the tests
        'router_port': PORT, 'router_process': 'fake_router.py', 'router_timeout_s': 10,
        'leftover_pattern': r'fake_(sim|logger|explore)\.py', 'min_free_mem_gb': 0.05,
        'commands': {'router': [sys.executable, f'{FAKES}/fake_router.py', str(PORT)],
                     'sim': [sys.executable, f'{FAKES}/fake_sim.py', '{robots}'],
                     'logger': [sys.executable, f'{FAKES}/fake_logger.py', 'out_dir:={run_dir}', '{robot_list}'],
                     'explore': [sys.executable, f'{FAKES}/fake_explore.py', 'namespace:={robot}',
                                 'params_file:={params_file}'],
                     'cancel_nav': [sys.executable, f'{FAKES}/fake_cancel.py',
                                    '/{robot}/navigate_to_pose/_action/cancel_goal', '{{}}']}}
    exp.update(kw)
    path = tmp_path / 'exp.yaml'
    path.write_text(yaml.safe_dump(exp))
    return str(path)


def run_dir(tmp_path, seed=1, method='ours', n=2):
    return tmp_path / 'runs' / 'test' / f'two_rooms__{method}__r{n}__s{seed:02d}'


def meta(tmp_path, **kw):
    return json.loads((run_dir(tmp_path, **kw) / 'run_meta.json').read_text())


def leftovers():
    out = []
    for p in psutil.process_iter(['pid']):
        try:
            if p.environ().get('EXPLORATION_EVAL_RUN', '').startswith('test/'):
                out.append(p.pid)
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            pass
    return out


# --- units ------------------------------------------------------------------

def test_expand_runs():
    exp = rb._deep_update(rb.DEFAULTS, {'worlds': ['w1', 'w3'], 'robots': [2, 3], 'seeds': [1, 2, 3],
                                        'methods': {'ours': {}, 'base': {}}})
    runs = rb.expand_runs(exp)
    assert len(runs) == 2 * 2 * 2 * 3
    assert runs[0].run_id == 'w1__ours__r2__s01' and [r.index for r in runs] == list(range(24))
    assert len({r.run_id for r in runs}) == 24


def test_start_poses(setup):
    L = gt_io.load_layers(str(setup / 'gt' / 'gt_layers.npz'))
    g = L['grid']
    poses = rb.sample_start_poses(L, START, 3, seed=7)
    assert poses == rb.sample_start_poses(L, START, 3, seed=7)            # reproducible
    assert poses != rb.sample_start_poses(L, START, 3, seed=8)
    clear = L['navigable'] & ~gt.dilate_disk(L['occupied'], 0.4 / g.res)
    for i, (x, y, yaw) in enumerate(poses):
        assert -3.5 <= x <= -0.5 and -1.5 <= y <= 1.5 and -math.pi <= yaw <= math.pi
        assert clear[g.cell_of(x, y)]
        for x2, y2, _ in poses[i + 1:]:
            assert math.hypot(x - x2, y - y2) >= 1.0
    with pytest.raises(ValueError):
        rb.sample_start_poses(L, START, 40, seed=1)                        # does not fit


def test_robots_arg_parses_like_the_launch_file():
    s = rb.robots_arg(['robot1', 'robot2'], [(-2.25, 0.0, 0.5), (1.0, -1.5, -3.1)])
    parsed = [yaml.safe_load(r.strip()) for r in s.split(';') if r.strip()]
    assert parsed[0] == {'name': 'robot1', 'pose': {'x': -2.25, 'y': 0.0, 'z': 0.0, 'roll': 0.0,
                                                   'pitch': 0.0, 'yaw': 0.5}}
    assert parsed[1]['pose']['yaw'] == -3.1


def test_merge_overrides():
    base = {'/**': {'ros__parameters': {'a': 1}},
            '$(var namespace)/frontier_selection': {'ros__parameters': {'w': 2.5, 'k': 1}}}
    out = rb.merge_overrides(base, {'frontier_selection': {'w': 0.0}, '*': {'b': 2},
                                    'frontier_auction': {'x': 3}})
    assert out['$(var namespace)/frontier_selection']['ros__parameters'] == {'w': 0.0, 'k': 1}
    assert out['/**']['ros__parameters'] == {'a': 1, 'b': 2}
    assert out['$(var namespace)/frontier_auction']['ros__parameters'] == {'x': 3}
    assert base['$(var namespace)/frontier_selection']['ros__parameters']['w'] == 2.5   # input unchanged


def test_monitor():
    def st(t, fin=False, home=()):
        return {'t': t, 'all_finished': fin, 'home': list(home)}
    m = rb.Monitor(['r1', 'r2'], timeout_s=100, home_cap_s=20, stall_timeout_s=5)
    assert m.step(st(10), 0.0, []) is None
    assert m.step(st(50, True, ['r1']), 1.0, []) is None                  # finished, r2 not home yet
    assert m.step(st(60, True, ['r1', 'r2']), 2.0, []) == 'finished'
    m = rb.Monitor(['r1'], 100, 20, 5)
    m.step(st(10), 0.0, [])
    m.step(st(50, True), 1.0, [])
    assert m.step(st(70, True), 2.0, []) == 'finished_no_home'            # home cap
    m = rb.Monitor(['r1'], 100, 20, 5)
    m.step(st(10), 0.0, [])
    assert m.step(st(110), 1.0, []) == 'timeout'
    m = rb.Monitor(['r1'], 100, 20, 5)
    m.step(st(10), 0.0, [])
    assert m.step(st(10), 4.0, []) is None and m.step(st(10), 6.0, []) == 'stalled'
    assert rb.Monitor(['r1'], 100, 20, 5).step(st(10), 0.0, ['sim']) == 'crashed'


def test_validity():
    good = {'status': 'final', 'health': {'rtf_min': 0.9, 'clock_stalls': 0}}
    assert rb.validity('finished', good, 0.8) == (True, [])
    assert rb.validity('timeout', good, 0.8)[0] is False
    ok, why = rb.validity('finished', {'status': 'final', 'health': {'rtf_min': 0.7, 'clock_stalls': 1}}, 0.8)
    assert not ok and len(why) == 2
    assert rb.validity('finished', None, 0.8) == (False, ['no final summary'])


def test_overrides_need_params_file_support(setup):
    (setup / 'share' / 'launch' / 'explore.launch.py').write_text('# old launch file')
    path = experiment(setup, methods={'ablation': {'overrides': {'frontier_selection': {'w': 0}}}})
    exp = rb.load_experiment(path)
    with pytest.raises(ValueError, match='params_file'):
        rb.prepare_run(exp, rb.expand_runs(exp)[0], str(setup / 'runs' / 'test'))
    exp = rb.load_experiment(experiment(setup))                                 # no overrides: arg dropped
    prep = rb.prepare_run(exp, rb.expand_runs(exp)[0], str(setup / 'runs' / 'test'))
    assert not any('params_file' in c for c in prep['cmd_explore']['robot1'])


def test_message_loss_seed_is_the_run_seed(setup):
    loss = {'loss20': {'overrides': {'*': {'msg_drop_prob': 0.2}}}}
    exp = rb.load_experiment(experiment(setup, methods=loss, seeds=[4]))
    prep = rb.prepare_run(exp, rb.expand_runs(exp)[0], str(setup / 'runs' / 'test'))
    assert prep['params']['/**']['ros__parameters']['msg_drop_seed'] == 4

    window = {'disc': {'overrides': {'*': {'disconnect_robot': 'robot2', 'disconnect_duration_s': 60.0}}}}
    exp = rb.load_experiment(experiment(setup, methods=window, seeds=[7]))
    prep = rb.prepare_run(exp, rb.expand_runs(exp)[0], str(setup / 'runs' / 'test'))
    assert prep['params']['/**']['ros__parameters']['msg_drop_seed'] == 7

    fixed = {'fixed': {'overrides': {'*': {'msg_drop_prob': 0.5, 'msg_drop_seed': 99}}}}
    exp = rb.load_experiment(experiment(setup, methods=fixed, seeds=[2]))
    prep = rb.prepare_run(exp, rb.expand_runs(exp)[0], str(setup / 'runs' / 'test'))
    assert prep['params']['/**']['ros__parameters']['msg_drop_seed'] == 99   # experiment's choice kept


def test_no_message_loss_leaves_params_alone(setup):
    exp = rb.load_experiment(experiment(setup, seeds=[3]))
    prep = rb.prepare_run(exp, rb.expand_runs(exp)[0], str(setup / 'runs' / 'test'))
    assert 'msg_drop_seed' not in prep['params'].get('/**', {}).get('ros__parameters', {})
    assert not rb.message_loss_on({'/**': {'ros__parameters': {'msg_drop_prob': 0.0, 'disconnect_robot': 'robot2'}}})


# --- whole runs with fake processes ------------------------------------------

def test_normal_run_and_resume(setup, capsys):
    path = experiment(setup, methods={'ours': {'overrides': {'frontier_selection': {'distance_weight': 1.0}}}})
    assert rb.main([path]) == 0
    m = meta(setup)
    assert m['status'] == 'finished' and m['valid'] and m['leftover_processes_killed'] == 0
    d = run_dir(setup)
    assert (d / 'sim.log').read_text().count('Managed nodes are active') == 6      # 3 managers per robot
    assert m['t_sim_ready_wall_s'] >= 1.0       # waited for the navigation managers, not the zone managers
    assert f"params_file:={d / 'explore_params.yaml'}" in (d / 'explore_robot1.log').read_text()
    params = yaml.safe_load((d / 'explore_params.yaml').read_text())
    assert params['$(var namespace)/frontier_selection']['ros__parameters']['distance_weight'] == 1.0
    assert len(m['start_poses']) == 2 and m['domain_id'] == 60
    rows = list(csv.DictReader(open(setup / 'runs' / 'test' / 'runs.csv')))
    assert rows[0]['status'] == 'finished' and rows[0]['valid'] == 'True' and rows[0]['goals_aborted'] == '2'
    assert leftovers() == []
    capsys.readouterr()
    assert rb.main([path]) == 0                                                  # resume: skipped
    assert 'already, skipped' in capsys.readouterr().out


def test_no_home_hits_cap(setup, monkeypatch):
    monkeypatch.setenv('FAKE_HOME', '1e9')
    assert rb.main([experiment(setup)]) == 0
    assert meta(setup)['status'] == 'finished_no_home'


def test_timeout(setup, monkeypatch):
    monkeypatch.setenv('FAKE_FINISH', '1e9')
    assert rb.main([experiment(setup, timeout_s=30)]) == 0
    m = meta(setup)
    assert m['status'] == 'timeout' and not m['valid']


def test_crash_and_rerun_failed(setup, monkeypatch, capsys):
    monkeypatch.setenv('FAKE_EXPLORE_MODE', 'crash')
    monkeypatch.setenv('FAKE_FINISH', '1e9')
    path = experiment(setup)
    assert rb.main([path]) == 0
    m = meta(setup)
    assert m['status'] == 'crashed' and set(m['dead_processes']) == {'explore_robot1', 'explore_robot2'}
    assert not os.path.exists(str(run_dir(setup)) + '.attempt1')   # crashed during exploration: no retry
    assert leftovers() == []
    capsys.readouterr()
    rb.main([path])
    assert 'skipped' in capsys.readouterr().out                                  # failed runs kept by default
    monkeypatch.setenv('FAKE_EXPLORE_MODE', 'ok')
    monkeypatch.setenv('FAKE_FINISH', '20')
    assert rb.main([path, '--rerun-failed']) == 0
    assert meta(setup)['status'] == 'finished'
    assert os.path.isdir(str(run_dir(setup)) + '.attempt1')                      # old attempt kept
    rows = list(csv.DictReader(open(setup / 'runs' / 'test' / 'runs.csv')))
    assert [r['status'] for r in rows] == ['finished']                           # ... but not in runs.csv


def test_stalled_clock(setup, monkeypatch):
    monkeypatch.setenv('FAKE_FREEZE', '5')
    monkeypatch.setenv('FAKE_FINISH', '1e9')
    assert rb.main([experiment(setup)]) == 0
    assert meta(setup)['status'] == 'stalled'


def test_stuck_child_process_is_killed(setup, monkeypatch):
    monkeypatch.setenv('FAKE_SIM_MODE', 'child')            # a child that ignores SIGINT, like a hung server
    assert rb.main([experiment(setup)]) == 0
    assert meta(setup)['status'] == 'finished'
    assert leftovers() == []


def test_startup_fails_if_one_robots_nav2_never_comes_up(setup, monkeypatch):
    monkeypatch.setenv('FAKE_SIM_MODE', 'nonav')
    assert rb.main([experiment(setup, startup_timeout_s=4)]) == 0
    m = meta(setup)
    assert m['status'] == 'startup_failed' and m['detail'].endswith('robot2') and not m['valid']
    assert not (run_dir(setup) / 'logger.log').exists()           # logger never started
    assert leftovers() == []


def test_robots_not_ready_with_nav2_colour_codes(tmp_path):
    # The exact lines from a real sim.log (cat -A showed ^[[34m^[[1m ... ^[[0m^[[0m).
    log = tmp_path / 'sim.log'
    log.write_bytes(
        b'[component_container_isolated-14] [INFO] [1791217616.448176930] [robot2.lifecycle_manager_navigation]: '
        b'\x1b[34m\x1b[1mManaged nodes are active\x1b[0m\x1b[0m\n'
        b'[component_container_isolated-7] [INFO] [1791217616.449554252] [robot1.lifecycle_manager_navigation]: '
        b'\x1b[34m\x1b[1mManaged nodes are active\x1b[0m\x1b[0m\n')
    assert rb.robots_not_ready(str(log), ['robot1', 'robot2'], rb.DEFAULTS['ready_pattern']) == []


def test_robots_not_ready(tmp_path):
    log = tmp_path / 'sim.log'
    pat = rb.DEFAULTS['ready_pattern']
    log.write_text('[robot1.lifecycle_manager_keepout_zone]: Managed nodes are active\n'
                   '[robot1.lifecycle_manager_navigation]: Managed nodes are active\n'
                   '[robot12.lifecycle_manager_speed_zone]: Managed nodes are active\n')
    assert rb.robots_not_ready(str(log), ['robot1', 'robot2', 'robot12'], pat) == ['robot2', 'robot12']
    assert rb.robots_not_ready(str(tmp_path / 'missing.log'), ['robot1'], pat) == ['robot1']


def test_low_rtf_is_flagged(setup, monkeypatch):
    monkeypatch.setenv('FAKE_RTF', '0.5')
    assert rb.main([experiment(setup)]) == 0
    m = meta(setup)
    assert m['status'] == 'finished' and not m['valid'] and 'rtf_min 0.5 < 0.8' in m['invalid_reasons']


def test_ctrl_c_stops_cleanly(setup, monkeypatch):
    monkeypatch.setenv('FAKE_FINISH', '1e9')
    timer = threading.Timer(2.5, lambda: os.kill(os.getpid(), signal.SIGINT))
    timer.start()
    assert rb.main([experiment(setup)]) == 130
    m = meta(setup)
    assert m['status'] == 'interrupted' and (run_dir(setup) / 'summary.json').is_file()   # logger wrote its results
    assert leftovers() == []


def test_methods_replace_the_default(setup):
    exp = rb.load_experiment(experiment(setup, methods={'base': {}}))
    assert list(exp['methods']) == ['base']
    exp = rb.load_experiment(experiment(setup, methods=['a', 'b']))
    assert exp['methods'] == {'a': {}, 'b': {}}


def test_dry_run(setup, capsys):
    assert rb.main([experiment(setup, seeds=[3, 4]), '--dry-run']) == 0
    out = capsys.readouterr().out
    assert 'two_rooms__ours__r2__s03' in out and "{name: 'robot1'" in out
    assert not run_dir(setup, seed=3).exists()


# --- Zenoh router and chain guard --------------------------------------------

def routers():
    return [p for p in psutil.process_iter(['cmdline'])
            if 'fake_router.py' in ' '.join(p.info['cmdline'] or []) and str(PORT) in ' '.join(p.info['cmdline'])]


def test_fresh_router_per_run_replaces_a_running_one(setup):
    old = subprocess.Popen([sys.executable, f'{FAKES}/fake_router.py', str(PORT)])   # "started by hand"
    assert rb._wait_for(lambda: rb.port_open(PORT), 5.0)
    assert rb.main([experiment(setup)]) == 0
    m = meta(setup)
    assert m['status'] == 'finished' and m['router_stopped_before_run'] == 1
    assert old.poll() is not None                                          # the hand-started router was stopped
    assert 'listening' in (run_dir(setup) / 'zenoh_router.log').read_text()
    assert m['router_rss_mb'] > 0 and 'router' in m['exit_codes']
    assert routers() == [] and not rb.port_open(PORT)                       # stopped after the run
    assert leftovers() == []


def test_external_router_must_be_listening(setup):
    assert rb.main([experiment(setup, router='external', startup_retries=0)]) == 0
    m = meta(setup)
    assert m['status'] == 'startup_failed' and 'no Zenoh router' in m['detail']


def test_startup_failure_is_retried_once(setup, monkeypatch, capsys):
    monkeypatch.setenv('FAKE_SIM_FAIL_ONCE', str(setup / 'failed_once'))
    assert rb.main([experiment(setup, startup_timeout_s=4)]) == 0
    assert 'retrying (no data affected)' in capsys.readouterr().out
    assert meta(setup)['status'] == 'finished'
    first = json.loads(open(str(run_dir(setup)) + '.attempt1/run_meta.json').read())
    assert first['status'] == 'startup_failed'
    rows = list(csv.DictReader(open(setup / 'runs' / 'test' / 'runs.csv')))
    assert [r['status'] for r in rows] == ['finished']
    assert leftovers() == []


def test_two_failures_in_a_row_stop_the_chain(setup, capsys):
    path = experiment(setup, router='external', seeds=[1, 2, 3])          # no router listening: every start fails
    assert rb.main([path]) == 3
    out = capsys.readouterr().out
    assert out.count('retrying') == 2 and 'CHAIN STOPPED' in out
    assert meta(setup, seed=2)['status'] == 'startup_failed'
    assert not run_dir(setup, seed=3).exists()                               # third run never started
    stop = setup / 'runs' / rb.STOP_FILE
    assert stop.is_file() and '2 runs in a row' in stop.read_text()
    assert rb.main([experiment(setup)]) == 3                                 # queued batches refuse to start
    assert 'not started' in capsys.readouterr().out
    stop.unlink()
    assert rb.main([experiment(setup)]) == 0                                 # after deleting the file: runs


def test_one_failure_does_not_stop_the_chain(setup, monkeypatch):
    monkeypatch.setenv('FAKE_EXPLORE_MODE', 'crash')                          # crashes during exploration
    monkeypatch.setenv('FAKE_FINISH', '1e9')
    assert rb.main([experiment(setup, max_consecutive_failures=3, seeds=[1, 2])]) == 0
    assert meta(setup, seed=2)['status'] == 'crashed'
    assert not (setup / 'runs' / rb.STOP_FILE).exists()


def test_leftovers_are_killed_before_a_run(setup, capsys):
    stray = subprocess.Popen([sys.executable, f'{FAKES}/fake_sim.py', "{name: 'ghost'}"])
    time.sleep(0.5)
    assert rb.main([experiment(setup)]) == 0
    assert 'leftover process(es)' in capsys.readouterr().out
    assert stray.poll() is not None and meta(setup)['status'] == 'finished'


def test_low_memory_stops_the_chain(setup):
    assert rb.main([experiment(setup, min_free_mem_gb=1e6)]) == 3
    assert not run_dir(setup).exists()
    assert 'memory available' in (setup / 'runs' / rb.STOP_FILE).read_text()


# --- robot failure -------------------------------------------------------------

def test_parse_failure():
    names = ['robot1', 'robot2', 'robot3']
    assert rb.parse_failure(None, names, 'm') is None
    assert rb.parse_failure({'robot': 'robot2', 'after_s': 120}, names, 'm') == {'robot': 'robot2', 'after_s': 120.0}
    for bad in ({'robot': 'robot9', 'after_s': 1}, {'robot': 'robot2'}, {'robot': 'robot2', 'after_s': -1},
                {'robot': 'robot2', 'after_s': 1, 'at': 3}, 'robot2'):
        with pytest.raises(ValueError):
            rb.parse_failure(bad, names, 'm')
    with pytest.raises(ValueError, match='at least 2'):
        rb.parse_failure({'robot': 'robot1', 'after_s': 1}, ['robot1'], 'm')


def test_failure_due():
    f = {'robot': 'robot2', 'after_s': 120.0}
    assert not rb.failure_due(f, None)
    assert not rb.failure_due(f, {'t': 500.0, 't0': None})          # no robot has moved yet
    assert not rb.failure_due(f, {'t': 500.0})                      # logger without t0: never
    assert not rb.failure_due(f, {'t': 159.9, 't0': 40.0})
    assert rb.failure_due(f, {'t': 160.0, 't0': 40.0})
    assert not rb.failure_due(None, {'t': 160.0, 't0': 40.0})


def test_monitor_drop():
    m = rb.Monitor(['r1', 'r2'], timeout_s=100, home_cap_s=20, stall_timeout_s=5)
    m.step({'t': 10, 'all_finished': False, 'home': []}, 0.0, [])
    m.drop('r2')
    assert m.step({'t': 30, 'all_finished': True, 'home': ['r1']}, 1.0, []) == 'finished'


def test_failure_config_checked_before_running(setup):
    exp = rb.load_experiment(experiment(setup, methods={'f': {'failure': {'robot': 'robot5', 'after_s': 1}}}))
    with pytest.raises(ValueError, match='robot5'):
        rb.prepare_run(exp, rb.expand_runs(exp)[0], str(setup / 'runs' / 'test'))


def test_robot_failure_run(setup, monkeypatch):
    monkeypatch.setenv('FAKE_SPEED', '0.5')        # 5 sim s per wall s
    monkeypatch.setenv('FAKE_NEVER_HOME', 'robot2')  # the failed robot never gets home ...
    path = experiment(setup, methods={'fail': {'failure': {'robot': 'robot2', 'after_s': 8}}}, home_cap_s=1000)
    assert rb.main([path]) == 0
    m = meta(setup, method='fail')
    assert m['status'] == 'finished' and m['valid']  # ... and the run does not wait for it (no home cap)
    f = m['failure']
    assert f['injected'] and f['robot'] == 'robot2' and f['after_s'] == 8.0
    assert 8.0 <= f['t_rel'] < 14.0 and not f['robot_already_finished'] and f['explore_was_alive']
    assert f['cancel_nav_rc'] == 0
    assert m['exit_codes']['explore_robot2'] == -signal.SIGKILL      # crashed: no clean shutdown
    assert m['exit_codes']['explore_robot1'] == 0                    # the other robot stopped normally
    assert 'dead_processes' not in m
    log = (run_dir(setup, method='fail') / 'failure_cancel_nav.log').read_text()
    assert '/robot2/navigate_to_pose/_action/cancel_goal' in log and "'{}'" in log
    assert leftovers() == []


def test_failure_after_the_run_ended_is_not_injected(setup, monkeypatch):
    path = experiment(setup, methods={'fail': {'failure': {'robot': 'robot2', 'after_s': 1e6}}})
    assert rb.main([path]) == 0
    m = meta(setup, method='fail')
    assert m['status'] == 'finished' and m['failure'] == {'robot': 'robot2', 'after_s': 1e6, 'injected': False}
    assert not (run_dir(setup, method='fail') / 'failure_cancel_nav.log').exists()


def test_other_robot_crash_still_counts_after_a_failure(setup, monkeypatch):
    monkeypatch.setenv('FAKE_SPEED', '0.5')
    monkeypatch.setenv('FAKE_FINISH', '1e9')
    monkeypatch.setenv('FAKE_EXPLORE_MODE', 'crash')   # both explore launches exit after 1 s wall
    path = experiment(setup, methods={'fail': {'failure': {'robot': 'robot2', 'after_s': 100}}})
    assert rb.main([path]) == 0
    m = meta(setup, method='fail')
    assert m['status'] == 'crashed' and 'explore_robot1' in m['dead_processes']
    assert not m['failure']['injected']


def test_dry_run_shows_failure(setup, capsys):
    path = experiment(setup, methods={'fail': {'failure': {'robot': 'robot2', 'after_s': 120}}})
    assert rb.main([path, '--dry-run']) == 0
    assert 'failure (fail): robot2 crashes at t0 + 120 s' in capsys.readouterr().out
