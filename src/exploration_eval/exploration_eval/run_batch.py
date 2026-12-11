"""run_batch: run a batch of exploration experiments unattended.

  ros2 run exploration_eval run_batch <experiment.yaml | name> [--dry-run] [--rerun-failed]

One run = simulation (headless, no RViz) -> wait for Nav2 -> metrics logger ->
all robots' exploration at the same moment -> watch the logger's status ->
stop (logger, exploration, simulation) -> run_meta.json + one line in runs.csv.

Each run gets its own ROS_DOMAIN_ID and GZ_PARTITION, its own ROS log folder,
and the console output of every launch in its folder. Finished runs are
skipped when the batch is started again (resume). Ctrl+C stops the current
run cleanly and ends the batch.

Zenoh router (router: restart, the default): run_batch owns the router. Before
each run it stops every running rmw_zenohd (also one started by hand) and
starts a fresh one; after the run it stops it. Its output goes to
zenoh_router.log in the run folder. With router: external, run_batch only
checks that a router is listening.

Robot failure (Q6): a method with
    failure: {robot: robot2, after_s: 120}
crashes that robot's exploration at sim time t0 + after_s (t0 = first robot
motion, as in the metrics): its exploration launch (detection, selection,
auction, goal sender) is killed with SIGKILL, so it sends no last message (no
claim release, no final heartbeat), then its current Nav2 goal is cancelled so
the robot stops where it is and stays there as an obstacle. Its simulation,
SLAM and Nav2 keep running (a crash of the coordination layer, assumption A3).
The peers must notice through the missing heartbeats. The run then waits only
for the other robots (finished = all others finished and home). run_meta.json
gets a 'failure' entry (injected or not, sim times, whether the robot had
already finished).

Chain guard:
  - a run that fails before exploration started (startup_failed, logger_failed,
    crashed during start-up) is retried once right away (startup_retries);
    it produced no data, so a retry biases nothing. The failed attempt is kept
    as <run>.attempt1;
  - before each run, leftover ROS/Gazebo processes from earlier runs are killed;
    if some survive, the chain stops;
  - before each run, the chain stops if available memory < min_free_mem_gb;
  - after max_consecutive_failures runs in a row end in crashed / stalled /
    startup_failed / logger_failed (after retries), the chain stops.
  A stop writes <out_root>/CHAIN_STOPPED (with the reason). While that file
  exists, run_batch refuses to start, so batches queued behind this one stop
  too. Check the PC, then delete the file.
"""

from __future__ import annotations

import argparse
import copy
import csv
import datetime
import itertools
import json
import math
import os
import re
import signal
import socket
import subprocess
import sys
import time
from dataclasses import dataclass, field

import numpy as np
import yaml

from . import gt_io
from .ground_truth import dilate_disk

DEFAULTS = {
    'name': 'batch',
    'out_root': '~/exploration_runs',
    'worlds': [],
    'robots': [2],
    'seeds': [1],
    'methods': {'ours': {}},
    'timeout_s': 1200.0,          # sim s from exploration start
    'home_cap_s': 180.0,          # sim s after all finished, waiting for home
    'startup_timeout_s': 300.0,   # wall s for the simulation (Nav2 of every robot active)
    'logger_timeout_s': 90.0,     # wall s for the logger to track every robot
    'stall_timeout_s': 60.0,      # wall s without sim time advancing
    'settle_s': 3.0,              # wall s between logger ready and exploration start
    'domain_id_base': 60,         # run k uses ROS_DOMAIN_ID = base + k % 40
    # Line each robot's Nav2 navigation manager prints when it is up ({robot} = robot name).
    # Must name the navigation manager: the keepout/speed-zone managers print the same message earlier.
    'ready_pattern': '{robot}.lifecycle_manager_navigation]: Managed nodes are active',
    'min_rtf': 0.8,               # runs below this real-time factor are flagged invalid
    'robot_prefix': 'robot',
    # Zenoh router: 'restart' = a fresh router per run, owned by run_batch; 'external' = use a running one
    'router': 'restart',
    'router_port': 7447,
    'router_timeout_s': 30.0,             # wall s for a router to start listening / an old one to go away
    'router_process': 'rmw_zenohd',       # processes whose command line contains this are routers
    # chain guard
    'startup_retries': 1,                 # retries of a run that failed before exploration started
    'max_consecutive_failures': 2,        # stop the chain after this many failed runs in a row
    'min_free_mem_gb': 6.0,               # stop the chain if less memory is available before a run
    'leftover_pattern': (r'gz sim|ruby.*gz|component_container|nav2_|slam_toolbox|parameter_bridge|ros_gz|'
                         r'frontier_(detection|selection|auction|goal_sender)|metrics_logger|'
                         r'robot_state_publisher|static_transform_publisher'),
    'commands': {
        'router': ['ros2', 'run', 'rmw_zenoh_cpp', 'rmw_zenohd'],
        'sim': ['ros2', 'launch', 'diffrobot_decentralized', 'multi_diffrobot_simulation.launch.py',
                'world:={world_path}', 'robots:={robots}', 'headless:=True', 'use_rviz:=False'],
        'logger': ['ros2', 'launch', 'exploration_eval', 'metrics_logger.launch.py',
                   'world:={world_key}', 'pose_source:=gz', 'out_dir:={run_dir}'],
        'explore': ['ros2', 'launch', 'multi_diffrobot_exploration', 'explore.launch.py',
                    'namespace:={robot}', 'params_file:={params_file}'],
        # robot failure: cancel every goal of the failed robot's Nav2 (empty request = cancel all)
        'cancel_nav': ['ros2', 'service', 'call', '/{robot}/navigate_to_pose/_action/cancel_goal',
                       'action_msgs/srv/CancelGoal', '{{}}'],
    },
    'explore_package': 'multi_diffrobot_exploration',
}

DONE = ('finished', 'finished_no_home', 'timeout')   # completed runs (skipped on resume)
FAILED = ('crashed', 'stalled', 'startup_failed', 'logger_failed')   # count towards the chain guard
STOP_FILE = 'CHAIN_STOPPED'


# ---------------------------------------------------------------------------
# Experiment file
# ---------------------------------------------------------------------------

def _deep_update(base: dict, upd: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (upd or {}).items():
        out[k] = _deep_update(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def resolve_experiment(arg: str) -> str:
    if os.path.isfile(arg):
        return arg
    try:
        from ament_index_python.packages import get_package_share_directory
        cand = os.path.join(get_package_share_directory('exploration_eval'), 'experiments', arg + '.yaml')
        if os.path.isfile(cand):
            return cand
    except Exception:
        pass
    raise FileNotFoundError(f"experiment '{arg}' is neither a file nor an installed experiment name")


def load_experiment(path: str) -> dict:
    with open(path) as f:
        user = yaml.safe_load(f) or {}
    exp = _deep_update(DEFAULTS, user)
    if 'methods' in user:                       # the file's methods replace the default, not added to it
        exp['methods'] = copy.deepcopy(user['methods'])
    if not exp['worlds']:
        raise ValueError("experiment needs at least one entry in 'worlds'")
    if isinstance(exp['methods'], list):
        exp['methods'] = {m: {} for m in exp['methods']}
    exp['out_root'] = os.path.expanduser(exp['out_root'])
    return exp


@dataclass
class RunSpec:
    run_id: str
    index: int
    world: str
    method: str
    n_robots: int
    seed: int


def expand_runs(exp: dict) -> list:
    runs = []
    for i, (world, method, n, seed) in enumerate(itertools.product(
            exp['worlds'], list(exp['methods']), exp['robots'], exp['seeds'])):
        runs.append(RunSpec(f'{world}__{method}__r{n}__s{seed:02d}', i, world, method, int(n), int(seed)))
    return runs


# ---------------------------------------------------------------------------
# Start poses
# ---------------------------------------------------------------------------

def sample_start_poses(layers: dict, start_area: dict, n: int, seed: int) -> list:
    """n poses (x, y, yaw) in the start area: on navigable cells with at least
    `clearance` m to any obstacle, pairwise >= `spacing` m apart, random yaw.
    Deterministic for a given seed."""
    g = layers['grid']
    clearance = float(start_area.get('clearance', 0.4))
    spacing = float(start_area.get('spacing', 1.0))
    ok = layers['navigable'] & ~dilate_disk(layers['occupied'], clearance / g.res)
    xs, ys = g.xs(), g.ys()
    inside = np.zeros_like(ok)
    for xmin, xmax, ymin, ymax in start_area['rects']:
        cx = (xs >= xmin) & (xs <= xmax)
        cy = (ys >= ymin) & (ys <= ymax)
        inside |= np.outer(cy, cx)
    rr, cc = np.nonzero(ok & inside)
    if rr.size == 0:
        raise ValueError("start area has no free cell with the required clearance")
    rng = np.random.default_rng(seed)
    for _attempt in range(200):
        poses = []
        for i in rng.permutation(rr.size):
            x, y = float(g.x0 + cc[i] * g.res), float(g.y0 + rr[i] * g.res)
            if all(math.hypot(x - px, y - py) >= spacing for px, py, _ in poses):
                poses.append((round(x, 3), round(y, 3), round(float(rng.uniform(-math.pi, math.pi)), 3)))
                if len(poses) == n:
                    return poses
    raise ValueError(f"cannot place {n} robots {spacing} m apart in the start area")


def robots_arg(names: list, poses: list) -> str:
    """The 'robots' launch argument of multi_diffrobot_simulation."""
    return ';'.join(f"{{name: '{n}', pose: {{x: {x}, y: {y}, z: 0.0, roll: 0.0, pitch: 0.0, yaw: {yaw}}}}}"
                    for n, (x, y, yaw) in zip(names, poses))


# ---------------------------------------------------------------------------
# Exploration parameters
# ---------------------------------------------------------------------------

def merge_overrides(params: dict, overrides: dict) -> dict:
    """overrides: {node_name | '*': {param: value}} -> explore_params.yaml layout
    ('*' -> '/**', node -> '$(var namespace)/node')."""
    out = copy.deepcopy(params)
    for node, values in (overrides or {}).items():
        key = '/**' if node in ('*', '/**') else f'$(var namespace)/{node}'
        sec = out.setdefault(key, {}).setdefault('ros__parameters', {})
        sec.update(values)
    return out


LOSS_SECTION = '/**'


def message_loss_on(params: dict) -> bool:
    """True if any section turns simulated message loss on (msg_drop_prob > 0
    or a disconnection window)."""
    for sec in params.values():
        p = (sec or {}).get('ros__parameters', {}) or {}
        if float(p.get('msg_drop_prob', 0) or 0) > 0:
            return True
        if p.get('disconnect_robot') and float(p.get('disconnect_duration_s', 0) or 0) > 0:
            return True
    return False


def apply_loss_seed(params: dict, overrides: dict, seed: int) -> dict:
    """With message loss on, every run drops different (but repeatable)
    messages: msg_drop_seed = the run's seed, unless the experiment sets it."""
    if not message_loss_on(params):
        return params
    for node in ('*', '/**'):
        if 'msg_drop_seed' in ((overrides or {}).get(node) or {}):
            return params
    params.setdefault(LOSS_SECTION, {}).setdefault('ros__parameters', {})['msg_drop_seed'] = int(seed)
    return params


def explore_share(workspace: str | None, package: str) -> str:
    if workspace:
        for cand in (os.path.join(workspace, 'install', 'share', package),
                     os.path.join(workspace, 'install', package, 'share', package)):
            if os.path.isdir(cand):
                return cand
        raise FileNotFoundError(f"{package} not installed in workspace {workspace}")
    from ament_index_python.packages import get_package_share_directory
    return get_package_share_directory(package)


# ---------------------------------------------------------------------------
# Processes
# ---------------------------------------------------------------------------

class Proc:
    """A launched command in its own process group, output to a log file."""

    def __init__(self, name: str, cmd: list, env: dict, log_path: str, setup_bash: str | None):
        self.name = name
        argv = ['bash', '-c', 'source "$0" >/dev/null && exec "$@"', setup_bash, *cmd] if setup_bash else cmd
        self.log = open(log_path, 'wb')
        self.p = subprocess.Popen(argv, env=env, stdout=self.log, stderr=subprocess.STDOUT,
                                  start_new_session=True)

    def alive(self) -> bool:
        return self.p.poll() is None

    def stop(self, timeout: float) -> int | None:
        """SIGINT to the launch process (it shuts its nodes down), then
        SIGTERM / SIGKILL to the whole group if needed."""
        if self.alive():
            self._signal(signal.SIGINT, group=False)
            if not self._wait(timeout):
                self._signal(signal.SIGTERM, group=True)
                if not self._wait(5.0):
                    self._signal(signal.SIGKILL, group=True)
                    self._wait(5.0)
        try:                                     # stragglers left in the group
            os.killpg(self.p.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        self.log.close()
        return self.p.returncode

    def _signal(self, sig, group: bool):
        try:
            os.killpg(self.p.pid, sig) if group else self.p.send_signal(sig)
        except (ProcessLookupError, PermissionError):
            pass

    def _wait(self, timeout: float) -> bool:
        try:
            self.p.wait(timeout=timeout)
            return True
        except subprocess.TimeoutExpired:
            return False


def kill_run_leftovers(run_tag: str) -> int:
    """Kill every process started for this run (marked by an environment
    variable), e.g. a Gazebo server that escaped its process group."""
    try:
        import psutil
    except ImportError:
        return 0
    killed = 0
    for p in psutil.process_iter(['pid']):
        try:
            if p.environ().get('EXPLORATION_EVAL_RUN') == run_tag and p.pid != os.getpid():
                p.kill()
                killed += 1
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            continue
    return killed


def _matching_processes(pattern: str) -> list:
    """Processes (not this one or its parents) whose command line matches the regex."""
    import psutil
    rx = re.compile(pattern)
    me = psutil.Process()
    skip = {me.pid} | {p.pid for p in me.parents()}
    out = []
    for p in psutil.process_iter(['pid', 'cmdline']):
        try:
            cmd = ' '.join(p.info['cmdline'] or [])
            if p.pid not in skip and cmd and rx.search(cmd):
                out.append(p)
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            continue
    return out


def _kill_and_wait(procs: list, timeout: float) -> list:
    """SIGTERM, then SIGKILL after `timeout`; returns the processes still alive."""
    import psutil
    for p in procs:
        try:
            p.terminate()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    _, alive = psutil.wait_procs(procs, timeout=timeout)
    for p in alive:
        try:
            p.kill()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    _, alive = psutil.wait_procs(alive, timeout=5.0)
    return alive


def _describe(procs: list) -> str:
    names = []
    for p in procs:
        try:
            names.append(os.path.basename((p.cmdline() or [p.name()])[0]))
        except Exception:
            names.append(str(p.pid))
    return ', '.join(sorted(set(names)))


def _safe_cmdline(p) -> list:
    try:
        return p.cmdline()
    except Exception:
        return []


def clean_leftovers(exp: dict, log=print) -> list:
    """Kill leftover ROS/Gazebo processes of earlier runs (never the Zenoh router).
    Returns the processes that survived (empty list = clean)."""
    found = [p for p in _matching_processes(exp['leftover_pattern'])
             if exp['router_process'] not in ' '.join(_safe_cmdline(p))]
    if not found:
        return []
    log(f"  guard: {len(found)} leftover process(es) from earlier runs ({_describe(found)}); killing them")
    return _kill_and_wait(found, 10.0)


def available_mem_gb() -> float | None:
    try:
        import psutil
        return psutil.virtual_memory().available / 2**30
    except ImportError:
        return None


def port_open(port: int) -> bool:
    try:
        with socket.create_connection(('127.0.0.1', port), timeout=1.0):
            return True
    except OSError:
        return False


def _wait_for(cond, timeout: float, step: float = 0.2) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if cond():
            return True
        time.sleep(step)
    return cond()


def stop_routers(exp: dict) -> int:
    """Stop every running Zenoh router and wait until its port is free. Returns how many were found."""
    found = _matching_processes(re.escape(exp['router_process']))
    if found:
        alive = _kill_and_wait(found, 5.0)
        if alive:
            raise RuntimeError(f"startup_failed: old Zenoh router(s) did not stop ({_describe(alive)})")
    if not _wait_for(lambda: not port_open(exp['router_port']), exp['router_timeout_s']):
        raise RuntimeError(f"startup_failed: port {exp['router_port']} still busy after stopping the router")
    return len(found)


def router_rss_mb(exp: dict) -> float | None:
    try:
        return round(sum(p.memory_info().rss for p in _matching_processes(re.escape(exp['router_process'])))
                     / 2**20, 1)
    except Exception:
        return None


def stop_chain(exp: dict, reason: str) -> int:
    path = os.path.join(exp['out_root'], STOP_FILE)
    os.makedirs(exp['out_root'], exist_ok=True)
    with open(path, 'w') as f:
        f.write(f"{datetime.datetime.now().isoformat(timespec='seconds')}  batch '{exp['name']}'\n{reason}\n")
    print(f"CHAIN STOPPED: {reason}", flush=True)
    print(f"  Check the PC (leftover processes, free -h), then delete {path} to allow new batches.", flush=True)
    return 3


# ---------------------------------------------------------------------------
# Watching a run
# ---------------------------------------------------------------------------

@dataclass
class Monitor:
    """Decides when a run is over, from the logger's status (sim time) and
    whether the processes are alive. step() returns None or the end reason."""
    expected: list
    timeout_s: float
    home_cap_s: float
    stall_timeout_s: float
    t_start: float | None = None          # sim time at exploration start
    t_all_finished: float | None = None
    last_t: float | None = None
    last_advance_wall: float | None = None
    notes: list = field(default_factory=list)

    def drop(self, robot: str):
        """A failed robot: the run no longer waits for it to get home."""
        self.expected = [n for n in self.expected if n != robot]

    def step(self, status: dict | None, wall: float, dead: list) -> str | None:
        if dead:
            return 'crashed'
        if self.last_advance_wall is None:
            self.last_advance_wall = wall
        if status is None or status.get('t') is None:
            return 'stalled' if wall - self.last_advance_wall > self.stall_timeout_s else None
        t = float(status['t'])
        if self.last_t is None or t > self.last_t:
            self.last_t, self.last_advance_wall = t, wall
        elif wall - self.last_advance_wall > self.stall_timeout_s:
            return 'stalled'
        if self.t_start is None:
            self.t_start = t
        home = set(status.get('home', []))
        if status.get('all_finished'):
            if set(self.expected) <= home:
                return 'finished'
            if self.t_all_finished is None:
                self.t_all_finished = t
            elif t - self.t_all_finished >= self.home_cap_s:
                return 'finished_no_home'
        if t - self.t_start >= self.timeout_s:
            return 'timeout'
        return None


def read_json(path: str) -> dict | None:
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


ANSI_ESCAPE = re.compile(r'\x1b\[[0-9;]*[A-Za-z]')


def robots_not_ready(path: str, names: list, pattern: str) -> list:
    """Robots whose ready line (pattern with {robot} filled in) is not in the log yet.
    Colour codes are removed first: Nav2 puts them inside the message text
    ('...navigation]: \\x1b[34m\\x1b[1mManaged nodes are active\\x1b[0m')."""
    try:
        with open(path, 'rb') as f:
            text = ANSI_ESCAPE.sub('', f.read().decode('utf-8', 'replace'))
    except OSError:
        return list(names)
    return [n for n in names if pattern.format(robot=n) not in text]


def git_info(path: str) -> dict:
    def run(*args):
        try:
            return subprocess.run(['git', '-C', path, *args], capture_output=True, text=True,
                                  timeout=10).stdout.strip()
        except Exception:
            return ''
    commit = run('rev-parse', 'HEAD')
    if not commit:
        return {'path': path, 'git': None}
    dirty = [ln for ln in run('status', '--porcelain', '--untracked-files=no').splitlines() if ln]
    return {'path': path, 'commit': commit, 'branch': run('rev-parse', '--abbrev-ref', 'HEAD'),
            'uncommitted_changes': dirty}


# ---------------------------------------------------------------------------
# One run
# ---------------------------------------------------------------------------

class Interrupted(Exception):
    pass


def _fill(cmd: list, values: dict) -> list:
    return [c.format(**values) for c in cmd]


def prepare_run(exp: dict, spec: RunSpec, batch_dir: str) -> dict:
    """Everything a run needs, without starting anything (used by --dry-run)."""
    from .sdf_to_gt import resolve_config, resolve_world
    with open(resolve_config(spec.world)) as f:
        wcfg = yaml.safe_load(f)
    if 'start_area' not in wcfg:
        raise ValueError(f"world '{spec.world}' has no start_area in its world.yaml")
    layers = gt_io.load_layers(os.path.join(gt_io.resolve_gt_dir(spec.world), 'gt_layers.npz'))
    names = [f"{exp['robot_prefix']}{i + 1}" for i in range(spec.n_robots)]
    poses = sample_start_poses(layers, wcfg['start_area'], spec.n_robots, spec.seed)
    method = exp['methods'][spec.method] or {}
    workspace = method.get('workspace')
    workspace = os.path.expanduser(workspace) if workspace else None
    run_dir = os.path.join(batch_dir, spec.run_id)
    share = explore_share(workspace, exp['explore_package'])
    with open(os.path.join(share, 'config', 'explore_params.yaml')) as f:
        base_params = yaml.safe_load(f)
    overrides = method.get('overrides') or {}
    launch_text = open(os.path.join(share, 'launch', 'explore.launch.py')).read()
    supports_params_file = "'params_file'" in launch_text or '"params_file"' in launch_text
    if overrides and not supports_params_file:
        raise ValueError(f"method '{spec.method}' has overrides, but {share}/launch/explore.launch.py "
                         f"has no params_file argument")
    failure = parse_failure(method.get('failure'), names, spec.method)
    explore_cmd = exp['commands']['explore']
    if not supports_params_file:
        explore_cmd = [c for c in explore_cmd if '{params_file}' not in c]
    values = {'world_key': spec.world, 'world_path': resolve_world(None, wcfg), 'run_dir': run_dir,
              'robots': robots_arg(names, poses), 'robot_list': ','.join(names),
              'params_file': os.path.join(run_dir, 'explore_params.yaml')}
    return {
        'run_dir': run_dir, 'names': names, 'poses': poses, 'workspace': workspace,
        'setup_bash': os.path.join(workspace, 'install', 'setup.bash') if workspace else None,
        'params': apply_loss_seed(merge_overrides(base_params, overrides), overrides, spec.seed),
        'overrides': overrides,
        'cmd_sim': _fill(exp['commands']['sim'], values),
        'cmd_logger': _fill(exp['commands']['logger'], values),
        'cmd_explore': {n: _fill(explore_cmd, dict(values, robot=n)) for n in names},
        'failure': failure,
        'cmd_cancel_nav': _fill(exp['commands']['cancel_nav'], dict(values, robot=failure['robot']))
        if failure else None,
        'domain_id': exp['domain_id_base'] + spec.index % 40,
        'partition': f"eval_{exp['name']}_{spec.index}",
    }


def parse_failure(cfg, names: list, method: str) -> dict | None:
    """A method's 'failure' entry -> {'robot', 'after_s'}, or None."""
    if not cfg:
        return None
    if not isinstance(cfg, dict) or set(cfg) - {'robot', 'after_s'} or 'robot' not in cfg or 'after_s' not in cfg:
        raise ValueError(f"method '{method}': failure needs exactly 'robot' and 'after_s', got {cfg}")
    if cfg['robot'] not in names:
        raise ValueError(f"method '{method}': failure robot '{cfg['robot']}' is not one of {names}")
    if len(names) < 2:
        raise ValueError(f"method '{method}': a robot failure needs at least 2 robots")
    after = float(cfg['after_s'])
    if after < 0:
        raise ValueError(f"method '{method}': failure after_s must be >= 0")
    return {'robot': cfg['robot'], 'after_s': after}


def failure_due(failure: dict | None, status: dict | None) -> bool:
    """True once sim time has reached t0 + after_s (never before the first robot moved)."""
    if not failure or not status or status.get('t') is None or status.get('t0') is None:
        return False
    return float(status['t']) - float(status['t0']) >= failure['after_s']


def inject_failure(exp: dict, prep: dict, procs: dict, status: dict, env: dict, run_dir: str, log=print) -> dict:
    """Crash the failed robot's exploration (SIGKILL to its launch group), then
    cancel its Nav2 goal so it stops. Returns the record for run_meta.json."""
    robot = prep['failure']['robot']
    proc = procs[f'explore_{robot}']
    rec = {'robot': robot, 'after_s': prep['failure']['after_s'], 'injected': True,
           't_sim': status['t'], 't_rel': round(float(status['t']) - float(status['t0']), 3),
           'robot_already_finished': robot in (status.get('finished') or []),
           'explore_was_alive': proc.alive(),
           'coverage_at_failure': status.get('coverage')}
    proc._signal(signal.SIGKILL, group=True)
    proc._wait(5.0)
    procs['cancel_nav'] = Proc('cancel_nav', prep['cmd_cancel_nav'], env,
                               os.path.join(run_dir, 'failure_cancel_nav.log'), prep['setup_bash'])
    log(f"  FAILURE: {robot} exploration killed at t0+{rec['t_rel']:.0f}s "
        f"(coverage {100 * (rec['coverage_at_failure'] or 0):.1f}%); Nav2 goal cancel sent")
    return rec


def execute_run(exp: dict, spec: RunSpec, prep: dict, log=print) -> dict:
    run_dir = prep['run_dir']
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, 'explore_params.yaml'), 'w') as f:   # effective parameters of this run
        yaml.safe_dump(prep['params'], f, sort_keys=False)
    run_tag = f"{exp['name']}/{spec.run_id}/{time.time():.0f}"
    env = dict(os.environ, ROS_DOMAIN_ID=str(prep['domain_id']), GZ_PARTITION=prep['partition'],
               ROS_LOG_DIR=os.path.join(run_dir, 'ros_log'), RCUTILS_COLORIZED_OUTPUT='0',
               PYTHONUNBUFFERED='1', EXPLORATION_EVAL_RUN=run_tag)
    meta = {'run_id': spec.run_id, 'world': spec.world, 'method': spec.method, 'n_robots': spec.n_robots,
            'seed': spec.seed, 'robots': prep['names'], 'start_poses': prep['poses'],
            'overrides': prep['overrides'], 'domain_id': prep['domain_id'], 'gz_partition': prep['partition'],
            'workspace': git_info(prep['workspace'] or os.getcwd()),
            'commands': {'sim': prep['cmd_sim'], 'logger': prep['cmd_logger'], 'explore': prep['cmd_explore']},
            'started_wall': datetime.datetime.now().isoformat(timespec='seconds')}
    if prep.get('failure'):
        meta['failure'] = dict(prep['failure'], injected=False)   # replaced when the failure happens
    procs = {}
    expected_dead = set()      # processes that may end without the run counting as crashed
    status = 'interrupted'
    wall0 = time.monotonic()
    try:
        # 0. Zenoh router: a fresh one for this run, or check the external one
        if exp['router'] == 'restart':
            meta['router_stopped_before_run'] = stop_routers(exp)
            procs['router'] = Proc('router', exp['commands']['router'], dict(env),
                                   os.path.join(run_dir, 'zenoh_router.log'), None)
            if not _wait_for(lambda: port_open(exp['router_port']) or not procs['router'].alive(),
                             exp['router_timeout_s']) or not procs['router'].alive():
                raise RuntimeError('startup_failed: fresh Zenoh router did not start listening')
            log(f"  fresh Zenoh router started (port {exp['router_port']})")
        elif not port_open(exp['router_port']):
            raise RuntimeError(f"startup_failed: no Zenoh router listening on port {exp['router_port']} "
                               f"(router: external)")

        # 1. simulation, until every robot's Nav2 is active
        procs['sim'] = Proc('sim', prep['cmd_sim'], env, os.path.join(run_dir, 'sim.log'), prep['setup_bash'])
        log(f"  simulation started; waiting for Nav2 of {len(prep['names'])} robot(s)")
        deadline = time.monotonic() + exp['startup_timeout_s']
        while True:
            pending = robots_not_ready(os.path.join(run_dir, 'sim.log'), prep['names'], exp['ready_pattern'])
            if not pending:
                break
            if not procs['sim'].alive():
                raise RuntimeError('crashed: simulation exited during start-up')
            if time.monotonic() > deadline:
                raise RuntimeError(f"startup_failed: Nav2 not active in time for {', '.join(pending)}")
            time.sleep(1.0)
        meta['t_sim_ready_wall_s'] = round(time.monotonic() - wall0, 1)

        # 2. logger, until it tracks every robot
        procs['logger'] = Proc('logger', prep['cmd_logger'], env, os.path.join(run_dir, 'logger.log'),
                               prep['setup_bash'])
        log("  logger started; waiting until it tracks every robot")
        deadline = time.monotonic() + exp['logger_timeout_s']
        while True:
            st = read_json(os.path.join(run_dir, 'status.json'))
            if st and set(prep['names']) <= set(st.get('robots', [])):
                break
            if not procs['logger'].alive():
                raise RuntimeError('crashed: logger exited during start-up')
            if time.monotonic() > deadline:
                raise RuntimeError('logger_failed: robots not tracked in time')
            time.sleep(0.5)
        time.sleep(exp['settle_s'])

        # 3. exploration of all robots at once
        for n in prep['names']:
            procs[f'explore_{n}'] = Proc(f'explore_{n}', prep['cmd_explore'][n], env,
                                         os.path.join(run_dir, f'explore_{n}.log'), prep['setup_bash'])
        meta['exploration_started_wall'] = datetime.datetime.now().isoformat(timespec='seconds')
        log(f"  exploration started for {', '.join(prep['names'])}")

        # 4. watch until done
        mon = Monitor(prep['names'], exp['timeout_s'], exp['home_cap_s'], exp['stall_timeout_s'])
        last_print = 0.0
        while True:
            st = read_json(os.path.join(run_dir, 'status.json'))
            if not expected_dead and failure_due(prep.get('failure'), st):
                meta['failure'] = inject_failure(exp, prep, procs, st, env, run_dir, log)
                expected_dead = {f"explore_{prep['failure']['robot']}", 'cancel_nav'}
                mon.drop(prep['failure']['robot'])
            dead = [k for k, p in procs.items() if not p.alive() and k not in expected_dead]
            reason = mon.step(st, time.monotonic(), dead)
            if reason:
                status = reason
                if dead:
                    meta['dead_processes'] = dead
                break
            if st and time.monotonic() - last_print > 60:
                last_print = time.monotonic()
                log(f"  t={st.get('t', 0) - (mon.t_start or 0):6.0f}s  coverage {100 * st.get('coverage', 0):5.1f}%  "
                    f"finished {st.get('finished', [])}  home {st.get('home', [])}")
            time.sleep(1.0)
    except RuntimeError as e:
        status, _, detail = str(e).partition(': ')
        meta['detail'] = detail
    except KeyboardInterrupt:
        status = 'interrupted'
    finally:
        # 5. stop: logger first (writes its final results), then exploration, then simulation
        exit_codes = {}
        if 'logger' in procs:
            exit_codes['logger'] = procs['logger'].stop(30.0)
        for k in [k for k in procs if k.startswith('explore_')]:
            exit_codes[k] = procs[k].stop(15.0)
        if 'cancel_nav' in procs:
            exit_codes['cancel_nav'] = procs['cancel_nav'].stop(5.0)
            if meta.get('failure', {}).get('injected'):
                meta['failure']['cancel_nav_rc'] = exit_codes['cancel_nav']
        if 'sim' in procs:
            exit_codes['sim'] = procs['sim'].stop(30.0)
        if 'router' in procs:                    # last: the nodes above may still talk while shutting down
            meta['router_rss_mb'] = router_rss_mb(exp)
            exit_codes['router'] = procs['router'].stop(10.0)
        meta['leftover_processes_killed'] = kill_run_leftovers(run_tag)
        meta['exit_codes'] = exit_codes

    meta['status'] = status
    meta['wall_s'] = round(time.monotonic() - wall0, 1)
    meta['ended_wall'] = datetime.datetime.now().isoformat(timespec='seconds')
    s = read_json(os.path.join(run_dir, 'summary.json'))
    meta['valid'], meta['invalid_reasons'] = validity(status, s, exp['min_rtf'])
    with open(os.path.join(run_dir, 'run_meta.json'), 'w') as f:
        json.dump(meta, f, indent=2)
    return meta


def validity(status: str, summary: dict | None, min_rtf: float) -> tuple:
    reasons = []
    if status not in ('finished', 'finished_no_home'):
        reasons.append(f'status {status}')
    if summary is None or summary.get('status') != 'final':
        reasons.append('no final summary')
    else:
        h = summary.get('health', {})
        if h.get('rtf_min') is not None and h['rtf_min'] < min_rtf:
            reasons.append(f"rtf_min {h['rtf_min']} < {min_rtf}")
        if h.get('clock_stalls'):
            reasons.append(f"{h['clock_stalls']} clock stall(s)")
    return not reasons, reasons


# ---------------------------------------------------------------------------
# Batch table
# ---------------------------------------------------------------------------

RUNS_CSV_COLUMNS = ['run_id', 'world', 'method', 'n_robots', 'seed', 'status', 'valid', 'coverage_final',
                    't50', 't90', 't95', 't99', 't_all_finished', 'overlap_at_t90', 'n_rooms_multi_entered',
                    'goals_aborted', 'rtf_min', 'wall_s', 'invalid_reasons']


def write_runs_csv(batch_dir: str):
    rows = []
    for d in sorted(os.listdir(batch_dir)):
        if '.attempt' in d:                      # earlier attempts of a rerun run: kept on disk, not in the table
            continue
        meta = read_json(os.path.join(batch_dir, d, 'run_meta.json'))
        if not meta:
            continue
        s = read_json(os.path.join(batch_dir, d, 'summary.json')) or {}
        c = s.get('coverage', {})
        rows.append({
            'run_id': meta['run_id'], 'world': meta['world'], 'method': meta['method'],
            'n_robots': meta['n_robots'], 'seed': meta['seed'], 'status': meta['status'], 'valid': meta['valid'],
            'coverage_final': c.get('final'), 't50': c.get('t50'), 't90': c.get('t90'), 't95': c.get('t95'),
            't99': c.get('t99'), 't_all_finished': s.get('t_all_finished'),
            'overlap_at_t90': s.get('overlap', {}).get('at_t90'),
            'n_rooms_multi_entered': s.get('n_rooms_multi_entered'),
            'goals_aborted': sum(r.get('goals', {}).get('aborted', 0) for r in s.get('per_robot', {}).values())
            if s else None,
            'rtf_min': s.get('health', {}).get('rtf_min'), 'wall_s': meta.get('wall_s'),
            'invalid_reasons': '; '.join(meta.get('invalid_reasons', [])),
        })
    tmp = os.path.join(batch_dir, 'runs.csv.tmp')
    with open(tmp, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=RUNS_CSV_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, os.path.join(batch_dir, 'runs.csv'))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('experiment', help='experiment yaml file, or the name of an installed experiment')
    ap.add_argument('--dry-run', action='store_true', help='show the runs and commands, start nothing')
    ap.add_argument('--rerun-failed', action='store_true', help='also repeat crashed/stalled/failed runs')
    args = ap.parse_args(argv)

    exp = load_experiment(resolve_experiment(args.experiment))
    batch_dir = os.path.join(exp['out_root'], exp['name'])
    runs = expand_runs(exp)
    print(f"batch '{exp['name']}': {len(runs)} run(s) -> {batch_dir}")

    if args.dry_run:
        for spec in runs:
            prep = prepare_run(exp, spec, batch_dir)
            poses = ', '.join(f'{n}=({x:.2f}, {y:.2f}, {math.degrees(yaw):.0f} deg)'
                              for n, (x, y, yaw) in zip(prep['names'], prep['poses']))
            print(f"  {spec.run_id}: {poses}")
        prep = prepare_run(exp, runs[0], batch_dir)
        print("first run's commands:")
        print("  sim:     ", ' '.join(prep['cmd_sim']))
        print("  logger:  ", ' '.join(prep['cmd_logger']))
        for n, c in prep['cmd_explore'].items():
            print(f"  {n}:", ' '.join(c))
        if prep['overrides']:
            print("  overrides:", prep['overrides'])
        for name, m in exp['methods'].items():
            if (m or {}).get('failure'):
                f = (m or {})['failure']
                print(f"  failure ({name}): {f['robot']} crashes at t0 + {float(f['after_s']):.0f} s")
        return 0

    stop_file = os.path.join(exp['out_root'], STOP_FILE)
    if os.path.exists(stop_file):
        print(f"not started: the chain guard stopped an earlier batch ({stop_file}):")
        print('  ' + open(stop_file).read().strip().replace('\n', '\n  '))
        print("  Check the PC, then delete that file and start again.")
        return 3
    print(f"Zenoh router: {'fresh router per run (run_batch stops any running one)' if exp['router'] == 'restart' else 'external'}")

    os.makedirs(batch_dir, exist_ok=True)
    with open(os.path.join(batch_dir, 'experiment.yaml'), 'w') as f:
        yaml.safe_dump(exp, f, sort_keys=False)
    log = lambda m: print(m, flush=True)   # noqa: E731
    consecutive_failures = 0
    for k, spec in enumerate(runs, start=1):
        run_dir = os.path.join(batch_dir, spec.run_id)
        old = read_json(os.path.join(run_dir, 'run_meta.json'))
        if old and (old['status'] in DONE or (not args.rerun_failed and old['status'] != 'interrupted')):
            print(f"[{k}/{len(runs)}] {spec.run_id}: {old['status']} already, skipped")
            continue
        attempts = 1 + max(0, int(exp['startup_retries']))
        for attempt in range(attempts):
            # chain guard before the run: leftovers, memory
            survivors = clean_leftovers(exp, log)
            if survivors:
                write_runs_csv(batch_dir)
                return stop_chain(exp, f"before {spec.run_id}: leftover processes survive SIGKILL "
                                       f"({_describe(survivors)})")
            mem = available_mem_gb()
            if mem is not None and mem < exp['min_free_mem_gb']:
                write_runs_csv(batch_dir)
                return stop_chain(exp, f"before {spec.run_id}: only {mem:.1f} GB memory available "
                                       f"(< {exp['min_free_mem_gb']} GB)")
            if os.path.isdir(run_dir):
                n = 1
                while os.path.exists(f'{run_dir}.attempt{n}'):
                    n += 1
                os.rename(run_dir, f'{run_dir}.attempt{n}')
            print(f"[{k}/{len(runs)}] {spec.run_id}" + (f"  (retry {attempt})" if attempt else ''))
            try:
                prep = prepare_run(exp, spec, batch_dir)
            except Exception as e:
                print(f"  cannot prepare: {e}")
                return 1
            meta = execute_run(exp, spec, prep, log=log)
            write_runs_csv(batch_dir)
            print(f"  -> {meta['status']}{'' if meta['valid'] else '  (invalid: ' + '; '.join(meta['invalid_reasons']) + ')'}"
                  f"  wall {meta['wall_s'] / 60:.1f} min", flush=True)
            if meta['status'] == 'interrupted':
                print("batch stopped (Ctrl+C). Start the same command again to continue.")
                return 130
            before_exploration = 'exploration_started_wall' not in meta
            if meta['status'] in FAILED and before_exploration and attempt + 1 < attempts:
                print(f"  failed before exploration started ({meta.get('detail', '')}); "
                      f"retrying (no data affected)", flush=True)
                continue
            break
        # chain guard after the run: failures in a row
        consecutive_failures = consecutive_failures + 1 if meta['status'] in FAILED else 0
        if consecutive_failures >= exp['max_consecutive_failures']:
            return stop_chain(exp, f"{consecutive_failures} runs in a row failed (last: {spec.run_id}, "
                                   f"{meta['status']})")
    write_runs_csv(batch_dir)
    print(f"batch done: {os.path.join(batch_dir, 'runs.csv')}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
