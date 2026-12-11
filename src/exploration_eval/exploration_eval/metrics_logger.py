"""metrics_logger: ROS 2 node that feeds MetricsEngine (metrics_core) and
writes one run folder. It only listens; it never publishes to the robots.

  ros2 launch exploration_eval metrics_logger.launch.py world:=world3_multi_room_complex

Ground-truth poses come from Gazebo's /world/<name>/dynamic_pose/info, either
through Gazebo's Python bindings (pose_source 'gz', names guaranteed) or
through ros_gz_bridge as tf2_msgs/TFMessage on pose_topic (pose_source 'ros',
needs child_frame_id = model name). 'auto' tries 'gz' first.

Timing: all results are in sim time, taken from the timestamps of the
Gazebo pose messages (~60 Hz). The node itself runs with use_sim_time false,
so it does not subscribe to /clock (~1 kHz, expensive in Python). Its timers
run on wall time; the coverage tick is skipped while sim time stands still.
"""

from __future__ import annotations

import datetime
import json
import os
import re
import socket
import threading
import time

import numpy as np
import rclpy
import yaml
from action_msgs.msg import GoalStatusArray
from nav_msgs.msg import OccupancyGrid
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import (QoSDurabilityPolicy, QoSHistoryPolicy, QoSProfile, QoSReliabilityPolicy,
                       qos_profile_sensor_data)
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String
from tf2_msgs.msg import TFMessage

from . import gt_io
from .metrics_core import DEFAULTS, MetricsEngine, ScanParams, yaw_from_quat

LATCHED = QoSProfile(depth=1, history=QoSHistoryPolicy.KEEP_LAST,
                     reliability=QoSReliabilityPolicy.RELIABLE, durability=QoSDurabilityPolicy.TRANSIENT_LOCAL)
TF_STATIC = QoSProfile(depth=100, history=QoSHistoryPolicy.KEEP_LAST,
                       reliability=QoSReliabilityPolicy.RELIABLE, durability=QoSDurabilityPolicy.TRANSIENT_LOCAL)

DEFAULT_COMM_RULES = [
    # group:kind:regex   kind = name (topic name) or type (message type)
    'coordination:name:^/(frontier_bids|peer_heartbeat|active_frontier|auction_clock)$',
    'mapping:type:LocalizedLaserScan',
    'mapping:name:^/peer_pose$',
]


class MetricsLogger(Node):

    def __init__(self):
        super().__init__('metrics_logger')
        P = self.declare_parameter
        P('world', '')
        P('gt_dir', '')
        P('out_dir', '')
        P('robot_regex', '^robot[0-9]+$')
        P('pose_source', 'auto')
        P('pose_topic', '/eval/gt_poses')
        P('coverage_rate', 5.0)
        P('cpu_period', 1.0)
        P('flush_period', 30.0)
        P('discovery_period', 2.0)
        P('scan_topic', 'scan')
        P('map_topic', 'map')
        P('nav_status_topic', 'navigate_to_pose/_action/status')
        P('heartbeat_topic', '/peer_heartbeat')
        P('heartbeat_type', 'diffrobot_interfaces/msg/PeerHeartbeat')
        P('comm_rules', DEFAULT_COMM_RULES)
        for k, v in DEFAULTS.items():
            P(k, v)
        g = self.get_parameter

        # Ground truth
        gt_arg = g('gt_dir').value or g('world').value
        if not gt_arg:
            raise RuntimeError("set parameter 'world' (world key) or 'gt_dir'")
        self.gt_dir = gt_io.resolve_gt_dir(gt_arg)
        layers = gt_io.load_layers(os.path.join(self.gt_dir, 'gt_layers.npz'))
        self.world_name = str(layers['world_name'])
        engine_params = {k: g(k).value for k in DEFAULTS}
        self.engine = MetricsEngine(layers, engine_params)
        self.engine.warnings += self._check_gt_fresh(g('world').value)

        stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
        self.out_dir = os.path.expanduser(g('out_dir').value or
                                          os.path.join('~', 'exploration_runs', f'{self.world_name}_{stamp}'))
        os.makedirs(self.out_dir, exist_ok=True)
        self.robot_re = re.compile(g('robot_regex').value)
        self.comm_rules = []
        for rule in g('comm_rules').value:
            group, kind, rx = rule.split(':', 2)
            self.comm_rules.append((group, kind, re.compile(rx)))

        # Pose input (latest pose per robot; written by the pose thread, read by the tick)
        self._pose_lock = threading.Lock()
        self._latest = {}            # name -> (x, y, yaw, seq)
        self._seq = 0
        self._sim_now = None         # latest sim time from the pose stamps
        self._last_tick_t = None
        self._consumed = {}          # name -> last seq passed to the engine
        self._unnamed_msgs = 0
        self._gz_node = None
        self.pose_source = self._start_pose_source(g('pose_source').value, g('pose_topic').value)

        # Per-robot and discovered subscriptions
        self._robot_subs = {}        # name -> list of subscriptions
        self._scan_subs = {}         # name -> scan subscription (closed after the first message)
        self._scan_done = set()
        self._gz_timing = [0, 0.0]   # pose callback runs in Gazebo's thread: timed separately
        self._comm_subs = {}
        self._hb_sub = None
        self._map_frame_warned = set()
        self._procs = {}
        self._wall0 = time.monotonic()

        self.status_pub = self.create_publisher(String, '/eval/status', 10)
        steady = Clock(clock_type=ClockType.STEADY_TIME)
        self.create_timer(1.0 / g('coverage_rate').value, self._tick, clock=steady)
        self.create_timer(g('cpu_period').value, self._sample_cpu, clock=steady)
        self.create_timer(1.0, self._health_and_status, clock=steady)
        self.create_timer(g('discovery_period').value, self._discover, clock=steady)
        self.create_timer(g('flush_period').value, lambda: self._write(final=False), clock=steady)

        self.meta = {
            'started_wall': datetime.datetime.now().isoformat(timespec='seconds'),
            'host': socket.gethostname(), 'ros_distro': os.environ.get('ROS_DISTRO', ''),
            'gt_dir': os.path.abspath(self.gt_dir), 'world_name': self.world_name,
            'pose_source': self.pose_source, 'out_dir': self.out_dir,
            'params': {k: v.value for k, v in self.get_parameters_by_prefix('').items()},
        }
        self.get_logger().info(f"logging world '{self.world_name}' to {self.out_dir} "
                               f"(ground truth {self.gt_dir}, poses via '{self.pose_source}')")
        for w in self.engine.warnings:
            self.get_logger().warn(w)

    # ------------------------------------------------------------------ setup

    def _check_gt_fresh(self, world_key: str) -> list:
        """Warn if the world file changed since the ground truth was generated."""
        try:
            with open(os.path.join(self.gt_dir, 'gt_stats.yaml')) as f:
                stats = yaml.safe_load(f)
            from .sdf_to_gt import resolve_config, resolve_world
            with open(resolve_config(world_key or os.path.basename(os.path.dirname(os.path.abspath(self.gt_dir))))) as f:
                cfg = yaml.safe_load(f)
            sdf = resolve_world(None, cfg)
            if gt_io.sha256(sdf) != stats['inputs']['sdf_sha256']:
                return [f"ground truth is stale: {sdf} changed since gt was generated; rerun sdf_to_gt"]
        except Exception as e:  # informational only
            return [f"could not check ground-truth freshness: {e}"]
        return []

    def _start_pose_source(self, source: str, ros_topic: str) -> str:
        gz_topic = f'/world/{self.world_name}/dynamic_pose/info'
        if source in ('auto', 'gz'):
            node, Pose_V = None, None
            for tv, mv in ((14, 11), (13, 10)):          # Ionic, Harmonic
                try:
                    tmod = __import__(f'gz.transport{tv}', fromlist=['Node'])
                    mmod = __import__(f'gz.msgs{mv}.pose_v_pb2', fromlist=['Pose_V'])
                    node, Pose_V = tmod.Node(), mmod.Pose_V
                    break
                except ImportError:
                    continue
            if node is not None and node.subscribe(Pose_V, gz_topic, self._on_gz_poses):
                self._gz_node = node
                return f'gz:{gz_topic}'
            if source == 'gz':
                raise RuntimeError(f"pose_source 'gz': Gazebo Python bindings not available or cannot "
                                   f"subscribe to {gz_topic}")
        self.create_subscription(TFMessage, ros_topic, self._on_ros_poses, 10)
        return f'ros:{ros_topic}'

    # ------------------------------------------------------------------ poses

    def _store_pose(self, name: str, x: float, y: float, yaw: float):
        if not self.robot_re.match(name):
            return
        with self._pose_lock:
            self._seq += 1
            self._latest[name] = (x, y, yaw, self._seq)

    def _store_time(self, stamp) -> None:
        t = stamp.sec + stamp.nsec * 1e-9 if hasattr(stamp, 'nsec') else stamp.sec + stamp.nanosec * 1e-9
        if t > 0.0:
            with self._pose_lock:
                if self._sim_now is None or t > self._sim_now:
                    self._sim_now = t

    def _on_gz_poses(self, msg):                            # Gazebo transport thread
        t0 = time.perf_counter()
        self._store_time(msg.header.stamp)
        for p in msg.pose:
            o = p.orientation
            self._store_pose(p.name, p.position.x, p.position.y, yaw_from_quat(o.x, o.y, o.z, o.w))
        with self._pose_lock:
            self._gz_timing[0] += 1
            self._gz_timing[1] += time.perf_counter() - t0

    def _on_ros_poses(self, msg: TFMessage):
        named = False
        for tf in msg.transforms:
            self._store_time(tf.header.stamp)
            if tf.child_frame_id:
                named = True
                q, tr = tf.transform.rotation, tf.transform.translation
                name = re.split(r'[/:]+', tf.child_frame_id)[-1]      # 'world::robot1' -> 'robot1'
                self._store_pose(name, tr.x, tr.y, yaw_from_quat(q.x, q.y, q.z, q.w))
        if not named:
            self._unnamed_msgs += 1
            if self._unnamed_msgs == 20:
                self.get_logger().error(
                    "the pose bridge delivers poses without names (empty child_frame_id), so robots cannot be "
                    "identified. Install Gazebo's Python bindings (python3-gz-transport14) and use "
                    "pose_source:=gz.")

    # ------------------------------------------------------------------ per-robot inputs

    def _add_robot_subs(self, name: str):
        ns = f'/{name}'
        g = self.get_parameter
        self._scan_subs[name] = self.create_subscription(
            LaserScan, f'{ns}/{g("scan_topic").value}', lambda m, n=name: self._on_scan(n, m), qos_profile_sensor_data)
        subs = [
            self.create_subscription(TFMessage, f'{ns}/tf_static', lambda m, n=name: self._on_tf_static(n, m),
                                     TF_STATIC),
            self.create_subscription(OccupancyGrid, f'{ns}/{g("map_topic").value}',
                                     lambda m, n=name: self._timed('map_msg', self._on_map, n, m), LATCHED),
            self.create_subscription(GoalStatusArray, f'{ns}/{g("nav_status_topic").value}',
                                     lambda m, n=name: self._on_goal_status(n, m), LATCHED),
        ]
        self._robot_subs[name] = subs
        self.get_logger().info(f"tracking {name}")

    def _on_scan(self, name: str, m: LaserScan):
        if name in self._scan_done:
            return
        self._scan_done.add(name)
        self.engine.on_scan_info(name, ScanParams(m.angle_min, m.angle_max, m.angle_increment,
                                                  m.range_min, m.range_max, m.header.frame_id))
        r = self.engine.robots[name]
        self.get_logger().info(f"{name}: LiDAR {r.scan.n_rays} rays, range {r.caster.range:.2f} m, "
                               f"frame '{m.header.frame_id}'")

    def _on_tf_static(self, name: str, m: TFMessage):
        out = []
        for tf in m.transforms:
            q, tr = tf.transform.rotation, tf.transform.translation
            out.append((tf.header.frame_id, tf.child_frame_id, tr.x, tr.y, yaw_from_quat(q.x, q.y, q.z, q.w)))
        self.engine.on_static_tf(name, out)

    def _on_map(self, name: str, m: OccupancyGrid):
        if m.header.frame_id not in ('map', f'{name}/map', 'global_odom') and name not in self._map_frame_warned:
            self._map_frame_warned.add(name)
            self.get_logger().warn(f"{name}: map frame is '{m.header.frame_id}'; treated as the world frame")
        info = m.info
        data = np.frombuffer(m.data, dtype=np.int8).reshape(info.height, info.width).copy()
        q = info.origin.orientation
        self.engine.on_map(name, data, info.resolution, info.origin.position.x, info.origin.position.y,
                           yaw_from_quat(q.x, q.y, q.z, q.w))

    def _on_goal_status(self, name: str, m: GoalStatusArray):
        st = [(bytes(s.goal_info.goal_id.uuid).hex(), int(s.status)) for s in m.status_list]
        self.engine.on_goal_status(name, st, self._now())

    def _on_heartbeat(self, m):
        self.engine.on_heartbeat(m.robot_id, bool(m.participating), self._now())

    # ------------------------------------------------------------------ discovery

    def _timed(self, name, fn, *args):
        t0 = time.perf_counter()
        try:
            return fn(*args)
        finally:
            self.engine.time_it(name, time.perf_counter() - t0)

    def _discover(self):
        self._timed('discover', self._discover_impl)

    def _discover_impl(self):
        for n in list(self._scan_done):                      # LiDAR parameters known: stop decoding scans
            sub = self._scan_subs.pop(n, None)
            if sub is not None:
                self.destroy_subscription(sub)
        with self._pose_lock:
            names = list(self._latest)
        for n in names:
            if n not in self._robot_subs:
                self._add_robot_subs(n)
        topics = self.get_topic_names_and_types()
        hb_topic, hb_type = self.get_parameter('heartbeat_topic').value, self.get_parameter('heartbeat_type').value
        for topic, types in topics:
            if self._hb_sub is None and topic == hb_topic and hb_type in types:
                try:
                    from rosidl_runtime_py.utilities import get_message
                    self._hb_sub = self.create_subscription(get_message(hb_type), topic, self._on_heartbeat, 50)
                    self.get_logger().info(f"heartbeats from {topic}: finish detection by heartbeat")
                except Exception as e:
                    self.get_logger().warn(f"cannot subscribe to {topic}: {e}")
            if topic in self._comm_subs:
                continue
            for group, kind, rx in self.comm_rules:
                if (kind == 'name' and rx.search(topic)) or (kind == 'type' and any(rx.search(t) for t in types)):
                    self._subscribe_raw(topic, types[0], group)
                    break

    def _subscribe_raw(self, topic: str, type_name: str, group: str):
        try:
            from rosidl_runtime_py.utilities import get_message
            msg_type = get_message(type_name)
        except Exception as e:
            self.get_logger().warn(f"cannot load type {type_name} for {topic}: {e}")
            self._comm_subs[topic] = None
            return
        best_effort = any(i.qos_profile.reliability == QoSReliabilityPolicy.BEST_EFFORT
                          for i in self.get_publishers_info_by_topic(topic))
        qos = QoSProfile(depth=50, reliability=QoSReliabilityPolicy.BEST_EFFORT if best_effort
                         else QoSReliabilityPolicy.RELIABLE)
        self.engine.comms.register(topic, group, type_name)
        self._comm_subs[topic] = self.create_subscription(
            msg_type, topic, lambda data, t=topic: self._timed('comm_msg', self.engine.on_comm, t, len(data)),
            qos, raw=True)
        self.get_logger().info(f"counting traffic on {topic} ({type_name}) as '{group}'")

    # ------------------------------------------------------------------ periodic

    def _now(self) -> float:
        """Current sim time (from the pose stamps); 0 before the first pose."""
        with self._pose_lock:
            return self._sim_now if self._sim_now is not None else 0.0

    def _tick(self):
        self._timed('tick_total', self._tick_impl)

    def _tick_impl(self):
        with self._pose_lock:
            t = self._sim_now
        if t is None or (self._last_tick_t is not None and t <= self._last_tick_t):
            return                                           # no poses yet, or simulation paused
        self._last_tick_t = t
        with self._pose_lock:
            fresh = [(n, p) for n, p in self._latest.items() if p[3] != self._consumed.get(n)]
            for n, p in fresh:
                self._consumed[n] = p[3]
        for n, (x, y, yaw, _) in fresh:
            self.engine.on_pose(n, x, y, yaw, t)
        self.engine.tick(t)

    def _sample_cpu(self):
        self._timed('cpu_sample', self._sample_cpu_impl)

    def _sample_cpu_impl(self):
        try:
            import psutil
        except ImportError:
            return
        samples, alive = [], set()
        for p in psutil.process_iter(['pid', 'cmdline']):
            try:
                cmd = ' '.join(p.info['cmdline'] or [])
                if not cmd or ('--ros-args' not in cmd and not re.search(r'\bgz\b|gz-sim|rviz2', cmd)):
                    continue
                pid = p.info['pid']
                alive.add(pid)
                proc = self._procs.get(pid)
                if proc is None:
                    proc = self._procs[pid] = p
                    proc.cpu_percent(None)                    # first call primes the counter
                    continue
                samples.append({'cmdline': cmd, 'cpu': proc.cpu_percent(None), 'rss': proc.memory_info().rss})
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                continue
        for pid in list(self._procs):
            if pid not in alive:
                del self._procs[pid]
        if samples:
            self.engine.on_cpu(samples)

    def _health_and_status(self):
        self.engine.on_clock(self._now(), time.monotonic())
        st = self.engine.status()
        st['out_dir'] = self.out_dir
        text = json.dumps(st)
        self.status_pub.publish(String(data=text))
        try:                                   # same status as a file, for run_batch (no ROS needed there)
            tmp = os.path.join(self.out_dir, 'status.json.tmp')
            with open(tmp, 'w') as f:
                f.write(text)
            os.replace(tmp, os.path.join(self.out_dir, 'status.json'))
        except OSError:
            pass

    def _write(self, final: bool):
        with self._pose_lock:
            calls, secs = self._gz_timing
        self.engine.timing['gz_pose_callback'] = [calls, secs]
        t0 = time.perf_counter()
        try:
            self.engine.write(self.out_dir, self.meta, final=final)
        except Exception as e:
            self.get_logger().error(f"writing results failed: {e}")
        self.engine.time_it('write', time.perf_counter() - t0)

    def finish(self):
        if self._gz_node is not None:
            try:
                self._gz_node.unsubscribe(f'/world/{self.world_name}/dynamic_pose/info')
            except Exception:
                pass
        self._write(final=True)
        s = self.engine.summary()
        c = s['coverage']
        print(f"[metrics_logger] final: coverage {100 * c['final']:.1f}%  t90={c['t90']}  t99={c['t99']}  "
              f"overlap@t90={s['overlap']['at_t90']}  -> {self.out_dir}", flush=True)


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = MetricsLogger()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.finish()
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
