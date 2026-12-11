"""Exploration metrics, ROS-free. Fed by metrics_logger (the ROS node) or by tests.

All times are simulation seconds. Reported times are relative to t0, the
first moment any robot moves (see MetricsEngine), so differences in bring-up
time between methods do not count.

Main pieces
  RayCaster      which cells a LiDAR sees from a ground-truth pose
  Coverage       per-robot and team seen cells, first/second-seen times
  RoomTracker    room entries and time spent per room
  MotionTracker  path length, speed, idle time, first motion
  GoalTracker    Nav2 goal outcomes from action status
  FinishTracker  when each robot is done (heartbeat, or idle fallback)
  MapEvaluator   SLAM map vs ground truth (coverage, accuracy, SSIM)
  CommsTracker, CpuTracker, HealthTracker
  MetricsEngine  ties everything together and writes the run folder
"""

from __future__ import annotations

import csv
import json
import math
import os
import re
import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .ground_truth import LABEL_DOORWAY, Grid, dilate_disk

# Nav2 action status codes (action_msgs/msg/GoalStatus).
ACCEPTED, EXECUTING, CANCELING, SUCCEEDED, CANCELED, ABORTED = 1, 2, 3, 4, 5, 6
ACTIVE_STATES = (ACCEPTED, EXECUTING, CANCELING)
TERMINAL = {SUCCEEDED: 'succeeded', CANCELED: 'canceled', ABORTED: 'aborted'}


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

def yaw_from_quat(x: float, y: float, z: float, w: float) -> float:
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


@dataclass
class Pose2:
    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0

    def compose(self, b: 'Pose2') -> 'Pose2':
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return Pose2(self.x + c * b.x - s * b.y, self.y + s * b.x + c * b.y, self.yaw + b.yaw)

    def inverse(self) -> 'Pose2':
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return Pose2(-(c * self.x + s * self.y), -(-s * self.x + c * self.y), -self.yaw)


def resolve_chain(transforms: list, source: str, target: str) -> Pose2 | None:
    """Pose of `target` in `source` from (parent, child, x, y, yaw) edges.

    Edges may be walked in either direction. Returns None if not connected.
    """
    if source == target:
        return Pose2()
    adj = {}
    for parent, child, x, y, yaw in transforms:
        p = Pose2(x, y, yaw)
        adj.setdefault(parent, []).append((child, p))
        adj.setdefault(child, []).append((parent, p.inverse()))
    seen = {source: Pose2()}
    q = deque([source])
    while q:
        f = q.popleft()
        for g, p in adj.get(f, []):
            if g not in seen:
                seen[g] = seen[f].compose(p)
                if g == target:
                    return seen[g]
                q.append(g)
    return None


# ---------------------------------------------------------------------------
# Sensor model
# ---------------------------------------------------------------------------

@dataclass
class ScanParams:
    angle_min: float
    angle_max: float
    angle_increment: float
    range_min: float
    range_max: float
    frame_id: str = ''

    @property
    def n_rays(self) -> int:
        return int(round((self.angle_max - self.angle_min) / self.angle_increment)) + 1


class RayCaster:
    """Cells seen by a 2D LiDAR on the ground-truth map.

    Every ray is sampled every res/2 from range_min to the range; the ray
    stops at the first occupied (or off-grid) sample. Walls are >= 3 cells
    thick, so res/2 sampling cannot step through them.
    """

    def __init__(self, grid: Grid, occupied: np.ndarray, scan: ScanParams, sensor_range: float = 0.0,
                 max_rays: int = 0):
        self.grid, self.occ = grid, occupied
        self.range = min(scan.range_max, sensor_range) if sensor_range > 0 else scan.range_max
        stride = max(1, math.ceil(scan.n_rays / max_rays)) if max_rays > 0 else 1
        self.rel = (scan.angle_min + np.arange(scan.n_rays) * scan.angle_increment)[::stride]
        step = grid.res / 2.0
        self.d = np.arange(max(scan.range_min, step), self.range + 1e-9, step)

    def cast(self, x: float, y: float, yaw: float) -> tuple:
        g = self.grid
        ang = yaw + self.rel
        px = x + np.outer(np.cos(ang), self.d)
        py = y + np.outer(np.sin(ang), self.d)
        col = np.rint((px - g.x0) / g.res).astype(np.int64)
        row = np.rint((py - g.y0) / g.res).astype(np.int64)
        inside = (row >= 0) & (row < g.height) & (col >= 0) & (col < g.width)
        blocked = ~inside
        blocked[inside] = self.occ[row[inside], col[inside]]
        first = np.where(blocked.any(axis=1), blocked.argmax(axis=1), self.d.size)
        keep = np.arange(self.d.size)[None, :] < first[:, None]
        r0, c0 = g.cell_of(x, y)
        rows, cols = row[keep], col[keep]
        if g.inside(r0, c0):
            rows, cols = np.append(rows, r0), np.append(cols, c0)
        return rows, cols


# ---------------------------------------------------------------------------
# Coverage
# ---------------------------------------------------------------------------

class Coverage:
    """Seen cells per robot. Keeps, per cell, the time it was first seen by
    anyone and the time it was first seen by a second robot, so coverage and
    overlap can be evaluated exactly at any time afterwards."""

    def __init__(self, explorable: np.ndarray):
        self.explorable = explorable
        self.n = int(explorable.sum())
        self.shape = explorable.shape
        self.seen = {}                                   # robot -> bool array
        self.count = np.zeros(self.shape, dtype=np.uint8)
        self.first = np.full(self.shape, np.nan, dtype=np.float64)
        self.second = np.full(self.shape, np.nan, dtype=np.float64)

    def add(self, robot: str, rows: np.ndarray, cols: np.ndarray, t: float):
        mask = self.seen.get(robot)
        if mask is None:
            mask = self.seen[robot] = np.zeros(self.shape, dtype=bool)
        flat = rows * self.shape[1] + cols
        new = flat[~mask.flat[flat]]
        if new.size == 0:
            return
        new = np.unique(new)            # few cells after the first scans: cheap
        mask.flat[new] = True
        self.count.flat[new] += 1
        f = self.first.flat[new]
        self.first.flat[new[np.isnan(f)]] = t
        two = new[self.count.flat[new] == 2]
        self.second.flat[two] = t

    def fraction(self, t: float | None = None) -> float:
        if self.n == 0:
            return 0.0
        f = self.first[self.explorable]
        return float(np.count_nonzero(f <= t if t is not None else ~np.isnan(f))) / self.n

    def overlap(self, t: float | None = None) -> float:
        f, s = self.first[self.explorable], self.second[self.explorable]
        seen = np.count_nonzero(f <= t if t is not None else ~np.isnan(f))
        both = np.count_nonzero(s <= t if t is not None else ~np.isnan(s))
        return float(both) / seen if seen else 0.0

    def time_to(self, frac: float) -> float | None:
        """Time at which `frac` of the explorable area was seen (None if never)."""
        f = self.first[self.explorable]
        f = np.sort(f[~np.isnan(f)])
        k = int(math.ceil(frac * self.n))
        return float(f[k - 1]) if 0 < k <= f.size else None

    def robot_fraction(self, robot: str) -> float:
        m = self.seen.get(robot)
        return float(np.count_nonzero(m & self.explorable)) / self.n if m is not None and self.n else 0.0


# ---------------------------------------------------------------------------
# Rooms
# ---------------------------------------------------------------------------

class RoomTracker:
    """Room entries (robot center >= entry_depth past the doorway strip) and
    time per region (any labeled cell)."""

    def __init__(self, grid: Grid, labels: np.ndarray, names: list, shared: list, entry_depth: float):
        self.grid, self.labels, self.names, self.shared = grid, labels, names, shared
        near_door = dilate_disk(labels == LABEL_DOORWAY, entry_depth / grid.res)
        self.core = np.where((labels > 0) & ~near_door, labels, -1).astype(np.int16)
        self.current = {}       # robot -> room index whose core it was last in
        self.region = {}        # robot -> last labeled region
        self.entries = {n: {} for n in names}     # room -> robot -> [times]
        self.time_in = {n: {} for n in names}     # room -> robot -> seconds

    def update(self, robot: str, x: float, y: float, t: float, dt: float, counting: bool = True) -> list:
        """counting=False outside the exploration phase (before the robot first
        moves, after it finished): position is tracked but entries and time are
        not counted, so the start room and the trip home do not count."""
        r, c = self.grid.cell_of(x, y)
        if not self.grid.inside(r, c):
            return []
        events = []
        k = int(self.core[r, c])
        if k > 0 and self.current.get(robot) != k:
            self.current[robot] = k
            if counting:
                self.entries[self.names[k - 1]].setdefault(robot, []).append(t)
                events.append((t, robot, 'room_entry', self.names[k - 1]))
            else:
                events.append((t, robot, 'room_entry_uncounted', self.names[k - 1]))
        lab = int(self.labels[r, c])
        if lab > 0:
            self.region[robot] = lab
        reg = self.region.get(robot)
        if counting and reg is not None and dt > 0:
            d = self.time_in[self.names[reg - 1]]
            d[robot] = d.get(robot, 0.0) + dt
        return events

    def multi_entered(self) -> list:
        return [n for n, s in zip(self.names, self.shared) if not s and len(self.entries[n]) >= 2]


# ---------------------------------------------------------------------------
# Motion, goals, finish
# ---------------------------------------------------------------------------

@dataclass
class RobotMotion:
    home: tuple
    anchor: tuple
    last: tuple
    last_t: float
    path: float = 0.0
    speed: float = 0.0
    idle: float = 0.0
    first_motion: float | None = None


class MotionTracker:
    def __init__(self, jitter: float = 0.01, idle_speed: float = 0.02, motion_start: float = 0.05):
        self.jitter, self.idle_speed, self.motion_start = jitter, idle_speed, motion_start
        self.r = {}

    def update(self, robot: str, x: float, y: float, t: float, count_idle: bool) -> RobotMotion:
        m = self.r.get(robot)
        if m is None:
            m = self.r[robot] = RobotMotion(home=(x, y), anchor=(x, y), last=(x, y), last_t=t)
            return m
        dt = t - m.last_t
        if dt <= 0:
            return m
        step = math.hypot(x - m.last[0], y - m.last[1])
        m.speed = 0.5 * m.speed + 0.5 * step / dt          # light smoothing
        d = math.hypot(x - m.anchor[0], y - m.anchor[1])
        if d >= self.jitter:
            m.path += d
            m.anchor = (x, y)
        if m.first_motion is None and math.hypot(x - m.home[0], y - m.home[1]) > self.motion_start:
            m.first_motion = t
        if count_idle and m.first_motion is not None and m.speed < self.idle_speed:
            m.idle += dt
        m.last, m.last_t = (x, y), t
        return m

    def moving(self, robot: str) -> bool:
        m = self.r.get(robot)
        return m is not None and m.speed >= self.idle_speed


class GoalTracker:
    """Outcomes of NavigateToPose goals from the action status topic.

    Nav2 aborts the running goal when a new goal replaces it. An abort that
    comes within `preempt_window` s of a new goal from the same robot (before
    or after) is counted as 'preempted'; other aborts are real failures.
    """

    def __init__(self, preempt_window: float = 0.5):
        self.window = preempt_window
        self.status = {}      # robot -> {uuid: code}
        self.first = {}       # robot -> {uuid: time first seen}
        self.pending = {}     # robot -> [(uuid, t_abort)] not yet classified
        self.counts = {}      # robot -> counts

    def _cnt(self, robot):
        return self.counts.setdefault(robot, {'sent': 0, 'succeeded': 0, 'preempted': 0,
                                              'canceled': 0, 'aborted': 0})

    def update(self, robot: str, statuses: list, t: float) -> list:
        known = self.status.setdefault(robot, {})
        first = self.first.setdefault(robot, {})
        pend = self.pending.setdefault(robot, [])
        cnt = self._cnt(robot)
        events = []
        for uuid, code in statuses:                      # new goals first
            if uuid not in known:
                known[uuid] = None
                first[uuid] = t
                cnt['sent'] += 1
        for uuid, code in statuses:
            prev = known[uuid]
            if prev == code:
                continue
            known[uuid] = code
            if code == ABORTED and prev not in TERMINAL:
                pend.append((uuid, t))
            elif code in TERMINAL and prev not in TERMINAL:
                cnt[TERMINAL[code]] += 1
                events.append((t, robot, 'goal_' + TERMINAL[code], uuid[:8]))
        events += self._classify(robot, t)
        return events

    def _classify(self, robot: str, t: float, final: bool = False) -> list:
        first, cnt, events, keep = self.first.get(robot, {}), self._cnt(robot), [], []
        for uuid, ta in self.pending.get(robot, []):
            newer = any(u != uuid and abs(tf - ta) <= self.window and tf >= first[uuid]
                        for u, tf in first.items())
            if newer:
                cnt['preempted'] += 1
                events.append((ta, robot, 'goal_preempted', uuid[:8]))
            elif final or t - ta > self.window:
                cnt['aborted'] += 1
                events.append((ta, robot, 'goal_aborted', uuid[:8]))
            else:
                keep.append((uuid, ta))
        self.pending[robot] = keep
        return events

    def tick(self, t: float) -> list:
        ev = []
        for robot in list(self.pending):
            ev += self._classify(robot, t)
        return ev

    def finalize(self, t: float) -> list:
        ev = []
        for robot in list(self.pending):
            ev += self._classify(robot, t, final=True)
        return ev

    def active(self, robot: str) -> bool:
        return any(c in ACTIVE_STATES for c in self.status.get(robot, {}).values())

    def done(self, robot: str) -> int:
        c = self.counts.get(robot, {})
        return sum(c.get(k, 0) for k in ('succeeded', 'preempted', 'canceled', 'aborted'))


@dataclass
class RobotFinish:
    hb_seen: bool = False
    armed: bool = False              # has participated
    last_hb: float | None = None
    finished: float | None = None
    mode: str = ''
    idle_since: float | None = None
    home: float | None = None
    lost: bool = False


class FinishTracker:
    """When a robot is done exploring.

    New code: the heartbeat goes from participating=true to false.
    Code without heartbeats (baselines): no active goal and not moving for
    idle_finish_sec after at least one goal; undone if a new goal starts.
    Home: finished, within home_radius of the start, still.
    """

    def __init__(self, idle_finish_sec: float = 30.0, home_radius: float = 0.5, hb_timeout: float = 5.0):
        self.idle_finish_sec, self.home_radius, self.hb_timeout = idle_finish_sec, home_radius, hb_timeout
        self.r = {}

    def get(self, robot: str) -> RobotFinish:
        return self.r.setdefault(robot, RobotFinish())

    def on_heartbeat(self, robot: str, participating: bool, t: float) -> list:
        f = self.get(robot)
        f.hb_seen, f.last_hb, f.lost = True, t, False
        if participating:
            f.armed = True
        elif f.armed and f.finished is None:
            f.finished, f.mode = t, 'heartbeat'
            return [(t, robot, 'finished', 'heartbeat')]
        return []

    def update(self, robot: str, t: float, moving: bool, active_goal: bool, dist_home: float,
               goals_done: int) -> list:
        f = self.get(robot)
        ev = []
        still = not moving and not active_goal
        f.idle_since = (f.idle_since if f.idle_since is not None else t) if still else None
        if f.hb_seen:
            if f.finished is None and not f.lost and f.last_hb is not None and t - f.last_hb > self.hb_timeout:
                f.lost = True
                ev.append((t, robot, 'heartbeat_lost', ''))
        else:
            if f.finished is None and goals_done > 0 and f.idle_since is not None \
                    and t - f.idle_since >= self.idle_finish_sec:
                f.finished, f.mode = f.idle_since, 'idle'
                ev.append((t, robot, 'finished', 'idle'))
            elif f.finished is not None and f.mode == 'idle' and active_goal:
                f.finished, f.mode, f.home = None, '', None
                ev.append((t, robot, 'resumed', ''))
        if f.finished is not None and f.home is None and still and dist_home <= self.home_radius:
            f.home = t
            ev.append((t, robot, 'home', ''))
        return ev


# ---------------------------------------------------------------------------
# Map quality
# ---------------------------------------------------------------------------

def project_map(grid: Grid, data: np.ndarray, res: float, ox: float, oy: float, oyaw: float = 0.0,
                occ_thresh: int = 65, free_thresh: int = 25) -> np.ndarray:
    """OccupancyGrid data (2D, row 0 = lowest y) -> state on the GT grid:
    -1 unknown, 0 free, 1 occupied."""
    out = np.full((grid.height, grid.width), -1, dtype=np.int8)
    h, w = data.shape
    rr, cc = np.mgrid[0:h, 0:w]
    lx, ly = (cc + 0.5) * res, (rr + 0.5) * res
    c, s = math.cos(oyaw), math.sin(oyaw)
    x, y = ox + c * lx - s * ly, oy + s * lx + c * ly
    col = np.rint((x - grid.x0) / grid.res).astype(np.int64)
    row = np.rint((y - grid.y0) / grid.res).astype(np.int64)
    state = np.full(data.shape, -1, dtype=np.int8)
    state[(data >= 0) & (data <= free_thresh)] = 0
    state[data >= occ_thresh] = 1
    ok = (row >= 0) & (row < grid.height) & (col >= 0) & (col < grid.width) & (state >= 0)
    out[row[ok], col[ok]] = state[ok]
    return out


def _box_mean(a: np.ndarray, k: int) -> np.ndarray:
    """Mean over a k x k window, mirror padding (like scipy's 'reflect')."""
    p = k // 2
    b = np.pad(a, p, mode='symmetric')
    s = np.cumsum(np.cumsum(b, axis=0), axis=1)
    s = np.pad(s, ((1, 0), (1, 0)))
    return (s[k:, k:] - s[:-k, k:] - s[k:, :-k] + s[:-k, :-k]) / (k * k)


def ssim(a: np.ndarray, b: np.ndarray, win: int = 7, data_range: float = 1.0) -> float:
    """Mean SSIM with a uniform window; same definition as skimage's default
    (sample covariance, border of win//2 excluded)."""
    a, b = a.astype(np.float64), b.astype(np.float64)
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    n = win * win
    cov = n / (n - 1.0)
    ua, ub = _box_mean(a, win), _box_mean(b, win)
    va = cov * (_box_mean(a * a, win) - ua * ua)
    vb = cov * (_box_mean(b * b, win) - ub * ub)
    vab = cov * (_box_mean(a * b, win) - ua * ub)
    s = ((2 * ua * ub + c1) * (2 * vab + c2)) / ((ua * ua + ub * ub + c1) * (va + vb + c2))
    p = win // 2
    return float(s[p:-p, p:-p].mean())


def shifted(a: np.ndarray, dr: int, dc: int) -> np.ndarray:
    """a moved by (dr, dc) cells, zero-filled."""
    out = np.zeros_like(a)
    h, w = a.shape
    out[max(0, dr):h - max(0, -dr), max(0, dc):w - max(0, -dc)] = \
        a[max(0, -dr):h - max(0, dr), max(0, -dc):w - max(0, dc)]
    return out


def best_shift(target: np.ndarray, moving: np.ndarray, max_cells: int, min_gain: float = 0.005) -> tuple:
    """Integer shift (drow, dcol) of `moving` that best overlaps `target`."""
    return best_shift_multi([(target, moving)], max_cells, min_gain)


def best_shift_multi(pairs: list, max_cells: int, min_gain: float = 0.005) -> tuple:
    """Integer shift (drow, dcol), |shift| <= max_cells, that maximizes the
    summed overlap of each moving layer (shifted) with its target layer,
    via FFT cross-correlation. Matching map walls to GT walls AND map free
    space to GT free space gives a unique optimum (walls alone can slide
    inside the wall thickness). Keeps (0, 0) unless another shift is better
    by more than min_gain of the moving cells, so noise gives no offset."""
    pad = max_cells
    h, w = pairs[0][0].shape
    shape = (h + 2 * pad, w + 2 * pad)
    corr = np.zeros(shape)
    total = 0.0
    for target, moving in pairs:
        t = np.zeros(shape)
        m = np.zeros(shape)
        t[pad:pad + h, pad:pad + w] = target
        m[pad:pad + h, pad:pad + w] = moving
        corr += np.real(np.fft.ifft2(np.fft.fft2(t) * np.conj(np.fft.fft2(m))))
        total += float(np.sum(moving))
    shifts = np.arange(-pad, pad + 1)
    window = corr[np.ix_(shifts % shape[0], shifts % shape[1])]
    i, j = np.unravel_index(int(np.argmax(window)), window.shape)
    if window[i, j] <= window[pad, pad] + min_gain * total:
        return 0, 0
    return int(shifts[i]), int(shifts[j])


class MapEvaluator:
    """Compares a projected robot map with the ground truth.

    coverage        known cells / explorable cells
    occ_precision   map walls within one cell of a GT wall, map as published
    align_shift_m   shift (dx, dy) that best aligns the map walls with GT (|.| <= max_shift);
                    nonzero = the whole map is offset (normal SLAM error is a few cm)
    occ_precision_aligned   occ_precision after that shift: wall quality without the offset
    false_free      map-free cells in the middle of a GT wall (one-cell tolerance)
    accuracy        known cells in the building that agree with GT (tolerances as above)
    ssim            free=1, wall=0, unknown=0.5 vs. GT, on the building bounding box
    """

    def __init__(self, occupied: np.ndarray, explorable: np.ndarray, res: float = 0.05, max_shift: float = 0.5):
        self.explorable = explorable
        self.occupied = occupied
        self.res = res
        self.max_shift_cells = int(round(max_shift / res))
        self.n = int(explorable.sum())
        self.near_wall = dilate_disk(occupied, 1.0)
        core = occupied.copy()                        # walls minus their outer layer
        h, w = occupied.shape
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                sh = np.zeros_like(occupied)
                sh[max(0, dr):h - max(0, -dr), max(0, dc):w - max(0, -dc)] = \
                    occupied[max(0, -dr):h - max(0, dr), max(0, -dc):w - max(0, dc)]
                core &= sh | ~self._in_bounds(h, w, dr, dc)
        self.wall_core = core
        self.region = explorable | (dilate_disk(explorable, 1.5) & occupied)
        rr, cc = np.nonzero(self.region)
        m = 5
        self.box = (max(0, rr.min() - m), min(h, rr.max() + m + 1), max(0, cc.min() - m), min(w, cc.max() + m + 1))
        self.gt_img = np.full(occupied.shape, 0.5)
        self.gt_img[explorable] = 1.0
        self.gt_img[self.region & occupied] = 0.0

    @staticmethod
    def _in_bounds(h, w, dr, dc):
        m = np.zeros((h, w), dtype=bool)
        m[max(0, dr):h - max(0, -dr), max(0, dc):w - max(0, -dc)] = True
        return m

    def evaluate(self, state: np.ndarray) -> dict:
        occ, free = state == 1, state == 0
        known = occ | free
        n_occ = int(occ.sum())
        good_occ = occ & self.near_wall
        good_free = free & ~self.wall_core
        k_reg = known & self.region
        img = np.full(state.shape, 0.5)
        img[free], img[occ] = 1.0, 0.0
        r0, r1, c0, c1 = self.box
        dr, dc = best_shift_multi([(self.occupied, occ.astype(float)), (self.explorable, free.astype(float))],
                                  self.max_shift_cells) if n_occ else (0, 0)
        aligned = float((shifted(occ, dr, dc) & self.near_wall).sum()) / n_occ if n_occ else 0.0
        return {
            'coverage': float((known & self.explorable).sum()) / self.n if self.n else 0.0,
            'occ_precision': float(good_occ.sum()) / n_occ if n_occ else 0.0,
            'align_shift_m': [round(dc * self.res, 3), round(dr * self.res, 3)],
            'occ_precision_aligned': aligned,
            'false_free_cells': int((free & self.wall_core).sum()),
            'accuracy': float(((good_occ | good_free) & k_reg).sum()) / int(k_reg.sum()) if k_reg.any() else 0.0,
            'ssim': ssim(img[r0:r1, c0:c1], self.gt_img[r0:r1, c0:c1]),
        }


# ---------------------------------------------------------------------------
# Communication, CPU, health
# ---------------------------------------------------------------------------

class CommsTracker:
    def __init__(self):
        self.topics = {}     # topic -> {'group', 'type', 'bytes', 'msgs'}
        self.window = {}     # group -> bytes since last sample

    def register(self, topic: str, group: str, type_name: str):
        self.topics.setdefault(topic, {'group': group, 'type': type_name, 'bytes': 0, 'msgs': 0})

    def add(self, topic: str, nbytes: int):
        d = self.topics[topic]
        d['bytes'] += nbytes
        d['msgs'] += 1
        self.window[d['group']] = self.window.get(d['group'], 0) + nbytes

    def take_window(self) -> dict:
        w, self.window = self.window, {}
        return w

    def group_totals(self) -> dict:
        out = {}
        for d in self.topics.values():
            g = out.setdefault(d['group'], {'bytes': 0, 'msgs': 0})
            g['bytes'] += d['bytes']
            g['msgs'] += d['msgs']
        return out


PROCESS_CATEGORIES = [
    ('exploration', r'frontier_detection|frontier_selection|frontier_auction|frontier_goal_sender|'
                    r'auction_clock|max_range_scan_filter'),
    ('slam', r'slam_toolbox'),
    ('nav2', r'controller_server|planner_server|bt_navigator|behavior_server|smoother_server|'
             r'waypoint_follower|velocity_smoother|collision_monitor|lifecycle_manager|docking_server|'
             r'route_server|component_container|nav2_'),
    ('gazebo', r'gz sim|gz-sim|gzserver|ruby.*\bgz\b'),
    ('bridge', r'parameter_bridge|ros_gz_bridge'),
    ('rviz', r'rviz2'),
    ('logger', r'metrics_logger'),
]
_NS = re.compile(r'__ns:=/?([A-Za-z0-9_]+)')


def classify_process(cmdline: str) -> tuple:
    """(category, robot) of a process from its command line. Robot is the
    namespace (e.g. 'robot1') or 'shared'; category 'other' if unknown."""
    cat = 'other'
    for name, pat in PROCESS_CATEGORIES:
        if re.search(pat, cmdline):
            cat = name
            break
    m = _NS.search(cmdline)
    return cat, (m.group(1) if m else 'shared')


class CpuTracker:
    """Aggregates per-process samples (cpu in % of one core, rss in bytes)."""

    def __init__(self):
        self.series = {}     # (category, robot) -> list of (cpu, rss)
        self.last = {}

    def add(self, samples: list):
        agg = {}
        for s in samples:
            key = classify_process(s['cmdline'])
            a = agg.setdefault(key, [0.0, 0])
            a[0] += s['cpu']
            a[1] += s['rss']
        for key, (cpu, rss) in agg.items():
            self.series.setdefault(key, []).append((cpu, rss))
        self.last = agg

    def latest_total(self, category: str | None = None) -> float:
        return float(sum(v[0] for (c, _), v in self.last.items() if category is None or c == category))

    def summary(self) -> dict:
        out = {}
        for (cat, robot), vals in sorted(self.series.items()):
            cpu = np.array([v[0] for v in vals])
            rss = np.array([v[1] for v in vals])
            out.setdefault(cat, {})[robot] = {
                'cpu_mean': round(float(cpu.mean()), 2), 'cpu_max': round(float(cpu.max()), 2),
                'rss_mb_mean': round(float(rss.mean()) / 1e6, 1), 'rss_mb_max': round(float(rss.max()) / 1e6, 1)}
        return out


class HealthTracker:
    """Real-time factor and clock stalls, from (sim, wall) samples."""

    def __init__(self, window: int = 5, stall_sec: float = 5.0):
        self.samples = deque(maxlen=window + 1)
        self.rtf_values = []
        self.stall_sec = stall_sec
        self.stalls = 0
        self._last_advance_wall = None
        self._last_sim = None
        self._stalled = False

    def update(self, sim: float, wall: float) -> list:
        ev = []
        self.samples.append((sim, wall))
        if len(self.samples) >= 2:
            (s0, w0), (s1, w1) = self.samples[0], self.samples[-1]
            if w1 > w0:
                self.rtf_values.append((s1 - s0) / (w1 - w0))
        if self._last_sim is None or sim > self._last_sim:
            self._last_sim, self._last_advance_wall, self._stalled = sim, wall, False
        elif not self._stalled and wall - self._last_advance_wall > self.stall_sec:
            self._stalled = True
            self.stalls += 1
            ev.append((sim, '', 'clock_stall', f'{wall - self._last_advance_wall:.1f}s'))
        return ev

    def rtf(self) -> float | None:
        return self.rtf_values[-1] if self.rtf_values else None


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------

DEFAULTS = {
    'sample_period': 1.0,        # s sim; timeseries row
    'map_eval_period': 10.0,     # s sim; map quality
    'sensor_range': 0.0,         # m; 0 = scan range_max. Set to slam_toolbox max_laser_range if smaller
    'room_entry_depth': 0.5,     # m past the doorway strip
    'idle_speed': 0.02,          # m/s
    'idle_finish_sec': 30.0,     # s; finish rule for robots without heartbeats
    'home_radius': 0.5,          # m
    'pose_timeout': 1.0,         # s; older poses are not used for coverage
    'hb_timeout': 5.0,           # s
    'robot_base_frame': 'base_footprint',
    'max_rays': 400,             # rays used for coverage (every k-th LiDAR ray); 0 = all
    'preempt_window': 0.5,       # s; abort within this of a new goal = preempted
    'map_max_shift': 0.5,        # m; search range for the map offset
}


@dataclass
class RobotState:
    name: str
    pose: tuple | None = None        # (x, y, yaw) of the base, world frame
    pose_t: float | None = None
    scan: ScanParams | None = None
    caster: RayCaster | None = None
    mount: Pose2 | None = None       # LiDAR in base frame
    static_tf: list = field(default_factory=list)
    map_state: np.ndarray | None = None
    map_raw: tuple | None = None      # (data, res, ox, oy, oyaw) of the latest map
    map_metrics: dict = field(default_factory=dict)
    map_metrics_t: float | None = None
    last_tick: float | None = None


class MetricsEngine:
    def __init__(self, layers: dict, params: dict | None = None):
        self.p = dict(DEFAULTS)
        self.p.update(params or {})
        self.layers = layers
        self.grid = layers['grid']
        self.coverage = Coverage(layers['explorable'])
        self.rooms = RoomTracker(self.grid, layers['labels'], layers['room_names'],
                                 [bool(s) for s in layers['room_shared']], self.p['room_entry_depth'])
        self.motion = MotionTracker(idle_speed=self.p['idle_speed'])
        self.goals = GoalTracker(self.p['preempt_window'])
        self.finish = FinishTracker(self.p['idle_finish_sec'], self.p['home_radius'], self.p['hb_timeout'])
        self.maps = MapEvaluator(layers['occupied'], layers['explorable'], self.grid.res, self.p['map_max_shift'])
        self.timing = {}         # component -> [calls, seconds]; logger self-profile
        self.comms = CommsTracker()
        self.cpu = CpuTracker()
        self.health = HealthTracker()
        self.robots = {}
        self.events = []
        self.rows = []
        self.warnings = []
        self.t_first = None
        self.t_last = None
        self._next_sample = None
        self._next_map_eval = None

    # --- inputs -------------------------------------------------------------

    def robot(self, name: str) -> RobotState:
        r = self.robots.get(name)
        if r is None:
            r = self.robots[name] = RobotState(name)
            self.events.append((self.t_last or 0.0, name, 'robot_added', ''))
        return r

    def on_pose(self, name: str, x: float, y: float, yaw: float, t: float):
        r = self.robot(name)
        r.pose, r.pose_t = (x, y, yaw), t

    def on_scan_info(self, name: str, scan: ScanParams):
        r = self.robot(name)
        if r.scan is None:
            r.scan = scan
            r.caster = RayCaster(self.grid, self.layers['occupied'], scan, self.p['sensor_range'],
                                 int(self.p['max_rays']))
            self._resolve_mount(r)

    def on_static_tf(self, name: str, transforms: list):
        r = self.robot(name)
        r.static_tf.extend(transforms)
        self._resolve_mount(r)

    def _resolve_mount(self, r: RobotState):
        if r.scan is None or r.mount is not None:
            return
        base, frame = self.p['robot_base_frame'], r.scan.frame_id
        for b, f in ((base, frame), (f'{r.name}/{base}', frame), (base, frame.split('/')[-1])):
            m = resolve_chain(r.static_tf, b, f)
            if m is not None:
                r.mount = m
                return

    def on_map(self, name: str, data: np.ndarray, res: float, ox: float, oy: float, oyaw: float = 0.0):
        self.robot(name).map_raw = (data, res, ox, oy, oyaw)

    def on_goal_status(self, name: str, statuses: list, t: float):
        self.events += self.goals.update(name, statuses, t)

    def on_heartbeat(self, name: str, participating: bool, t: float):
        self.robot(name)
        self.events += self.finish.on_heartbeat(name, participating, t)

    def on_comm(self, topic: str, nbytes: int):
        if topic in self.comms.topics:
            self.comms.add(topic, nbytes)

    def on_cpu(self, samples: list):
        self.cpu.add(samples)

    def on_clock(self, sim: float, wall: float):
        self.events += self.health.update(sim, wall)

    # --- periodic -----------------------------------------------------------

    def tick(self, t: float):
        """Call at the coverage rate (e.g. 5 Hz) with the current sim time."""
        if self.t_first is None:
            self.t_first = t
            self._next_sample = t
            self._next_map_eval = t + self.p['map_eval_period']
        self.t_last = t
        for r in self.robots.values():
            fresh = r.pose is not None and t - r.pose_t <= self.p['pose_timeout']
            if not fresh:
                continue
            x, y, yaw = r.pose
            dt = 0.0 if r.last_tick is None else t - r.last_tick
            r.last_tick = t
            if r.caster is not None:
                t_a = time.perf_counter()
                lp = Pose2(x, y, yaw).compose(r.mount) if r.mount else Pose2(x, y, yaw)
                rows, cols = r.caster.cast(lp.x, lp.y, lp.yaw)
                t_b = time.perf_counter()
                self.coverage.add(r.name, rows, cols, t)
                self.time_it('cast', t_b - t_a)
                self.time_it('coverage_add', time.perf_counter() - t_b)
            fin = self.finish.get(r.name)
            m = self.motion.update(r.name, x, y, t, count_idle=fin.finished is None and not self.goals.active(r.name))
            exploring = m.first_motion is not None and fin.finished is None
            self.events += self.rooms.update(r.name, x, y, t, dt, counting=exploring)
            self.events += self.finish.update(r.name, t, self.motion.moving(r.name), self.goals.active(r.name),
                                              math.hypot(x - m.home[0], y - m.home[1]), self.goals.done(r.name))
        self.events += self.goals.tick(t)
        # Fixed schedules (not t + period) so rows don't drift with tick jitter.
        if t >= self._next_map_eval - 1e-6:
            self._next_map_eval = _advance(self._next_map_eval, t, self.p['map_eval_period'])
            t_a = time.perf_counter()
            self.evaluate_maps(t)
            self.time_it('map_eval', time.perf_counter() - t_a)
        if t >= self._next_sample - 1e-6:
            self._next_sample = _advance(self._next_sample, t, self.p['sample_period'])
            t_a = time.perf_counter()
            self.rows.append(self._row(t))
            self.time_it('timeseries_row', time.perf_counter() - t_a)

    def time_it(self, name: str, seconds: float):
        c = self.timing.setdefault(name, [0, 0.0])
        c[0] += 1
        c[1] += seconds

    def evaluate_maps(self, t: float):
        for r in self.robots.values():
            if r.map_raw is None:
                continue
            data, res, ox, oy, oyaw = r.map_raw
            r.map_state = project_map(self.grid, data, res, ox, oy, oyaw)
            r.map_metrics, r.map_metrics_t = self.maps.evaluate(r.map_state), t

    # --- outputs ------------------------------------------------------------

    def t0(self) -> float | None:
        """First motion of any robot; falls back to the first tick."""
        fm = [m.first_motion for m in self.motion.r.values() if m.first_motion is not None]
        return min(fm) if fm else self.t_first

    def all_finished(self) -> bool:
        live = [n for n in self.robots if not self.finish.get(n).lost]
        return bool(live) and all(self.finish.get(n).finished is not None for n in live)

    def _row(self, t: float) -> dict:
        w = self.comms.take_window()
        row = {'t': round(t, 3), 'coverage': round(self.coverage.fraction(), 5),
               'overlap': round(self.coverage.overlap(), 5),
               'rtf': round(self.health.rtf(), 3) if self.health.rtf() is not None else '',
               'n_finished': sum(1 for n in self.robots if self.finish.get(n).finished is not None),
               'cpu_exploration': round(self.cpu.latest_total('exploration'), 1),
               'cpu_total': round(self.cpu.latest_total(), 1)}
        for g, b in sorted(w.items()):
            row[f'comm_Bps_{g}'] = round(b / self.p['sample_period'], 1)
        for n in sorted(self.robots):
            m = self.motion.r.get(n)
            pose = self.robots[n].pose                     # ground truth (Gazebo), world frame
            row[f'{n}_x'] = round(pose[0], 3) if pose else ''
            row[f'{n}_y'] = round(pose[1], 3) if pose else ''
            row[f'{n}_yaw'] = round(math.atan2(math.sin(pose[2]), math.cos(pose[2])), 3) if pose else ''
            row[f'{n}_seen'] = round(self.coverage.robot_fraction(n), 5)
            row[f'{n}_path'] = round(m.path, 3) if m else 0.0
            row[f'{n}_idle'] = round(m.idle, 1) if m else 0.0
            row[f'{n}_map_cov'] = round(self.robots[n].map_metrics.get('coverage', 0.0), 4)
        return row

    def status(self) -> dict:
        fm = [m.first_motion for m in self.motion.r.values() if m.first_motion is not None]
        return {'t': self.t_last, 't0': min(fm) if fm else None,      # t0 = first robot motion (None before)
                'coverage': round(self.coverage.fraction(), 4),
                'robots': sorted(self.robots), 'finished': sorted(n for n in self.robots
                                                                  if self.finish.get(n).finished is not None),
                'all_finished': self.all_finished(),
                'home': sorted(n for n in self.robots if self.finish.get(n).home is not None)}

    def summary(self) -> dict:
        t0 = self.t0()

        def rel(t):
            return None if t is None or t0 is None else round(t - t0, 3)

        t90 = self.coverage.time_to(0.90)
        per_robot = {}
        for n, r in sorted(self.robots.items()):
            m, f = self.motion.r.get(n), self.finish.get(n)
            per_robot[n] = {
                'seen_fraction': round(self.coverage.robot_fraction(n), 5),
                'path_m': round(m.path, 3) if m else 0.0,
                'idle_s': round(m.idle, 1) if m else 0.0,
                'goals': self.goals.counts.get(n, {'sent': 0, 'succeeded': 0, 'preempted': 0,
                                                   'canceled': 0, 'aborted': 0}),
                't_finished': rel(f.finished), 'finish_mode': f.mode or None, 't_home': rel(f.home),
                'heartbeat_lost': f.lost,
                'map': {k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.map_metrics.items()},
                'sensor': None if r.scan is None else {
                    'rays': r.scan.n_rays, 'rays_used': int(r.caster.rel.size), 'range_m': round(r.caster.range, 3),
                    'fov_deg': round(math.degrees(r.scan.angle_max - r.scan.angle_min), 1),
                    'mount': None if r.mount is None else [round(r.mount.x, 4), round(r.mount.y, 4),
                                                           round(r.mount.yaw, 4)]},
            }
        rooms = {}
        for i, name in enumerate(self.rooms.names, start=1):
            cells = self.layers['labels'] == i
            nc = int(cells.sum())
            rooms[name] = {
                'shared': bool(self.rooms.shared[i - 1]),
                'entered_by': sorted(self.rooms.entries[name]),
                'first_entry': {k: rel(v[0]) for k, v in sorted(self.rooms.entries[name].items())},
                'entries': {k: len(v) for k, v in sorted(self.rooms.entries[name].items())},
                'time_in_s': {k: round(v, 1) for k, v in sorted(self.rooms.time_in[name].items())},
                'seen_share': {k: round(float((m & cells).sum()) / nc, 4) for k, m in sorted(self.coverage.seen.items())
                               if nc},
            }
        comm = self.comms.group_totals()
        dur = None if t0 is None or self.t_last is None else self.t_last - t0
        rtf = self.health.rtf_values
        return {
            'world': str(self.layers.get('world_name', '')),
            'robots': sorted(self.robots),
            'duration_s': rel(self.t_last),
            't0_sim': t0,
            'all_finished': self.all_finished(),
            't_all_finished': rel(max(f for f in (self.finish.get(n).finished for n in self.robots)
                                      if f is not None)) if self.all_finished() else None,
            'coverage': {'final': round(self.coverage.fraction(), 5),
                         't50': rel(self.coverage.time_to(0.5)), 't90': rel(t90),
                         't95': rel(self.coverage.time_to(0.95)), 't99': rel(self.coverage.time_to(0.99)),
                         'explorable_m2': round(self.coverage.n * self.grid.res ** 2, 3)},
            'overlap': {'at_t90': round(self.coverage.overlap(t90), 5) if t90 is not None else None,
                        'final': round(self.coverage.overlap(), 5)},
            'rooms_multi_entered': self.rooms.multi_entered(),
            'n_rooms_multi_entered': len(self.rooms.multi_entered()),
            'per_robot': per_robot,
            'rooms': rooms,
            'comms': {'topics': self.comms.topics,
                      'groups': {g: dict(v, Bps=round(v['bytes'] / dur, 1) if dur else None) for g, v in comm.items()}},
            'cpu': self.cpu.summary(),
            'health': {'rtf_mean': round(float(np.mean(rtf)), 3) if rtf else None,
                       'rtf_min': round(float(np.min(rtf)), 3) if rtf else None,
                       'clock_stalls': self.health.stalls},
            'params': self.p,
            'logger_timing': {k: {'calls': v[0], 'total_s': round(v[1], 3),
                                  'mean_ms': round(1000 * v[1] / v[0], 3) if v[0] else 0.0}
                              for k, v in sorted(self.timing.items())},
            'warnings': self.warnings,
        }

    def write(self, out_dir: str, meta: dict | None = None, final: bool = False):
        """Write/overwrite all outputs. Safe to call periodically."""
        os.makedirs(out_dir, exist_ok=True)
        if final and self.t_last is not None:
            self.events += self.goals.finalize(self.t_last)
        s = self.summary()
        s['status'] = 'final' if final else 'partial'
        if meta:
            s['meta'] = meta
        _atomic_write(os.path.join(out_dir, 'summary.json'), json.dumps(s, indent=2, default=_json_default))
        cols = []
        for row in self.rows:
            cols += [k for k in row if k not in cols]
        t0 = self.t0()
        tmp = os.path.join(out_dir, 'timeseries.csv.tmp')
        with open(tmp, 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['t_rel'] + cols)
            for row in self.rows:
                w.writerow([round(row['t'] - t0, 3) if t0 is not None else ''] + [row.get(c, '') for c in cols])
        os.replace(tmp, os.path.join(out_dir, 'timeseries.csv'))
        tmp = os.path.join(out_dir, 'events.csv.tmp')
        with open(tmp, 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['t_sim', 't_rel', 'robot', 'event', 'detail'])
            for t, robot, ev, detail in self.events:
                w.writerow([round(t, 3), round(t - t0, 3) if t0 is not None else '', robot, ev, detail])
        os.replace(tmp, os.path.join(out_dir, 'events.csv'))
        if final:
            self._write_final_layers(out_dir)

    def _write_final_layers(self, out_dir: str):
        from PIL import Image  # only needed here
        names = sorted(self.coverage.seen)
        np.savez_compressed(os.path.join(out_dir, 'coverage_layers.npz'),
                            first_seen=self.coverage.first, second_seen=self.coverage.second,
                            robots=np.array(names), **{f'seen_{n}': self.coverage.seen[n] for n in names})
        img = coverage_image(self.layers, self.coverage, names)
        Image.fromarray(np.flipud(img), mode='RGB').save(os.path.join(out_dir, 'coverage.png'))
        os.makedirs(os.path.join(out_dir, 'maps'), exist_ok=True)
        for n, r in self.robots.items():
            if r.map_raw is not None:
                save_ros_map(os.path.join(out_dir, 'maps', f'{n}_map'), *r.map_raw)


ROBOT_COLORS = [(66, 133, 244), (234, 67, 53), (52, 168, 83), (251, 188, 5),
                (171, 71, 188), (0, 172, 193), (255, 112, 67), (124, 179, 66)]


def coverage_image(layers: dict, cov: Coverage, names: list) -> np.ndarray:
    """RGB (row 0 = lowest y): unseen light grey, seen by one robot in its
    color, seen by several dark grey, walls black."""
    h, w = layers['occupied'].shape
    img = np.full((h, w, 3), 230, dtype=np.uint8)
    img[~layers['explorable']] = (170, 170, 170)
    for i, n in enumerate(names):
        only = cov.seen[n] & (cov.count == 1) & layers['explorable']
        img[only] = ROBOT_COLORS[i % len(ROBOT_COLORS)]
    img[(cov.count >= 2) & layers['explorable']] = (90, 90, 90)
    img[layers['occupied']] = (0, 0, 0)
    return img


def save_ros_map(stem: str, data: np.ndarray, res: float, ox: float, oy: float, oyaw: float = 0.0):
    """Save an OccupancyGrid array (row 0 = lowest y) like map_saver (trinary)."""
    from PIL import Image
    import yaml
    img = np.full(data.shape, 205, dtype=np.uint8)
    img[(data >= 0) & (data <= 25)] = 254
    img[data >= 65] = 0
    Image.fromarray(np.flipud(img), mode='L').save(stem + '.pgm')
    with open(stem + '.yaml', 'w') as f:
        yaml.safe_dump({'image': os.path.basename(stem) + '.pgm', 'mode': 'trinary', 'resolution': float(res),
                        'origin': [float(ox), float(oy), float(oyaw)], 'negate': 0,
                        'occupied_thresh': 0.65, 'free_thresh': 0.196}, f, sort_keys=False)


def _advance(nxt: float, t: float, period: float) -> float:
    """Next slot of a fixed schedule after time t (skips missed slots)."""
    while nxt <= t + 1e-6:
        nxt += period
    return nxt


def _atomic_write(path: str, text: str):
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        f.write(text)
    os.replace(tmp, path)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)
