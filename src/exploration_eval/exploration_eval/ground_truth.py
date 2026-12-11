"""Ground truth for exploration worlds, built from the Gazebo SDF.

Pipeline: parse static collision shapes -> keep those that cross the LiDAR
scan height -> rasterize into a grid in the world frame (== global_odom) ->
flood-fill the explorable area from a seed -> label rooms from a hand-written
world config -> validate (closed building, door widths, leftover cells).

ROS-free on purpose: only numpy, PyYAML and Pillow (for images, see io).

Grid convention
  * cell (row, col) has its CENTER at (x0 + col*res, y0 + row*res), with
    x0 and y0 integer multiples of res. Row 0 is the lowest y (same as
    nav_msgs/OccupancyGrid data). Images are flipped only when written.
  * ROS map origin (lower-left corner of cell 0,0) = (x0 - res/2, y0 - res/2).
  * A cell is occupied when its center lies inside a shape (boundary
    included). With centers on multiples of res, a 0.15 m wall at a
    0.05 m resolution is exactly 3 cells thick and a 1.5 m door is 29
    free cells (1.45 m), i.e. half a cell is lost on each side.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from collections import deque
from dataclasses import dataclass, field

import numpy as np

EPS = 1e-6

# Label values in the label layer.
LABEL_NONE = -1      # not explorable (wall, outside, sealed)
LABEL_DOORWAY = 0    # explorable but in no room (door strips, gaps)


# ---------------------------------------------------------------------------
# SDF parsing
# ---------------------------------------------------------------------------

@dataclass
class Pose2D:
    """Planar pose plus height. Roll and pitch are tracked only to warn."""
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    yaw: float = 0.0
    tilted: bool = False

    def compose(self, child: 'Pose2D') -> 'Pose2D':
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return Pose2D(self.x + c * child.x - s * child.y,
                      self.y + s * child.x + c * child.y,
                      self.z + child.z,
                      self.yaw + child.yaw,
                      self.tilted or child.tilted)


@dataclass
class Shape:
    """A collision shape in world coordinates."""
    name: str           # model/link/collision path, for reports
    kind: str           # 'box' or 'cylinder'
    pose: Pose2D
    size: tuple         # box: (sx, sy, sz); cylinder: (radius, length)
    static: bool

    def z_range(self) -> tuple:
        half = self.size[2] / 2.0 if self.kind == 'box' else self.size[1] / 2.0
        return self.pose.z - half, self.pose.z + half

    def bbox(self) -> tuple:
        """Axis-aligned (xmin, xmax, ymin, ymax) of the footprint."""
        if self.kind == 'cylinder':
            r = self.size[0]
            return (self.pose.x - r, self.pose.x + r, self.pose.y - r, self.pose.y + r)
        hx, hy = self.size[0] / 2.0, self.size[1] / 2.0
        c, s = abs(math.cos(self.pose.yaw)), abs(math.sin(self.pose.yaw))
        ex, ey = c * hx + s * hy, s * hx + c * hy
        return (self.pose.x - ex, self.pose.x + ex, self.pose.y - ey, self.pose.y + ey)


@dataclass
class ParsedWorld:
    name: str
    shapes: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    unsupported: list = field(default_factory=list)   # names of shapes we could not rasterize


def _parse_pose(elem, warnings: list, where: str) -> Pose2D:
    if elem is None or elem.text is None or not elem.text.strip():
        return Pose2D()
    rel = elem.get('relative_to')
    if rel:
        warnings.append(f"{where}: pose relative_to='{rel}' is not supported; treated as relative to parent")
    vals = [float(v) for v in elem.text.split()]
    if len(vals) != 6:
        warnings.append(f"{where}: pose has {len(vals)} values (quaternion poses not supported); using zeros for the rest")
        vals = (vals + [0.0] * 6)[:6]
    x, y, z, roll, pitch, yaw = vals
    if elem.get('degrees', 'false').lower() == 'true':
        roll, pitch, yaw = (math.radians(a) for a in (roll, pitch, yaw))
    tilted = abs(roll) > 1e-9 or abs(pitch) > 1e-9
    if tilted:
        warnings.append(f"{where}: non-zero roll/pitch ignored (footprint may be wrong)")
    return Pose2D(x, y, z, yaw, tilted)


def _is_true(elem) -> bool:
    return elem is not None and (elem.text or '').strip().lower() in ('true', '1')


def _parse_model(model, parent: Pose2D, parent_static: bool, prefix: str, out: ParsedWorld):
    name = f"{prefix}{model.get('name', '?')}"
    pose = parent.compose(_parse_pose(model.find('pose'), out.warnings, name))
    static = parent_static or _is_true(model.find('static'))

    for link in model.findall('link'):
        lname = f"{name}/{link.get('name', '?')}"
        lpose = pose.compose(_parse_pose(link.find('pose'), out.warnings, lname))
        for col in link.findall('collision'):
            cname = f"{lname}/{col.get('name', '?')}"
            cpose = lpose.compose(_parse_pose(col.find('pose'), out.warnings, cname))
            geom = col.find('geometry')
            if geom is None or len(geom) == 0:
                continue
            g = geom[0]
            if g.tag == 'box':
                size = tuple(float(v) for v in g.find('size').text.split())
                out.shapes.append(Shape(cname, 'box', cpose, size, static))
            elif g.tag == 'cylinder':
                r = float(g.find('radius').text)
                length = float(g.find('length').text)
                out.shapes.append(Shape(cname, 'cylinder', cpose, (r, length), static))
            elif g.tag == 'plane':
                pass  # ground plane: never an obstacle at scan height
            else:
                out.unsupported.append(f"{cname} ({g.tag})")

    for nested in model.findall('model'):
        _parse_model(nested, pose, static, f"{name}::", out)

    if not static:
        out.warnings.append(f"{name}: model is not static; rasterized at its initial pose")


def parse_sdf(path: str) -> ParsedWorld:
    root = ET.parse(path).getroot()
    world = root.find('world')
    if world is None:
        raise ValueError(f"{path}: no <world> element")
    out = ParsedWorld(name=world.get('name', ''))
    for model in world.findall('model'):
        _parse_model(model, Pose2D(), False, '', out)
    for inc in world.findall('include'):
        uri = inc.findtext('uri', default='?')
        out.unsupported.append(f"<include> {uri}")
    return out


# ---------------------------------------------------------------------------
# Grid and rasterization
# ---------------------------------------------------------------------------

@dataclass
class Grid:
    res: float
    x0: float     # x of the center of column 0
    y0: float     # y of the center of row 0
    width: int    # columns
    height: int   # rows

    @property
    def origin(self) -> tuple:
        """ROS map origin: lower-left corner of cell (0, 0)."""
        return (self.x0 - self.res / 2.0, self.y0 - self.res / 2.0)

    def xs(self) -> np.ndarray:
        return self.x0 + np.arange(self.width) * self.res

    def ys(self) -> np.ndarray:
        return self.y0 + np.arange(self.height) * self.res

    def cell_of(self, x: float, y: float) -> tuple:
        """(row, col) of the cell whose center is nearest to (x, y)."""
        return (int(round((y - self.y0) / self.res)), int(round((x - self.x0) / self.res)))

    def inside(self, row: int, col: int) -> bool:
        return 0 <= row < self.height and 0 <= col < self.width


def make_grid(shapes: list, res: float, margin: float) -> Grid:
    if not shapes:
        raise ValueError("no shapes to rasterize")
    boxes = np.array([s.bbox() for s in shapes])
    xmin, xmax = boxes[:, 0].min() - margin, boxes[:, 1].max() + margin
    ymin, ymax = boxes[:, 2].min() - margin, boxes[:, 3].max() + margin
    i0, i1 = math.floor(xmin / res), math.ceil(xmax / res)
    j0, j1 = math.floor(ymin / res), math.ceil(ymax / res)
    return Grid(res, i0 * res, j0 * res, i1 - i0 + 1, j1 - j0 + 1)


def shapes_at_height(shapes: list, scan_height: float) -> tuple:
    """Split shapes into (crossing the scan plane, not crossing)."""
    keep, skip = [], []
    for s in shapes:
        lo, hi = s.z_range()
        (keep if lo - EPS <= scan_height <= hi + EPS else skip).append(s)
    return keep, skip


def _window(grid: Grid, bbox: tuple) -> tuple:
    c0 = max(0, math.floor((bbox[0] - grid.x0) / grid.res) - 1)
    c1 = min(grid.width - 1, math.ceil((bbox[1] - grid.x0) / grid.res) + 1)
    r0 = max(0, math.floor((bbox[2] - grid.y0) / grid.res) - 1)
    r1 = min(grid.height - 1, math.ceil((bbox[3] - grid.y0) / grid.res) + 1)
    return r0, r1, c0, c1


def _points_in_shape(shape: Shape, px: np.ndarray, py: np.ndarray) -> np.ndarray:
    dx, dy = px - shape.pose.x, py - shape.pose.y
    if shape.kind == 'cylinder':
        return dx * dx + dy * dy <= (shape.size[0] + EPS) ** 2
    c, s = math.cos(shape.pose.yaw), math.sin(shape.pose.yaw)
    lx, ly = c * dx + s * dy, -s * dx + c * dy
    return (np.abs(lx) <= shape.size[0] / 2.0 + EPS) & (np.abs(ly) <= shape.size[1] / 2.0 + EPS)


def rasterize(grid: Grid, shapes: list) -> tuple:
    """Return (occupied bool array, list of shapes that needed the thin fallback)."""
    occ = np.zeros((grid.height, grid.width), dtype=bool)
    xs, ys = grid.xs(), grid.ys()
    thin = []
    for s in shapes:
        r0, r1, c0, c1 = _window(grid, s.bbox())
        px, py = np.meshgrid(xs[c0:c1 + 1], ys[r0:r1 + 1])
        hit = _points_in_shape(s, px, py)
        if hit.any():
            occ[r0:r1 + 1, c0:c1 + 1] |= hit
            continue
        # Thinner than a cell: no center falls inside. Sample the shape
        # densely and mark the cells that contain the samples, so thin
        # objects are never lost.
        thin.append(s.name)
        step = grid.res / 4.0
        b = s.bbox()
        sx = np.arange(b[0], b[1] + step, step)
        sy = np.arange(b[2], b[3] + step, step)
        qx, qy = np.meshgrid(sx, sy)
        inside = _points_in_shape(s, qx, qy)
        for x, y in zip(qx[inside], qy[inside]):
            r, c = grid.cell_of(x, y)
            if grid.inside(r, c):
                occ[r, c] = True
    return occ, thin


# ---------------------------------------------------------------------------
# Connectivity helpers (no scipy)
# ---------------------------------------------------------------------------

_N4 = ((1, 0), (-1, 0), (0, 1), (0, -1))


def flood_fill(passable: np.ndarray, seed: tuple) -> np.ndarray:
    """4-connected flood fill over `passable` from seed (row, col)."""
    out = np.zeros_like(passable, dtype=bool)
    if not passable[seed]:
        return out
    h, w = passable.shape
    q = deque([seed])
    out[seed] = True
    while q:
        r, c = q.popleft()
        for dr, dc in _N4:
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w and passable[nr, nc] and not out[nr, nc]:
                out[nr, nc] = True
                q.append((nr, nc))
    return out


def components(mask: np.ndarray) -> tuple:
    """4-connected components. Returns (int32 label array, 0 = background; count)."""
    lab = np.zeros(mask.shape, dtype=np.int32)
    n = 0
    for r, c in zip(*np.nonzero(mask)):
        if lab[r, c]:
            continue
        n += 1
        lab[flood_fill(mask & (lab == 0), (r, c))] = n
    return lab, n


def dilate_disk(mask: np.ndarray, radius_cells: float) -> np.ndarray:
    """Binary dilation with a disk (cells whose center distance <= radius)."""
    out = mask.copy()
    k = int(math.floor(radius_cells))
    h, w = mask.shape
    for dr in range(-k, k + 1):
        for dc in range(-k, k + 1):
            if (dr == 0 and dc == 0) or dr * dr + dc * dc > radius_cells * radius_cells + EPS:
                continue
            src = mask[max(0, -dr):h - max(0, dr), max(0, -dc):w - max(0, dc)]
            out[max(0, dr):h - max(0, -dr), max(0, dc):w - max(0, -dc)] |= src
    return out


# ---------------------------------------------------------------------------
# Rooms
# ---------------------------------------------------------------------------

def label_rooms(grid: Grid, explorable: np.ndarray, rooms: list, margin: float) -> tuple:
    """Assign explorable cells to rooms.

    rooms: list of dicts with 'name' and 'rects' ([xmin, xmax, ymin, ymax], ...).
    A cell belongs to a room if its center is STRICTLY inside one of the
    room's rectangles shrunk by `margin` (half a wall). Cells in no room
    (door strips) get LABEL_DOORWAY. Label k (k >= 1) is rooms[k-1].

    Returns (labels int16 array, list of overlap warnings).
    """
    labels = np.full(explorable.shape, LABEL_NONE, dtype=np.int16)
    labels[explorable] = LABEL_DOORWAY
    px, py = np.meshgrid(grid.xs(), grid.ys())
    warnings = []
    for k, room in enumerate(rooms, start=1):
        m = np.zeros(explorable.shape, dtype=bool)
        for xmin, xmax, ymin, ymax in room['rects']:
            m |= ((px > xmin + margin + EPS) & (px < xmax - margin - EPS) &
                  (py > ymin + margin + EPS) & (py < ymax - margin - EPS))
        m &= explorable
        clash = m & (labels > 0)
        if clash.any():
            others = sorted({rooms[i - 1]['name'] for i in np.unique(labels[clash])})
            warnings.append(f"room '{room['name']}' overlaps {others} on {int(clash.sum())} cells; first room kept")
            m &= ~clash
        labels[m] = k
    return labels, warnings


def doorway_report(grid: Grid, labels: np.ndarray, rooms: list, max_area: float,
                   max_notch_area: float) -> tuple:
    """Classify leftover (unlabeled explorable) components. Modifies `labels`.

    * touches >= 2 regions: a doorway strip; flagged if larger than max_area
    * touches 1 region and is tiny (<= max_notch_area): a notch where two
      walls don't quite meet; merged into that region
    * anything else means a room rectangle is wrong: flagged

    Returns (doorway list, problems, number of merged notches).
    """
    comp, n = components(labels == LABEL_DOORWAY)
    names = ['doorway'] + [r['name'] for r in rooms]
    h, w = labels.shape
    report, problems, merged = [], [], 0
    for i in range(1, n + 1):
        cells = comp == i
        touch = set()
        for dr, dc in _N4:
            shifted = np.zeros_like(cells)
            shifted[max(0, dr):h - max(0, -dr), max(0, dc):w - max(0, -dc)] = \
                cells[max(0, -dr):h - max(0, dr), max(0, -dc):w - max(0, dc)]
            touch |= {int(v) for v in np.unique(labels[shifted]) if v > 0}
        area = float(cells.sum()) * grid.res ** 2
        rr, cc = np.nonzero(cells)
        center = [round(float(grid.x0 + cc.mean() * grid.res), 3),
                  round(float(grid.y0 + rr.mean() * grid.res), 3)]
        connects = sorted(names[t] for t in touch)
        if len(touch) == 1 and area <= max_notch_area + EPS:
            labels[cells] = next(iter(touch))
            merged += 1
            continue
        if len(touch) >= 2 and area <= max_area:
            report.append({'center': center, 'area_m2': round(area, 4), 'connects': connects})
            continue
        problems.append(f"unlabeled area at {center} ({area:.2f} m^2) touches {connects}: "
                        f"check the room rectangles")
    return report, problems, merged


def measure_gap(grid: Grid, free: np.ndarray, center: tuple, axis: str) -> float:
    """Width of the free run through `center` along `axis` ('x' or 'y'), in metres."""
    r, c = grid.cell_of(*center)
    if not grid.inside(r, c) or not free[r, c]:
        return 0.0
    dr, dc = (0, 1) if axis == 'x' else (1, 0)
    n = 1
    for sign in (1, -1):
        rr, cc = r + sign * dr, c + sign * dc
        while grid.inside(rr, cc) and free[rr, cc]:
            n += 1
            rr += sign * dr
            cc += sign * dc
    return n * grid.res


# ---------------------------------------------------------------------------
# Top level
# ---------------------------------------------------------------------------

@dataclass
class GroundTruth:
    grid: Grid
    world_name: str
    occupied: np.ndarray      # bool
    explorable: np.ndarray    # bool: free and connected to the seed
    navigable: np.ndarray     # bool: robot center can be here and reach the seed
    labels: np.ndarray        # int16: LABEL_NONE, LABEL_DOORWAY or room index (1-based)
    room_names: list
    room_shared: list         # bool per room (e.g. corridors)
    stats: dict
    errors: list              # validation failures
    warnings: list


def build(sdf_path: str, config: dict) -> GroundTruth:
    res = float(config.get('resolution', 0.05))
    scan_h = float(config.get('scan_height', 0.18))
    robot_r = float(config.get('robot_radius', 0.125))
    margin = float(config.get('boundary_margin', 0.075))
    max_door_area = float(config.get('max_doorway_area', 1.0))
    rooms = config.get('rooms', [])
    errors, warnings = [], []

    world = parse_sdf(sdf_path)
    warnings += world.warnings
    if world.unsupported:
        errors.append(f"unsupported geometry, ground truth would be incomplete: {world.unsupported}")
    expected_name = config.get('world_name')
    if expected_name and expected_name != world.name:
        errors.append(f"SDF world name '{world.name}' != config world_name '{expected_name}'")

    shapes, skipped = shapes_at_height(world.shapes, scan_h)
    grid = make_grid(world.shapes, res, margin=float(config.get('grid_margin', 0.5)))
    occupied, thin = rasterize(grid, shapes)
    if thin:
        warnings.append(f"thin shapes rasterized by sampling: {thin}")

    # Explorable: free cells connected to the seed. If the fill reaches the
    # grid border, the building is not closed and coverage is meaningless.
    seed_xy = tuple(config['explore_seed'])
    seed = grid.cell_of(*seed_xy)
    free = ~occupied
    if not grid.inside(*seed) or occupied[seed]:
        raise ValueError(f"explore_seed {seed_xy} is outside the grid or inside an obstacle")
    explorable = flood_fill(free, seed)
    if explorable[0, :].any() or explorable[-1, :].any() or explorable[:, 0].any() or explorable[:, -1].any():
        errors.append("explorable area reaches the grid border: the building is not closed")

    # Navigable: cells where the robot center fits (clearance > robot radius)
    # and that connect to the seed.
    blocked = dilate_disk(occupied, robot_r / res)
    navigable = flood_fill(~blocked, seed) if not blocked[seed] else np.zeros_like(free)
    if not navigable.any():
        errors.append(f"explore_seed {seed_xy} has less than robot_radius clearance")

    labels, overlap_w = label_rooms(grid, explorable, rooms, margin)
    errors += overlap_w
    if rooms:
        door_components, door_problems, notches = doorway_report(
            grid, labels, rooms, max_door_area, float(config.get('max_notch_area', 0.05)))
        errors += door_problems
    else:
        door_components, notches = [], 0
        warnings.append("no rooms configured: room labels and room metrics are disabled")

    cell_a = res * res
    room_stats = {}
    for k, room in enumerate(rooms, start=1):
        m = labels == k
        room_stats[room['name']] = {
            'explorable_m2': round(float(m.sum()) * cell_a, 3),
            'navigable_m2': round(float((m & navigable).sum()) * cell_a, 3),
            'shared': bool(room.get('shared', False)),
        }
        if not m.any():
            errors.append(f"room '{room['name']}' has no explorable cells (rectangle wrong or room sealed)")
        elif not (m & navigable).any():
            errors.append(f"room '{room['name']}' is not reachable by the robot (doors narrower than the robot?)")

    door_checks = []
    for d in config.get('door_checks', []):
        width = measure_gap(grid, free, tuple(d['center']), d['axis'])
        expected = float(d['width'])
        ok = abs(width - expected) <= res + EPS
        door_checks.append({'name': d['name'], 'center': list(d['center']), 'axis': d['axis'],
                            'expected_m': expected, 'measured_m': round(width, 3), 'ok': ok})
        if not ok:
            errors.append(f"door '{d['name']}': measured {width:.2f} m, expected {expected:.2f} m")

    stats = {
        'world_name': world.name,
        'resolution': res,
        'grid': {'width': grid.width, 'height': grid.height, 'origin': [round(v, 6) for v in grid.origin]},
        'scan_height': scan_h,
        'robot_radius': robot_r,
        'explore_seed': list(seed_xy),
        'shapes': {'rasterized': len(shapes), 'below_or_above_scan': [s.name for s in skipped]},
        'explorable_m2': round(float(explorable.sum()) * cell_a, 3),
        'navigable_m2': round(float(navigable.sum()) * cell_a, 3),
        'doorway_m2': round(float((labels == LABEL_DOORWAY).sum()) * cell_a, 3),
        'rooms': room_stats,
        'doorway_components': door_components,
        'notches_merged': notches,
        'door_checks': door_checks,
    }
    return GroundTruth(grid, world.name, occupied, explorable, navigable, labels,
                       [r['name'] for r in rooms], [bool(r.get('shared', False)) for r in rooms],
                       stats, errors, warnings)
