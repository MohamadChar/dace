"""World templates for gen_world: a few numbers -> Layout.

Real-world dimensions (sources in the thesis's evaluation chapter):
  hospital    patient room ~27 m^2 (292 ft^2, generic inpatient unit program),
              2.4 m corridor (bed traffic), bed 1.0 x 2.1 m
  university  area per seat: lecture hall 16-18 ft^2, classroom 18-20 ft^2,
              seminar room 25-30 ft^2 (UConn space standards)
  warehouse   reach-truck aisles 8-10 ft (2.4-3 m); back-to-back pallet racks
              2 x 1.1 m deep

Every layout is fixed (no randomness): one building per world type; runs
differ only by the seeded start poses.

Conventions: walls 0.15 m on centre lines (multiples of 0.05 m), doors
>= 1.0 m, furniture either flush against a wall (no hidden gap) or free
standing with >= 0.8 m around it, every box crosses the LiDAR plane.
"""

from __future__ import annotations

from .world_gen import WALL_T, Box, Door, Layout, Room

HALF_T = WALL_T / 2

BED = (0.30, 0.55, 0.75)
DESK = (0.55, 0.35, 0.18)
SHELF = (0.45, 0.30, 0.15)
RACK = (0.85, 0.45, 0.10)
PALLET = (0.60, 0.45, 0.25)
PILLAR = (0.60, 0.60, 0.60)


def _rect_walls(xmin, xmax, ymin, ymax) -> list:
    return [(xmin, ymin, xmax, ymin), (xmin, ymax, xmax, ymax),
            (xmin, ymin, xmin, ymax), (xmax, ymin, xmax, ymax)]


# ---------------------------------------------------------------------------
# Hospital ward: double-loaded corridor, 28 patient rooms, central core
# ---------------------------------------------------------------------------

def hospital(rooms_per_wing: int = 7, room_w: float = 4.0, room_d: float = 6.8,
             corridor_w: float = 2.4, core_w: float = 12.0, door_w: float = 1.2,
             lobby_opening: float = 3.0) -> Layout:
    half = rooms_per_wing * room_w + core_w / 2
    cy = corridor_w / 2
    yn = cy + room_d
    walls = _rect_walls(-half, half, -yn, yn)
    walls += [(-half, cy, half, cy), (-half, -cy, half, -cy)]

    # Room boundaries along x: west wing, core, east wing
    west = [-half + k * room_w for k in range(rooms_per_wing + 1)]          # ... -core_w/2
    east = [core_w / 2 + k * room_w for k in range(rooms_per_wing + 1)]     # core_w/2 ... half
    for x in west[1:] + east[:-1]:
        walls += [(x, cy, x, yn), (x, -yn, x, -cy)]
    support_w = core_w / 3
    for k in (1, 2):
        x = -core_w / 2 + k * support_w
        walls.append((x, -yn, x, -cy))

    rooms = [Room('corridor', [[-half, half, -cy, cy]], shared=True)]
    doors, boxes = [], []
    patient_x0 = west[:-1] + east[:-1]
    for side, (y0, y1, ydoor, yback) in (('N', (cy, yn, cy, yn)), ('S', (-yn, -cy, -cy, -yn))):
        for i, x0 in enumerate(patient_x0, start=1):
            name = f'{side}{i:02d}'
            rooms.append(Room(name, [[x0, x0 + room_w, y0, y1]]))
            doors.append(Door(name, (x0 + 1.0, ydoor), 'x', door_w))
            if i % 2 == 0:                       # a bed in every second room, head against the outer wall
                sgn = 1 if side == 'N' else -1
                boxes.append(Box(f'bed_{name}', (x0 + room_w / 2, yback - sgn * (HALF_T + 1.05)),
                                 (1.0, 2.1), 0.6, BED))
    for k, name in enumerate(('U1_clean_utility', 'U2_staff_room', 'U3_soiled_utility')):
        x0 = -core_w / 2 + k * support_w
        rooms.append(Room(name, [[x0, x0 + support_w, -yn, -cy]]))
        doors.append(Door(name, (x0 + support_w / 2, -cy), 'x', door_w))
    boxes.append(Box('shelf_U1', (-core_w / 2 + support_w / 2, -yn + HALF_T + 0.25), (2.0, 0.5), 1.8, SHELF))
    rooms.append(Room('lobby', [[-core_w / 2, core_w / 2, cy, yn]]))
    doors.append(Door('lobby', (0.0, cy), 'x', lobby_opening))
    boxes.append(Box('nurse_station', (0.0, cy + 4.4), (3.0, 0.8), 1.0, DESK))

    return Layout(
        key='world4_hospital_ward', world_name='hospital_ward',
        title=f'Hospital ward {2 * half:.0f} x {2 * yn:.0f} m',
        description=[
            f'Double-loaded corridor ({corridor_w} m) with {2 * len(patient_x0)} patient rooms '
            f'({room_w} x {room_d} m, door {door_w} m),',
            'central core: lobby with nurse station (start area, 3 m opening) and 3 support rooms.',
            'Furniture: a bed in every second patient room, nurse station, one shelf.'],
        bounds=(-half, half, -yn, yn), walls=walls, doors=doors, rooms=rooms, boxes=boxes,
        start_rects=[[-5.0, 5.0, cy + 0.8, cy + 3.3]], explore_seed=(0.0, cy + 1.8), target_m2=1000.0,
        params=dict(rooms_per_wing=rooms_per_wing, room_w=room_w, room_d=room_d, corridor_w=corridor_w,
                    core_w=core_w, door_w=door_w, lobby_opening=lobby_opening))


# ---------------------------------------------------------------------------
# University floor: ring corridor, 2 lecture halls, classrooms, seminar rooms, atrium
# ---------------------------------------------------------------------------

def university(width: float = 46.0, depth: float = 32.0, band: float = 9.0,
               corridor_w: float = 3.0) -> Layout:
    hx, hy = width / 2, depth / 2
    y_sc = -hy + band                  # south rooms | south corridor
    y_cs = y_sc + corridor_w           # south corridor | central block
    y_nc = hy - band                   # north corridor | north rooms
    y_cn = y_nc - corridor_w           # central block | north corridor
    x_leg = hx - corridor_w            # central block spans [-x_leg, x_leg]

    walls = _rect_walls(-hx, hx, -hy, hy)
    walls += [(-hx, y_sc, hx, y_sc), (-hx, y_nc, hx, y_nc)]
    walls += _rect_walls(-x_leg, x_leg, y_cs, y_cn)
    walls.append((0.0, y_nc, 0.0, hy))                                  # lecture hall divider
    south = [-hx, -14.0, -9.0, 0.0, 9.0, 14.0, hx]
    for x in south[1:-1]:
        walls.append((x, -hy, x, y_sc))
    central = [-x_leg, -11.0, -5.5, 5.5, 11.0, x_leg]
    for x in central[1:-1]:
        walls.append((x, y_cs, x, y_cn))

    rooms = [Room('corridor', [[-hx, hx, y_sc, y_cs], [-hx, hx, y_cn, y_nc],
                               [-hx, -x_leg, y_sc, y_nc], [x_leg, hx, y_sc, y_nc]], shared=True)]
    doors, boxes = [], []

    for name, x0, x1, dxs in (('LH_A', -hx, 0.0, (-17.0, -6.0)), ('LH_B', 0.0, hx, (6.0, 17.0))):
        rooms.append(Room(name, [[x0, x1, y_nc, hy]]))
        for k, dx in enumerate(dxs, start=1):
            doors.append(Door(f'{name}_{k}', (dx, y_nc), 'x', 1.5))
        xw = x0 + HALF_T + 0.4 if x0 < 0 else x1 - HALF_T - 0.4         # lectern against the side wall
        boxes.append(Box(f'lectern_{name}', (xw, (y_nc + hy) / 2), (0.8, 2.0), 0.9, DESK))

    kinds = ['CR1', 'SR1', 'CR2', 'CR3', 'SR2', 'CR4']
    for name, x0, x1 in zip(kinds, south[:-1], south[1:]):
        rooms.append(Room(name, [[x0, x1, -hy, y_sc]]))
        cx = (x0 + x1) / 2
        doors.append(Door(name, (cx, y_sc), 'x', 1.0 if name.startswith('SR') else 1.2))
        if name.startswith('CR'):        # teacher's desk against the outer wall
            boxes.append(Box(f'desk_{name}', (cx, -hy + HALF_T + 0.35), (1.4, 0.7), 0.75, DESK))
        else:                            # seminar table in the middle
            boxes.append(Box(f'table_{name}', (cx, (-hy + y_sc) / 2), (1.2, 2.4), 0.75, DESK))

    c_rooms = [('CR5', y_cs), ('SR3', y_cn), ('atrium', None), ('SR4', y_cs), ('CR6', y_cn)]
    for (name, ydoor), x0, x1 in zip(c_rooms, central[:-1], central[1:]):
        rooms.append(Room(name, [[x0, x1, y_cs, y_cn]]))
        cx = (x0 + x1) / 2
        if name == 'atrium':
            doors += [Door('atrium_N', (0.0, y_cn), 'x', 3.0), Door('atrium_S', (0.0, y_cs), 'x', 3.0)]
            boxes += [Box('pillar_W', (-3.5, 0.0), (0.5, 0.5), 2.0, PILLAR),
                      Box('pillar_E', (3.5, 0.0), (0.5, 0.5), 2.0, PILLAR)]
            continue
        doors.append(Door(name, (cx, ydoor), 'x', 1.0 if name.startswith('SR') else 1.2))
        if name == 'CR5':
            boxes.append(Box('desk_CR5', (x0 + HALF_T + 0.35, 0.0), (0.7, 1.4), 0.75, DESK))
        elif name == 'CR6':
            boxes.append(Box('desk_CR6', (x1 - HALF_T - 0.35, 0.0), (0.7, 1.4), 0.75, DESK))
        else:
            boxes.append(Box(f'table_{name}', (cx, 0.0), (1.2, 2.4), 0.75, DESK))

    return Layout(
        key='world5_university_floor', world_name='university_floor',
        title=f'University floor {width:.0f} x {depth:.0f} m',
        description=[
            f'Ring corridor ({corridor_w} m) around a central block; atrium (start area) with two '
            '3 m openings,',
            'so there are several routes. North: 2 lecture halls (~200 m^2, 2 doors each). South: 4 classrooms',
            '(~80 m^2) and 2 seminar rooms (~45 m^2). Central block: 2 classrooms, 2 seminar rooms.',
            'Furniture: one desk/table/lectern per room, 2 pillars in the atrium.'],
        bounds=(-hx, hx, -hy, hy), walls=walls, doors=doors, rooms=rooms, boxes=boxes,
        start_rects=[[-2.8, 2.8, -2.6, 2.6]], explore_seed=(0.0, 0.0), target_m2=1400.0,
        params=dict(width=width, depth=depth, band=band, corridor_w=corridor_w))


# ---------------------------------------------------------------------------
# Warehouse: 2 blocks of pallet racks, aisles as rooms, staging area, office
# ---------------------------------------------------------------------------

def warehouse(n_racks: int = 8, aisle: float = 3.0, rack_d: float = 2.2, rack_len: float = 18.0,
              perimeter: float = 3.0, cross: float = 4.0, staging: float = 16.5) -> Layout:
    storage_w = n_racks * (aisle + rack_d)
    width = storage_w + staging
    depth = 2 * perimeter + 2 * rack_len + cross
    x0, x1 = -width / 2, width / 2
    y0, y1 = -depth / 2, depth / 2
    walls = _rect_walls(x0, x1, y0, y1)

    # Office block in the north-east corner (office 8 x 6 m, break room 4 x 6 m)
    xo, yo, xb = x1 - 12.0, y1 - 6.0, x1 - 4.0
    walls += [(xo, yo, x1, yo), (xo, yo, xo, y1), (xb, yo, xb, y1)]
    doors = [Door('office', (xo + 2.0, yo), 'x', 1.0), Door('break_room', (xb + 2.0, yo), 'x', 1.0)]

    # Racks: aisle, rack, aisle, rack, ... (the last rack borders the staging area)
    blocks = {'A': (y0 + perimeter, y0 + perimeter + rack_len),          # south block
              'B': (y1 - perimeter - rack_len, y1 - perimeter)}          # north block
    rc = []                                                              # rack centre lines
    boxes = []
    for k in range(n_racks):
        rx0 = x0 + (k + 1) * aisle + k * rack_d
        rc.append(rx0 + rack_d / 2)
        for b, (ya, yb) in blocks.items():
            boxes.append(Box(f'rack_{b}{k + 1}', (rx0 + rack_d / 2, (ya + yb) / 2), (rack_d, rack_len), 2.0, RACK))

    # Aisles are rooms. Their ends are 0.5 m inside the rack ends, so each aisle's
    # boundary with the open floor is a short strip (a "doorway") between two racks.
    rooms = []
    open_floor = [[x0, x1, y0, blocks['A'][0] + 0.5],                    # south perimeter aisle
                  [x0, x1, blocks['A'][1] - 0.5, blocks['B'][0] + 0.5],  # cross aisle
                  [x0, xo, blocks['B'][1] - 0.5, y1],                    # north perimeter aisle
                  [rc[-1], x1, y0, yo],                                  # staging area
                  [rc[-1], xo, yo - 1.0, y1]]                            # staging, west of the office
    rooms.append(Room('open_floor', open_floor, shared=True))
    for b, (ya, yb) in blocks.items():
        for i in range(n_racks):
            xa = x0 if i == 0 else rc[i - 1]
            rooms.append(Room(f'{b}{i + 1}', [[xa, rc[i], ya + 0.5, yb - 0.5]]))
    rooms += [Room('office', [[xo, xb, yo, y1]]), Room('break_room', [[xb, x1, yo, y1]])]

    xs = rc[-1] + rack_d / 2                                             # staging area starts here
    boxes += [Box('pallet_1', (x1 - 4.0, y0 + 7.0), (1.2, 1.2), 1.0, PALLET),
              Box('pallet_2', (x1 - 4.0, y0 + 11.0), (1.2, 1.2), 1.0, PALLET),
              Box('pallet_3', (x1 - 8.0, y0 + 7.0), (1.2, 1.2), 1.0, PALLET),
              Box('desk_office', (xo + 5.0, y1 - HALF_T - 0.35), (1.6, 0.7), 0.75, DESK)]
    sx = (xs + x1) / 2
    return Layout(
        key='world6_warehouse', world_name='warehouse_floor',
        title=f'Warehouse {width:.1f} x {depth:.0f} m',
        description=[
            f'Two blocks of {n_racks} back-to-back pallet racks ({rack_d} x {rack_len} m), {aisle} m aisles, '
            f'{perimeter} m perimeter aisles,',
            f'{cross} m cross aisle, {staging} m staging area (start area) with 3 pallets, office + break room.',
            'Racks are solid boxes: pallets on the bottom level block the LiDAR plane.',
            'Rooms for the metrics: each aisle; open floor (perimeter, cross aisle, staging) is shared.'],
        bounds=(x0, x1, y0, y1), walls=walls, doors=doors, rooms=rooms, boxes=boxes,
        start_rects=[[sx - 4.0, sx + 4.0, -3.0, 3.0]], explore_seed=(sx, 0.0), target_m2=2000.0,
        params=dict(n_racks=n_racks, aisle=aisle, rack_d=rack_d, rack_len=rack_len, perimeter=perimeter,
                    cross=cross, staging=staging))


TEMPLATES = {'hospital': hospital, 'university': university, 'warehouse': warehouse}
