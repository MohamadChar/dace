"""Write and read ground-truth outputs.

Files written to the output directory:
  gt_map.pgm / gt_map.yaml  standard ROS map (map_server / RViz): walls black,
                            explorable free white, everything else unknown grey
  gt_layers.npz             all layers + metadata, read by the metrics logger
  gt_preview.png            rooms in colour, doorways white, for checking
  gt_stats.yaml             areas, door checks, warnings, input file hash
"""

from __future__ import annotations

import colorsys
import hashlib
import os

import numpy as np
import yaml
from PIL import Image, ImageDraw

from .ground_truth import LABEL_DOORWAY, GroundTruth, Grid

PGM_OCC, PGM_FREE, PGM_UNKNOWN = 0, 254, 205


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 16), b''):
            h.update(chunk)
    return h.hexdigest()


def write_all(gt: GroundTruth, out_dir: str, sdf_path: str, config_path: str | None = None):
    os.makedirs(out_dir, exist_ok=True)
    g = gt.grid

    # ROS map. Image row 0 is the top (max y), so flip.
    img = np.full(gt.occupied.shape, PGM_UNKNOWN, dtype=np.uint8)
    img[gt.explorable] = PGM_FREE
    img[gt.occupied] = PGM_OCC
    Image.fromarray(np.flipud(img), mode='L').save(os.path.join(out_dir, 'gt_map.pgm'))
    with open(os.path.join(out_dir, 'gt_map.yaml'), 'w') as f:
        yaml.safe_dump({'image': 'gt_map.pgm', 'mode': 'trinary', 'resolution': g.res,
                        'origin': [float(g.origin[0]), float(g.origin[1]), 0.0],
                        'negate': 0, 'occupied_thresh': 0.65, 'free_thresh': 0.196},
                       f, sort_keys=False)

    # Layers for the logger (row 0 = lowest y).
    np.savez_compressed(os.path.join(out_dir, 'gt_layers.npz'),
                        occupied=gt.occupied, explorable=gt.explorable,
                        navigable=gt.navigable, labels=gt.labels,
                        room_names=np.array(gt.room_names), room_shared=np.array(gt.room_shared),
                        resolution=g.res, x0=g.x0, y0=g.y0, world_name=gt.world_name)

    stats = dict(gt.stats)
    stats['inputs'] = {'sdf': os.path.abspath(sdf_path), 'sdf_sha256': sha256(sdf_path)}
    if config_path:
        stats['inputs'].update({'config': os.path.abspath(config_path), 'config_sha256': sha256(config_path)})
    stats['errors'] = list(gt.errors)
    stats['warnings'] = list(gt.warnings)
    with open(os.path.join(out_dir, 'gt_stats.yaml'), 'w') as f:
        yaml.safe_dump(stats, f, sort_keys=False, width=120)

    preview(gt).save(os.path.join(out_dir, 'gt_preview.png'))


def resolve_gt_dir(arg: str) -> str:
    """A ground-truth folder, or a world key resolved to the installed
    share/exploration_eval/worlds/<key>/gt. Raises FileNotFoundError with a
    message that says what to do."""
    if os.path.isfile(os.path.join(arg, 'gt_layers.npz')):
        return arg
    tried = [os.path.abspath(arg)]
    try:
        from ament_index_python.packages import get_package_share_directory
        cand = os.path.join(get_package_share_directory('exploration_eval'), 'worlds', arg, 'gt')
        if os.path.isfile(os.path.join(cand, 'gt_layers.npz')):
            return cand
        tried.append(cand)
    except Exception:
        pass
    raise FileNotFoundError(
        f"ground truth not found for '{arg}' (looked in: {', '.join(tried)}). Pass a folder that contains "
        f"gt_layers.npz, or a world key whose ground truth is installed (run sdf_to_gt, then colcon build).")


def load_layers(path: str) -> dict:
    d = np.load(path, allow_pickle=False)
    out = {k: d[k] for k in d.files}
    out['grid'] = Grid(float(d['resolution']), float(d['x0']), float(d['y0']),
                       int(d['occupied'].shape[1]), int(d['occupied'].shape[0]))
    out['room_names'] = [str(n) for n in d['room_names']]
    return out


def _room_colors(n: int) -> list:
    cols = []
    for i in range(n):
        r, g, b = colorsys.hsv_to_rgb((i * 0.618034) % 1.0, 0.45, 0.95)
        cols.append((int(r * 255), int(g * 255), int(b * 255)))
    return cols


def preview(gt: GroundTruth, scale: int = 3) -> Image.Image:
    h, w = gt.labels.shape
    rgb = np.full((h, w, 3), 150, dtype=np.uint8)            # grey: not explorable
    rgb[gt.labels == LABEL_DOORWAY] = (255, 255, 255)        # white: doorway strips
    for k, col in enumerate(_room_colors(len(gt.room_names)), start=1):
        rgb[gt.labels == k] = col
    # Darken explorable cells the robot center cannot reach (too close to walls).
    dim = gt.explorable & ~gt.navigable
    rgb[dim] = (rgb[dim] * 0.75).astype(np.uint8)
    rgb[gt.occupied] = (0, 0, 0)
    im = Image.fromarray(np.flipud(rgb), mode='RGB').resize((w * scale, h * scale), Image.NEAREST)

    draw = ImageDraw.Draw(im)
    g = gt.grid
    for k, name in enumerate(gt.room_names, start=1):
        rr, cc = np.nonzero(gt.labels == k)
        if rr.size == 0:
            continue
        # Label at the room cell nearest to the mean (works for L/U shapes).
        i = int(np.argmin((rr - rr.mean()) ** 2 + (cc - cc.mean()) ** 2))
        x, y = cc[i] * scale, (h - 1 - rr[i]) * scale
        box = draw.textbbox((x - 3 * len(name), y - 5), name)
        draw.rectangle((box[0] - 2, box[1] - 1, box[2] + 2, box[3] + 1), fill=(255, 255, 255))
        draw.text((x - 3 * len(name), y - 5), name, fill=(0, 0, 0))
    def to_px(x, y):
        return ((x - g.x0) / g.res + 0.5) * scale, (h - 0.5 - (y - g.y0) / g.res) * scale

    for d in gt.stats.get('door_checks', []):   # green = width as expected, red = not
        x, y = to_px(*d['center'])
        draw.rectangle((x - 4, y - 4, x + 4, y + 4), outline=(0, 160, 0) if d['ok'] else (220, 0, 0), width=2)
    x, y = to_px(*gt.stats['explore_seed'])    # seed: blue dot
    draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill=(0, 0, 255))
    return im
