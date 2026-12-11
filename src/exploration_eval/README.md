# exploration_eval

Evaluation framework for `multi_diffrobot_exploration`. It only reads topics and
world files; it never changes the exploration code.

## Ground truth from SDF

```bash
# from the workspace root, after colcon build + source
ros2 run exploration_eval sdf_to_gt --config src/exploration_eval/worlds/world3_multi_room_complex/world.yaml
ros2 run exploration_eval sdf_to_gt --config src/exploration_eval/worlds/world3_multi_room_complex/world.yaml
```

The SDF is found in `diffrobot_decentralized/worlds/` (or pass `--world`).
Output goes to `worlds/<key>/gt/` next to the config (or `--out`). The exit code
is 1 if validation fails; the files are written anyway so you can look at them.

| File | Content |
|---|---|
| `gt_map.pgm/.yaml` | ROS map: walls black, explorable white, rest unknown. Loads in RViz / map_server |
| `gt_layers.npz` | occupied, explorable, navigable, room labels + grid metadata (used by the logger) |
| `gt_preview.png` | rooms in colour, doorway strips white, door checks (green ok / red fail), seed (blue) |
| `gt_stats.yaml` | areas per room, door widths, warnings, errors, SHA-256 of the inputs |

**Conventions**
- Grid in the world frame (== `global_odom`), cell centers on multiples of the resolution.
- A cell is occupied if its center is inside a shape crossing the LiDAR height (`scan_height`).
  A 0.15 m wall is 3 cells; a 1.5 m door measures 1.45 m.
- *Explorable* = free cells connected to `explore_seed`: the coverage denominator.
- *Navigable* = explorable cells where the robot center fits (`robot_radius`) and reaches the seed.
- Room labels come from rectangles in `world.yaml` (hand-written: ground truth must not
  depend on an algorithm). Leftover cells between rooms are doorway strips; tiny
  one-room leftovers (wall corners that don't meet) are merged into that room.
- Supported shapes: box, cylinder. Meshes and `<include>` are reported as errors.

**Validation** (fails with exit code 1): building not closed, unsupported geometry,
room rectangles that overlap or leave large unlabeled areas, rooms the robot cannot
reach, door widths that differ from `door_checks` by more than one cell, wrong world name.

## Generated worlds (`gen_world`)

```bash
ros2 run exploration_eval gen_world --list
ros2 run exploration_eval gen_world all          # or: hospital | university | warehouse
colcon build --merge-install --packages-select diffrobot_decentralized exploration_eval
```

Templates in `world_templates.py` turn a few numbers into a fixed layout (no randomness).
`gen_world` writes the SDF to `src/diffrobot_decentralized/worlds/<key>.sdf`, the
`world.yaml` to `worlds/<key>/`, runs `sdf_to_gt` and these checks (exit code 1 if one fails):
`gt` (sdf_to_gt validation), `doors` (>= 1.0 m), `passages` (every room reachable through
0.8 m), `furniture` (crosses the LiDAR plane, door zones free), `start` (6 robots for
seeds 1..20), `visibility` (>= 99.5 % of the explorable area visible from navigable points).
`worlds/<key>/gt/layout_preview.png` shows rooms, doors and the start area.

| Key | Layout | Explorable |
|---|---|---|
| `world4_hospital_ward` | 68 x 16 m, 2.4 m corridor, 28 patient rooms, lobby (start), 3 support rooms | ~996 m^2 |
| `world5_university_floor` | 46 x 32 m, ring corridor, 2 lecture halls, 6 classrooms, 4 seminar rooms, atrium (start) | ~1401 m^2 |
| `world6_warehouse` | 58.1 x 46 m, 2 x 8 rack rows, 3 m aisles (rooms), staging area (start), office | ~1998 m^2 |

Do not edit the generated files by hand; change the template and regenerate.

## Check that a robot map lines up with the ground truth

```bash
ros2 run nav2_map_server map_saver_cli -t /robot1/map -f robot1_map
ros2 run exploration_eval check_map_alignment --gt <gt folder> --map robot1_map.yaml
```

Prints which fraction of the map's walls lie on ground-truth walls, and the best
translation (= where the map frame origin is in the world). Writes `robot1_map_overlay.png`
(grey = ground truth, red = map as saved, green = map at the best shift).

## Metrics logger

```bash
# after sdf_to_gt: rebuild once so the ground truth is installed
colcon build --merge-install --packages-select exploration_eval
ros2 launch exploration_eval metrics_logger.launch.py world:=world3_multi_room_complex
```

Start it with the simulation, stop it with Ctrl+C when the robots are done
(`/eval/status` shows coverage and which robots finished). Results go to
`~/exploration_runs/<world>_<time>/` (or `out_dir:=...`) and are rewritten every 30 s.

| File | Content |
|---|---|
| `summary.json` | all final numbers (below), parameters, warnings |
| `timeseries.csv` | 1 Hz: coverage, overlap, per-robot position (x, y, yaw from Gazebo), seen/path/idle/map coverage, traffic, CPU, RTF |
| `events.csv` | robot added, room entries, goal outcomes, finished, home, heartbeat lost, clock stalls |
| `coverage.png` | who saw what: robot colours, overlap dark grey |
| `coverage_layers.npz` | per-robot seen cells, first/second-seen time per cell |
| `maps/robotX_map.*` | each robot's last SLAM map (map_saver format) |

**Metrics** (times relative to t0 = first motion of any robot, sim seconds)
- Coverage: cells seen by the LiDAR, ray-cast from Gazebo poses on the ground truth.
  T50/T90/T95/T99 (null if never reached).
- Overlap: cells seen by >= 2 robots / cells seen, at T90 and at the end.
- Rooms: entries (robot >= 0.5 m past the doorway strip) and time, counted only while
  exploring (after the robot first moves, before it finishes: the start room and the
  trip home do not count; they appear as `room_entry_uncounted` in events.csv);
  seen share per robot; `rooms_multi_entered` lists non-shared rooms entered by more
  than one robot.
- Per robot: path length, idle time, Nav2 goals (sent/succeeded/preempted/canceled/aborted;
  an abort within 0.5 s of a new goal is a preemption, the rest are real failures),
  finish time (heartbeat `participating` true -> false; robots without heartbeats:
  30 s idle after a goal), time back home.
- Map quality per robot: coverage, wall precision as published and after removing the
  map's global offset (`align_shift_m`, `occ_precision_aligned`), false-free cells,
  accuracy, SSIM.
- Traffic: bytes and messages per topic, grouped `coordination` / `mapping`.
- CPU/RAM per category (exploration, slam, nav2, gazebo, ...) and robot.
- Health: real-time factor, clock stalls.
- `logger_timing`: where the logger's own time goes (for checking its CPU load).

**Poses and time**: `pose_source:=auto` uses Gazebo's Python bindings if installed (robot
names guaranteed), otherwise the ros_gz_bridge topic `/eval/gt_poses`. Sim time comes from
the pose timestamps; the logger runs with `use_sim_time: false` so it does not process
`/clock` (~1 kHz). All results are in sim time.

**Useful parameters**: `sensor_range` (set to slam_toolbox `max_laser_range` if smaller
than the LiDAR range), `max_rays` (rays used for coverage, default 400; 0 = all),
`idle_finish_sec`, `room_entry_depth`, `robot_regex`, `comm_rules`.

## Running batches

```bash
ros2 run exploration_eval run_batch world3_smoke --dry-run   # show runs, start poses, commands
ros2 run exploration_eval run_batch world3_smoke             # 1 run, to check the setup
ros2 run exploration_eval run_batch world3_ours_2robots      # 10 runs
```

An experiment file (`experiments/*.yaml`, or any path) lists worlds, robot counts, seeds and
methods; every combination is one run. Per run the script:

1. starts the simulation (headless, no RViz) with seeded start poses inside the world's
   `start_area`, and waits until every robot's Nav2 is active,
2. starts the metrics logger and waits until it tracks every robot,
3. starts all robots' exploration at the same moment,
4. watches the logger's `status.json` until all robots are finished and home (normal end),
   `home_cap_s` after finishing (`finished_no_home`), `timeout_s`, a crash, or a frozen clock,
5. stops logger, exploration, simulation (in that order) and kills leftovers.

Each run has its own `ROS_DOMAIN_ID` (60+) and `GZ_PARTITION`, so it cannot see other
ROS traffic. Run folder: the logger outputs, `run_meta.json` (setup, start poses, git
commit, status, validity), `explore_params.yaml` (effective parameters), the console output
of every launch (`sim.log`, `logger.log`, `explore_robotN.log`) and the ROS logs (`ros_log/`).
`runs.csv` in the batch folder has one line per run.

Runs are invalid when not finished, or with a real-time factor below `min_rtf` (0.8) or
clock stalls. Starting the same batch again skips completed runs; `--rerun-failed` repeats
crashed/stalled ones. Ctrl+C stops the current run cleanly.

**Methods**: `{}` = current workspace and parameters; `workspace: <path>` sources another
workspace (e.g. the baseline); `overrides: {node: {param: value}}` (or `'*'` for all
nodes) changes exploration parameters (needs the `params_file` argument in
`explore.launch.py`).

## Analysis

```bash
ros2 run exploration_eval analyze exploration_runs/world3_ours_2robots
ros2 run exploration_eval analyze exploration_runs/batch_a exploration_runs/batch_b \
    --reference baseline --label ours="Ours" --label baseline="Baseline" \
    --label world3_multi_room_complex="World 3"
```

Runs are grouped by world, robot count and method. Validity is decided by the analysis from
each run's data, under one rule printed in the report: finished (a robot not home is allowed),
final summary, no clock stalls, mean real-time factor >= `--min-rtf-mean` (0.85), optionally
the lowest 5-s value >= `--min-rtf-min`. Runs failing it are left out and listed with the
reason (`--include-invalid` keeps them). Runs from different machines trigger a warning.
Per metric: mean with a 95% bootstrap CI, median and quartiles. A coverage level already
seen before the first robot moves counts as 0 s (the report says in how many runs). Times a run never reached
(e.g. T99) count as "not reached" (k/n) and are not filled in. Methods are compared with the
reference: difference with 95% CI and a permutation-test p-value, paired by seed when the
same seeds were run.

Output (`<first batch>/analysis/`, or `--out`): `report.md`, `runs_metrics.csv`, `stats.csv`,
`comparisons.csv`, `table_main.tex` (booktabs; bold = clearly best) and `figures/` (PDF + PNG):
coverage over time with 95% band, metric distributions, scaling with robot count, and an
example run's trajectories on the map. Figures are IEEE column size, 8 pt Times-like fonts
(Times New Roman if installed, else STIX), TrueType-embedded, colour-blind-safe colours.

## Adding a world

Copy a `worlds/<key>/world.yaml`, set `world_file`, `world_name`, `explore_seed`, the
room rectangles (wall center lines) and the door checks, then run `sdf_to_gt` and look at
the preview until it passes.

## Tests

```bash
colcon test --packages-select exploration_eval && colcon test-result --verbose
# or: cd src/exploration_eval && python3 -m pytest test
```
World integration tests use the installed `diffrobot_decentralized` worlds
(or `EXPLORATION_EVAL_WORLDS_DIR`) and are skipped if not found.
