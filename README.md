# DACE: Decentralized Auction-based Coordinated Exploration

DACE lets a team of ground robots explore an unknown building together, with no
central coordinator. Each robot maps the building, picks the frontier it values
most and takes part in short auction rounds with its teammates. Every robot
evaluates the bids by the same rules, so the team agrees on who goes where without
an auctioneer. Lost messages and failed robots do not stop the team.

DACE runs on ROS 2 and Nav2 and was tested in simulation and on two real robots.

## Features

- Decentralized auction: rounds come from a shared clock, no auctioneer or consensus phase
- Geodesic claims that keep robots in separate rooms
- Robust to message loss, disconnections and robot failures
- Decentralized mapping with slam_toolbox (scan sharing between robots)
- Evaluation framework: world generator, ground truth, metrics logger, batch runner and analysis

## Repository layout

| Package | Contents |
|---|---|
| `multi_diffrobot_exploration` | The exploration and coordination nodes |
| `diffrobot_interfaces` | Messages shared between robots |
| `diffrobot_description` | Robot model |
| `diffrobot_decentralized` | Simulation launch files, worlds and Nav2 configuration |
| `exploration_eval` | Evaluation framework and experiment definitions |
| `slam_toolbox` | Fork of slam_toolbox with decentralized multi-robot mapping |

## Requirements

- Ubuntu 24.04
- ROS 2 Kilted with Nav2
- Gazebo Ionic
- Zenoh middleware (`rmw_zenoh_cpp`)

A development container is included in `.devcontainer`.

## Build

```bash
./setup.sh   # install dependencies with rosdep
./build.sh   # colcon build
source install/setup.bash
export RMW_IMPLEMENTATION=rmw_zenoh_cpp
```

## Quick start

Start the Zenoh router, the simulation (two robots in world3) and the exploration
on each robot, each in its own terminal:

```bash
ros2 run rmw_zenoh_cpp rmw_zenohd
ros2 launch diffrobot_decentralized multi_diffrobot_simulation.launch.py
ros2 launch multi_diffrobot_exploration explore.launch.py namespace:=robot1
ros2 launch multi_diffrobot_exploration explore.launch.py namespace:=robot2
```

## Configuration

- **Robots and start poses.** Pass the team to the simulation with `robots`. Each
  name becomes the robot's namespace, and the start of the exploration must use the
  same name:

  ```bash
  ros2 launch diffrobot_decentralized multi_diffrobot_simulation.launch.py \
    robots:="{name: 'robot1', pose: {x: -2.25, y: 0.0, yaw: 0.0}}; {name: 'robot2', pose: {x: -2.25, y: 1.0, yaw: 0.0}}; {name: 'robot3', pose: {x: -2.25, y: -1.0, yaw: 0.0}}"
  ros2 launch multi_diffrobot_exploration explore.launch.py namespace:=robot3
  ```

  The robots share a common frame from their start poses, so these must be the real
  start positions.
- **World.** `world:=<path to .sdf>`. The test buildings are in
  `diffrobot_decentralized/worlds`.
- **Without GUI.** `headless:=True use_rviz:=False`.
- **Parameters.** All exploration and coordination parameters are in
  `multi_diffrobot_exploration/config/explore_params.yaml`. A different file can be
  passed with `params_file:=`.

## Evaluation

Experiments are described in small YAML files in `exploration_eval/experiments`.
To run one and analyze the results:

```bash
ros2 run exploration_eval run_batch world3_cmp_r3
ros2 run exploration_eval analyze ~/exploration_runs/<batch folder>
```

See `src/exploration_eval/README.md` for details.

## Acknowledgements

This work was developed as part of a BSc thesis at the Department of Automation and
Applied Informatics, Budapest University of Technology and Economics, under the
supervision of Dr. Ákos Nagy.

M. Charaf, *Design and Implementation of a ROS 2 Based Multi-Robot Exploration
System*, BSc thesis, BME, 2026.

## License

Apache License 2.0, see `LICENSE`. The `slam_toolbox` folder is a modified copy of
[slam_toolbox](https://github.com/SteveMacenski/slam_toolbox) and keeps its original
LGPL license.
