# Mars Rover — Path Planning, DQN Control & Data Processing

## Project Structure

```
├── src/planner/           # C++ path planner
│   ├── include/
│   │   ├── grid_map.h     # 2D occupancy grid
│   │   ├── astar.h        # A* global planner (8-connected)
│   │   └── dwa.h          # Dynamic Window Approach local controller
│   ├── src/
│   │   ├── grid_map.cpp
│   │   ├── astar.cpp
│   │   ├── dwa.cpp
│   │   └── main.cpp       # Demo: A* + DWA combined navigation
│   └── CMakeLists.txt
├── python/
│   ├── dqn_agent/         # PyTorch DQN for speed control
│   │   ├── env.py         # Minimal 2D rover simulation
│   │   ├── dqn.py         # Q-Network, replay buffer, agent
│   │   └── train.py       # Training loop with plots
│   └── data_processing/   # Sensor logging & visualization
│       ├── sensor_logger.py
│       └── visualize.py   # 2D plots + Open3D 3D heatmap
├── requirements.txt
└── README.md
```

## Quick Start

### 1. C++ Planner (A* + DWA)

```bash
cd src/planner
mkdir build && cd build
cmake .. && make
./planner              # outputs trajectory.csv
```

### 2. DQN Agent (Python)

```bash
pip install -r requirements.txt
cd python
python -m dqn_agent.train --episodes 500
```

### 3. Data Processing & Visualization

```bash
cd python
python -m data_processing.sensor_logger      # generates data/sensor_log.csv
python -m data_processing.visualize --all     # sensor plots + trajectory + 3D heatmap
```

## Component Details

### A* + DWA Planner (C++)
- **A\***: 8-connected grid search with octile-distance heuristic.
- **DWA**: Samples velocity pairs from a dynamic window, scores by heading alignment, speed, and obstacle clearance.
- Combined: A\* gives the global waypoint sequence; DWA tracks them locally with smooth obstacle avoidance.

### DQN Speed Controller (Python/PyTorch)
- 3-action discrete control (decelerate / maintain / accelerate).
- Observation: distance & angle to goal, 3-beam LIDAR, current speed.
- Epsilon-greedy exploration with experience replay and periodic target-network sync.

### Data Processing Suite (Python)
- Synthetic sensor stream generation (IMU, GPS, LIDAR).
- Matplotlib 2D time-series and trajectory plots.
- Open3D interactive 3D point-cloud heatmap coloured by sensor intensity.
