#pragma once
#include "grid_map.h"
#include <vector>
#include <utility>

struct RobotState {
    double x, y, theta;  // pose in world frame (meters, radians)
    double v, omega;      // linear and angular velocity
};

struct DWAConfig {
    double max_v      = 1.0;    // m/s
    double min_v      = 0.0;
    double max_omega   = 1.5;   // rad/s
    double max_accel   = 0.5;   // m/s^2
    double max_alpha   = 1.0;   // rad/s^2
    double dt          = 0.1;   // simulation timestep
    int    predict_steps = 20;  // forward-sim horizon
    double goal_weight = 1.0;
    double speed_weight = 0.2;
    double obstacle_weight = 1.5;
    double robot_radius = 0.3;  // metres
};

// Picks the best (v, omega) from a sampled dynamic window.
// Returns the chosen velocity pair and the predicted trajectory.
struct DWAResult {
    double v, omega;
    std::vector<std::pair<double,double>> trajectory; // predicted (x,y) points
};

DWAResult dwaControl(const RobotState& state,
                     const std::pair<double,double>& goal,
                     const GridMap& map,
                     const DWAConfig& cfg);
