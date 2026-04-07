#include "dwa.h"
#include <cmath>
#include <limits>

namespace {

// Forward-simulate a trajectory for a given (v, omega) pair
std::vector<std::pair<double,double>>
simulate(const RobotState& s, double v, double omega, const DWAConfig& cfg) {
    std::vector<std::pair<double,double>> traj;
    double x = s.x, y = s.y, th = s.theta;
    for (int i = 0; i < cfg.predict_steps; ++i) {
        x  += v * std::cos(th) * cfg.dt;
        y  += v * std::sin(th) * cfg.dt;
        th += omega * cfg.dt;
        traj.emplace_back(x, y);
    }
    return traj;
}

// Check whether any point on the trajectory collides (within robot_radius of
// an obstacle or goes out of bounds). Also returns the minimum clearance.
struct CollisionResult {
    bool collides;
    double minClearance;
};

CollisionResult checkTrajectory(const std::vector<std::pair<double,double>>& traj,
                                const GridMap& map, double robotRadius) {
    double minClear = 1e6;
    for (auto& [px, py] : traj) {
        int gx = map.toGridX(px), gy = map.toGridY(py);
        if (!map.inBounds(gx, gy))
            return {true, 0.0};

        // Check the cell the point falls in and immediate neighbours
        for (int dx = -3; dx <= 3; ++dx) {
            for (int dy = -3; dy <= 3; ++dy) {
                int nx = gx + dx, ny = gy + dy;
                if (!map.inBounds(nx, ny)) continue;
                if (map.isOccupied(nx, ny)) {
                    double d = std::hypot(px - map.toWorldX(nx),
                                          py - map.toWorldY(ny));
                    if (d < robotRadius) return {true, 0.0};
                    if (d < minClear) minClear = d;
                }
            }
        }
    }
    return {false, minClear};
}

} // anonymous namespace

DWAResult dwaControl(const RobotState& state,
                     const std::pair<double,double>& goal,
                     const GridMap& map,
                     const DWAConfig& cfg) {
    // Dynamic window: velocities reachable within one timestep
    double v_min  = std::max(cfg.min_v,       state.v     - cfg.max_accel * cfg.dt);
    double v_max  = std::min(cfg.max_v,       state.v     + cfg.max_accel * cfg.dt);
    double om_min = std::max(-cfg.max_omega,  state.omega - cfg.max_alpha * cfg.dt);
    double om_max = std::min( cfg.max_omega,  state.omega + cfg.max_alpha * cfg.dt);

    const int V_SAMPLES  = 20;
    const int OM_SAMPLES = 31;

    double bestScore = -std::numeric_limits<double>::max();
    DWAResult best{0.0, 0.0, {}};

    for (int iv = 0; iv < V_SAMPLES; ++iv) {
        double v = v_min + (v_max - v_min) * iv / std::max(V_SAMPLES - 1, 1);
        for (int iw = 0; iw < OM_SAMPLES; ++iw) {
            double omega = om_min + (om_max - om_min) * iw / std::max(OM_SAMPLES - 1, 1);

            auto traj = simulate(state, v, omega, cfg);
            if (traj.empty()) continue;

            auto [collides, clearance] = checkTrajectory(traj, map, cfg.robot_radius);
            if (collides) continue;

            auto [ex, ey] = traj.back();
            double finalTheta = state.theta + omega * cfg.dt * cfg.predict_steps;

            // Heading score: how well the final heading points toward the goal
            double goalAngle = std::atan2(goal.second - ey, goal.first - ex);
            double headingErr = std::abs(goalAngle - finalTheta);
            if (headingErr > M_PI) headingErr = 2 * M_PI - headingErr;
            double headingScore = (M_PI - headingErr) / M_PI; // normalised [0,1]

            // Distance-to-goal: prefer endpoints closer to goal
            double distToGoal = std::hypot(goal.first - ex, goal.second - ey);
            double distStart  = std::hypot(goal.first - state.x, goal.second - state.y);
            // Progress: how much closer we got (can be negative)
            double progress = distStart - distToGoal;

            // Penalise standing still to break v=0 deadlocks
            double stallPenalty = (v < 0.01) ? -2.0 : 0.0;

            double score = cfg.goal_weight     * headingScore
                         + cfg.goal_weight     * progress * 10.0
                         + cfg.speed_weight    * v
                         + cfg.obstacle_weight * std::min(clearance, 0.5)
                         + stallPenalty;

            if (score > bestScore) {
                bestScore = score;
                best = {v, omega, std::move(traj)};
            }
        }
    }
    return best;
}
