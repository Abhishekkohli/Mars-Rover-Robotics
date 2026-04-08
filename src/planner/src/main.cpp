#include "grid_map.h"
#include "astar.h"
#include "path_smoother.h"
#include "dwa.h"
#include <iostream>
#include <cmath>
#include <fstream>
#include <algorithm>

void addRawObstacles(GridMap& map) {
    for (int y = 20; y < 60; ++y) map.setObstacle(40, y);
    for (int x = 50; x < 80; ++x) map.setObstacle(x, 50);
    for (int x = 15; x < 25; ++x)
        for (int y = 30; y < 40; ++y)
            map.setObstacle(x, y);
}

void inflateObstacles(GridMap& map, int radius) {
    std::vector<std::pair<int,int>> toSet;
    for (int x = 0; x < map.width(); ++x)
        for (int y = 0; y < map.height(); ++y) {
            if (!map.isOccupied(x, y)) continue;
            for (int dx = -radius; dx <= radius; ++dx)
                for (int dy = -radius; dy <= radius; ++dy)
                    if (map.inBounds(x+dx, y+dy) && !map.isOccupied(x+dx, y+dy))
                        toSet.emplace_back(x+dx, y+dy);
        }
    for (auto [cx, cy] : toSet) map.setObstacle(cx, cy);
}

double wrapAngle(double a) {
    while (a >  M_PI) a -= 2 * M_PI;
    while (a < -M_PI) a += 2 * M_PI;
    return a;
}

int main() {
    const int W = 100, H = 100;
    const double res = 0.1;

    GridMap planMap(W, H, res);
    addRawObstacles(planMap);
    inflateObstacles(planMap, 4);

    GridMap map(W, H, res);
    addRawObstacles(map);

    Cell start{5, 5}, goal{90, 90};
    auto globalPath = astarSearch(planMap, start, goal);
    if (globalPath.empty()) {
        std::cerr << "A* found no path!\n";
        return 1;
    }
    std::cout << "A* raw path: " << globalPath.size() << " waypoints\n";
    // Smooth against the inflated map to preserve safe clearance
    globalPath = smoothPath(globalPath, planMap);
    std::cout << "Smoothed path: " << globalPath.size() << " waypoints\n";

    // With fewer waypoints after smoothing, reduce lookahead accordingly
    const size_t LOOKAHEAD = std::max<size_t>(2, globalPath.size() / 10);

    RobotState robot;
    robot.x     = map.toWorldX(start.x);
    robot.y     = map.toWorldY(start.y);
    robot.theta = std::atan2(
        map.toWorldY(globalPath[1].y) - robot.y,
        map.toWorldX(globalPath[1].x) - robot.x);
    robot.v     = 0.0;
    robot.omega = 0.0;

    DWAConfig cfg;
    cfg.max_v         = 1.2;
    cfg.min_v         = 0.0;
    cfg.max_omega     = 3.0;
    cfg.max_accel     = 2.0;   // high acceleration to avoid stalling
    cfg.max_alpha     = 6.0;
    cfg.dt            = 0.1;
    cfg.predict_steps = 6;
    cfg.robot_radius  = 0.05;
    cfg.goal_weight   = 3.0;
    cfg.speed_weight  = 0.2;
    cfg.obstacle_weight = 0.1;

    std::ofstream log("trajectory.csv");
    log << "x,y,theta,v,omega\n";

    size_t wpIdx = 1;
    const double WP_TOL = 4.0 * res;

    for (int step = 0; step < 15000 && wpIdx < globalPath.size(); ++step) {
        size_t target = std::min(wpIdx + LOOKAHEAD, globalPath.size() - 1);
        double gx = map.toWorldX(globalPath[target].x);
        double gy = map.toWorldY(globalPath[target].y);

        // Pass current omega so dynamic window is centred on it
        auto result = dwaControl(robot, {gx, gy}, map, cfg);

        robot.v     = result.v;
        robot.omega = result.omega;
        robot.theta = wrapAngle(robot.theta + robot.omega * cfg.dt);
        robot.x    += robot.v * std::cos(robot.theta) * cfg.dt;
        robot.y    += robot.v * std::sin(robot.theta) * cfg.dt;

        log << robot.x << "," << robot.y << "," << robot.theta
            << "," << robot.v << "," << robot.omega << "\n";

        // Advance waypoints: skip any that the robot has passed or is close to.
        // "Passed" = closer to the next waypoint than the current one.
        while (wpIdx < globalPath.size() - 1) {
            double dCur  = std::hypot(robot.x - map.toWorldX(globalPath[wpIdx].x),
                                      robot.y - map.toWorldY(globalPath[wpIdx].y));
            double dNext = std::hypot(robot.x - map.toWorldX(globalPath[wpIdx+1].x),
                                      robot.y - map.toWorldY(globalPath[wpIdx+1].y));
            if (dCur < WP_TOL || dNext < dCur)
                ++wpIdx;
            else
                break;
        }
    }

    double finalGx = map.toWorldX(goal.x);
    double finalGy = map.toWorldY(goal.y);
    double err = std::hypot(robot.x - finalGx, robot.y - finalGy);
    std::cout << "Final: (" << robot.x << ", " << robot.y << ")\n";
    std::cout << "Goal-reach error: " << err << " m\n";
    return 0;
}
