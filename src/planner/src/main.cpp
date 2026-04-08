#include "grid_map.h"
#include "astar.h"
#include "path_smoother.h"
#include "dwa.h"
#include <iostream>
#include <cmath>
#include <fstream>
#include <algorithm>
#include <string>
#include <cstdlib>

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

void printUsage(const char* prog) {
    std::cerr << "Usage: " << prog
              << " [--start x,y] [--goal x,y] [--grid WxH] [--res R] [-o FILE]\n"
              << "  --start  Start cell (default 5,5)\n"
              << "  --goal   Goal cell  (default 90,90)\n"
              << "  --grid   Grid size  (default 100x100)\n"
              << "  --res    Cell resolution in metres (default 0.1)\n"
              << "  -o       Output CSV path (default trajectory.csv)\n";
}

// Parse "a,b" into two ints
bool parsePair(const std::string& s, int& a, int& b) {
    auto pos = s.find(',');
    if (pos == std::string::npos) return false;
    a = std::atoi(s.substr(0, pos).c_str());
    b = std::atoi(s.substr(pos + 1).c_str());
    return true;
}

int main(int argc, char* argv[]) {
    int W = 100, H = 100;
    double res = 0.1;
    int sx = 5, sy = 5, gx = 90, gy = 90;
    std::string outFile = "trajectory.csv";

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if ((arg == "--start") && i + 1 < argc) parsePair(argv[++i], sx, sy);
        else if ((arg == "--goal") && i + 1 < argc) parsePair(argv[++i], gx, gy);
        else if ((arg == "--grid") && i + 1 < argc) parsePair(argv[++i], W, H);
        else if ((arg == "--res") && i + 1 < argc)  res = std::atof(argv[++i]);
        else if ((arg == "-o") && i + 1 < argc)     outFile = argv[++i];
        else { printUsage(argv[0]); return 1; }
    }

    GridMap planMap(W, H, res);
    addRawObstacles(planMap);
    inflateObstacles(planMap, 4);

    GridMap map(W, H, res);
    addRawObstacles(map);

    Cell start{sx, sy}, goal{gx, gy};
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

    std::ofstream log(outFile);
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
