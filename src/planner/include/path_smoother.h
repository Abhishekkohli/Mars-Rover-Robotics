#pragma once
#include "grid_map.h"
#include "astar.h"
#include <vector>

// Shortcut-based path smoother: iteratively tries to skip intermediate
// waypoints if the straight line between them is collision-free.
std::vector<Cell> smoothPath(const std::vector<Cell>& path,
                             const GridMap& map);
