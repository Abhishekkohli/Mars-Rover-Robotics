#pragma once
#include "grid_map.h"
#include <vector>
#include <utility>

struct Cell {
    int x, y;
};

// A* on 8-connected grid. Returns path as sequence of (x,y) grid cells.
// Empty vector if no path exists.
std::vector<Cell> astarSearch(const GridMap& map, Cell start, Cell goal);
