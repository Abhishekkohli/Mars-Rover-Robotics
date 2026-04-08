#include "path_smoother.h"
#include <cmath>

namespace {

// Bresenham-style line check: returns true if every cell on the line is free
bool lineOfSight(const GridMap& map, Cell a, Cell b) {
    int dx = std::abs(b.x - a.x), dy = std::abs(b.y - a.y);
    int sx = (a.x < b.x) ? 1 : -1;
    int sy = (a.y < b.y) ? 1 : -1;
    int err = dx - dy;
    int cx = a.x, cy = a.y;

    while (true) {
        if (map.isOccupied(cx, cy)) return false;
        if (cx == b.x && cy == b.y) break;
        int e2 = 2 * err;
        if (e2 > -dy) { err -= dy; cx += sx; }
        if (e2 <  dx) { err += dx; cy += sy; }
    }
    return true;
}

} // anonymous namespace

std::vector<Cell> smoothPath(const std::vector<Cell>& path,
                             const GridMap& map) {
    if (path.size() <= 2) return path;

    std::vector<Cell> smooth;
    smooth.push_back(path.front());

    size_t i = 0;
    while (i < path.size() - 1) {
        // Greedily skip as far ahead as line-of-sight allows
        size_t farthest = i + 1;
        for (size_t j = path.size() - 1; j > i + 1; --j) {
            if (lineOfSight(map, path[i], path[j])) {
                farthest = j;
                break;
            }
        }
        smooth.push_back(path[farthest]);
        i = farthest;
    }
    return smooth;
}
