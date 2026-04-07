#include "grid_map.h"

GridMap::GridMap(int width, int height, double resolution)
    : width_(width), height_(height), resolution_(resolution),
      data_(width * height, 0) {}

void GridMap::setObstacle(int x, int y) {
    if (inBounds(x, y)) data_[y * width_ + x] = 1;
}

void GridMap::clearCell(int x, int y) {
    if (inBounds(x, y)) data_[y * width_ + x] = 0;
}

bool GridMap::isOccupied(int x, int y) const {
    if (!inBounds(x, y)) return true; // out-of-bounds treated as obstacle
    return data_[y * width_ + x] != 0;
}

bool GridMap::inBounds(int x, int y) const {
    return x >= 0 && x < width_ && y >= 0 && y < height_;
}
