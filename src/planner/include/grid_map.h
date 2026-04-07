#pragma once
#include <vector>
#include <cstdint>

// Simple 2D occupancy grid: 0 = free, 1 = obstacle
class GridMap {
public:
    GridMap(int width, int height, double resolution);

    void setObstacle(int x, int y);
    void clearCell(int x, int y);
    bool isOccupied(int x, int y) const;
    bool inBounds(int x, int y) const;

    int width() const { return width_; }
    int height() const { return height_; }
    double resolution() const { return resolution_; }

    // Convert world coords (meters) to grid indices
    int toGridX(double wx) const { return static_cast<int>(wx / resolution_); }
    int toGridY(double wy) const { return static_cast<int>(wy / resolution_); }
    double toWorldX(int gx) const { return gx * resolution_ + resolution_ / 2.0; }
    double toWorldY(int gy) const { return gy * resolution_ + resolution_ / 2.0; }

private:
    int width_, height_;
    double resolution_;
    std::vector<uint8_t> data_;
};
