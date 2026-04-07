#include "astar.h"
#include <queue>
#include <cmath>
#include <unordered_map>
#include <algorithm>

namespace {

struct Node {
    int x, y;
    double g, f;
    bool operator>(const Node& o) const { return f > o.f; }
};

double heuristic(int x1, int y1, int x2, int y2) {
    // Octile distance — exact heuristic for 8-connected grid with uniform cost
    double dx = std::abs(x1 - x2);
    double dy = std::abs(y1 - y2);
    return (dx + dy) + (std::sqrt(2.0) - 2.0) * std::min(dx, dy);
}

int packKey(int x, int y, int w) { return y * w + x; }

} // anonymous namespace

std::vector<Cell> astarSearch(const GridMap& map, Cell start, Cell goal) {
    if (map.isOccupied(goal.x, goal.y)) return {};

    const int W = map.width();
    // 8-connected neighbours (dx, dy, cost)
    static const int dx[] = {1,1,0,-1,-1,-1, 0, 1};
    static const int dy[] = {0,1,1, 1, 0,-1,-1,-1};
    static const double costs[] = {1,1.414,1,1.414,1,1.414,1,1.414};

    std::priority_queue<Node, std::vector<Node>, std::greater<Node>> open;
    std::unordered_map<int, double> gScore;
    std::unordered_map<int, int> parent;

    int startKey = packKey(start.x, start.y, W);
    int goalKey  = packKey(goal.x, goal.y, W);

    gScore[startKey] = 0.0;
    open.push({start.x, start.y, 0.0,
               heuristic(start.x, start.y, goal.x, goal.y)});

    while (!open.empty()) {
        Node cur = open.top(); open.pop();
        int curKey = packKey(cur.x, cur.y, W);

        if (curKey == goalKey) {
            // Reconstruct path
            std::vector<Cell> path;
            int k = goalKey;
            while (k != startKey) {
                path.push_back({k % W, k / W});
                k = parent[k];
            }
            path.push_back(start);
            std::reverse(path.begin(), path.end());
            return path;
        }

        // Skip stale entries (node already expanded with lower g)
        if (cur.g > gScore[curKey]) continue;

        for (int i = 0; i < 8; ++i) {
            int nx = cur.x + dx[i];
            int ny = cur.y + dy[i];
            if (map.isOccupied(nx, ny)) continue;

            double ng = cur.g + costs[i];
            int nk = packKey(nx, ny, W);
            auto it = gScore.find(nk);
            if (it == gScore.end() || ng < it->second) {
                gScore[nk] = ng;
                parent[nk] = curKey;
                open.push({nx, ny, ng,
                           ng + heuristic(nx, ny, goal.x, goal.y)});
            }
        }
    }
    return {}; // no path found
}
