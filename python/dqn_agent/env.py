"""
Minimal 2D rover simulation environment (gym-like interface).
The rover moves on a grid, must reach a goal while avoiding obstacles.
Observation: [dist_to_goal, angle_to_goal, lidar_front, lidar_left, lidar_right, current_speed]
Actions: 0=decelerate, 1=maintain, 2=accelerate
"""
import numpy as np

class RoverEnv:
    GRID_SIZE = 50
    MAX_STEPS = 300

    def __init__(self):
        self.obstacles = set()
        self._place_random_obstacles(80)
        self.reset()

    def _place_random_obstacles(self, n):
        rng = np.random.default_rng(42)
        while len(self.obstacles) < n:
            x, y = rng.integers(2, self.GRID_SIZE - 2, size=2)
            if (x, y) not in {(1, 1), (self.GRID_SIZE - 2, self.GRID_SIZE - 2)}:
                self.obstacles.add((int(x), int(y)))

    def reset(self):
        self.x, self.y = 1.0, 1.0
        self.theta = 0.0
        self.speed = 0.0
        self.goal = np.array([self.GRID_SIZE - 2, self.GRID_SIZE - 2], dtype=float)
        self.step_count = 0
        return self._obs()

    def _obs(self):
        dx, dy = self.goal[0] - self.x, self.goal[1] - self.y
        dist = np.hypot(dx, dy)
        angle = np.arctan2(dy, dx) - self.theta

        # Simple ray-cast for 3 directions (front, left, right)
        lidar = []
        for offset in [0.0, np.pi / 4, -np.pi / 4]:
            lidar.append(self._raycast(self.theta + offset))

        return np.array([dist, angle, *lidar, self.speed], dtype=np.float32)

    def _raycast(self, angle, max_range=10.0):
        """Cast a ray and return distance to nearest obstacle."""
        for r in np.arange(0.5, max_range, 0.5):
            cx = int(self.x + r * np.cos(angle))
            cy = int(self.y + r * np.sin(angle))
            if (cx, cy) in self.obstacles or cx < 0 or cy < 0 \
               or cx >= self.GRID_SIZE or cy >= self.GRID_SIZE:
                return r / max_range  # normalised
        return 1.0

    def step(self, action):
        # action: 0 = decelerate, 1 = maintain, 2 = accelerate
        accel = (action - 1) * 0.3
        self.speed = np.clip(self.speed + accel, 0.0, 2.0)

        # Slight random steering to make the task non-trivial
        self.theta += np.random.uniform(-0.05, 0.05)
        # Steer toward goal loosely
        dx, dy = self.goal[0] - self.x, self.goal[1] - self.y
        desired = np.arctan2(dy, dx)
        self.theta += 0.3 * (desired - self.theta)

        self.x += self.speed * np.cos(self.theta)
        self.y += self.speed * np.sin(self.theta)
        self.step_count += 1

        # Check collision
        gx, gy = int(round(self.x)), int(round(self.y))
        collision = (gx, gy) in self.obstacles or \
                    gx < 0 or gy < 0 or gx >= self.GRID_SIZE or gy >= self.GRID_SIZE

        dist = np.hypot(self.goal[0] - self.x, self.goal[1] - self.y)
        reached = dist < 1.5

        # Reward shaping
        if collision:
            reward = -10.0
        elif reached:
            reward = 20.0
        else:
            reward = -0.1 + 0.1 * self.speed - 0.01 * dist

        done = collision or reached or self.step_count >= self.MAX_STEPS
        return self._obs(), reward, done, {"collision": collision, "reached": reached}
