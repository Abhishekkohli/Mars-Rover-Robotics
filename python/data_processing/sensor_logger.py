"""
Logs simulated sensor streams (IMU, LIDAR, GPS) to CSV files.
Run: python -m data_processing.sensor_logger
"""
import os
import time
import numpy as np
import pandas as pd


def generate_sensor_data(duration_s=60, freq_hz=10):
    """Synthesise realistic-ish sensor data for demo purposes."""
    n = duration_s * freq_hz
    t = np.linspace(0, duration_s, n)

    # Simulated IMU (accelerations with noise)
    imu_ax = 0.2 * np.sin(0.5 * t) + np.random.normal(0, 0.05, n)
    imu_ay = 0.1 * np.cos(0.3 * t) + np.random.normal(0, 0.05, n)
    imu_az = 9.81 + np.random.normal(0, 0.02, n)

    # Simulated GPS path (smooth arc)
    gps_x = 5.0 * t / duration_s + 0.3 * np.sin(0.2 * t)
    gps_y = 3.0 * t / duration_s + 0.2 * np.cos(0.15 * t)
    gps_z = 0.5 * np.sin(0.1 * t)  # slight terrain undulation

    # LIDAR range readings (3 beams)
    lidar_front = 5.0 + 2.0 * np.sin(0.4 * t) + np.random.normal(0, 0.1, n)
    lidar_left  = 3.0 + 1.5 * np.cos(0.3 * t) + np.random.normal(0, 0.1, n)
    lidar_right = 4.0 + 1.0 * np.sin(0.6 * t) + np.random.normal(0, 0.1, n)

    df = pd.DataFrame({
        "timestamp": t,
        "imu_ax": imu_ax, "imu_ay": imu_ay, "imu_az": imu_az,
        "gps_x": gps_x, "gps_y": gps_y, "gps_z": gps_z,
        "lidar_front": lidar_front, "lidar_left": lidar_left, "lidar_right": lidar_right,
    })
    return df


def main():
    os.makedirs("data", exist_ok=True)
    df = generate_sensor_data()
    path = "data/sensor_log.csv"
    df.to_csv(path, index=False)
    print(f"Logged {len(df)} samples to {path}")


if __name__ == "__main__":
    main()
