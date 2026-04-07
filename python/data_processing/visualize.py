"""
Visualization tools:
  1. Matplotlib plots for sensor data and planner trajectory
  2. Open3D interactive 3D heatmap of sensor intensity over the rover path

Run: python -m data_processing.visualize
"""
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Open3D is optional — gracefully degrade if not installed
try:
    import open3d as o3d
    HAS_OPEN3D = True
except ImportError:
    HAS_OPEN3D = False


def plot_sensor_data(csv_path="data/sensor_log.csv"):
    """Standard 2D matplotlib plots of logged sensor streams."""
    df = pd.read_csv(csv_path)

    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)

    axes[0].plot(df["timestamp"], df["imu_ax"], label="ax")
    axes[0].plot(df["timestamp"], df["imu_ay"], label="ay")
    axes[0].set(ylabel="Accel (m/s²)", title="IMU Accelerations")
    axes[0].legend()

    axes[1].plot(df["timestamp"], df["gps_x"], label="x")
    axes[1].plot(df["timestamp"], df["gps_y"], label="y")
    axes[1].set(ylabel="Position (m)", title="GPS Path")
    axes[1].legend()

    axes[2].plot(df["timestamp"], df["lidar_front"], label="front")
    axes[2].plot(df["timestamp"], df["lidar_left"],  label="left")
    axes[2].plot(df["timestamp"], df["lidar_right"], label="right")
    axes[2].set(xlabel="Time (s)", ylabel="Range (m)", title="LIDAR Ranges")
    axes[2].legend()

    plt.tight_layout()
    plt.savefig("data/sensor_plots.png", dpi=150)
    plt.show()
    print("Saved sensor_plots.png")


def plot_trajectory(csv_path="trajectory.csv"):
    """Plot the C++ planner's output trajectory."""
    try:
        df = pd.read_csv(csv_path)
    except FileNotFoundError:
        print(f"{csv_path} not found — run the C++ planner first.")
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    ax1.plot(df["x"], df["y"], linewidth=0.8)
    ax1.set(xlabel="X (m)", ylabel="Y (m)", title="Rover Trajectory (A* + DWA)")
    ax1.set_aspect("equal")

    ax2.plot(df["v"], label="linear vel")
    ax2.plot(df["omega"], label="angular vel")
    ax2.set(xlabel="Step", ylabel="Velocity", title="Control Profile")
    ax2.legend()

    plt.tight_layout()
    plt.savefig("data/trajectory_plot.png", dpi=150)
    plt.show()
    print("Saved trajectory_plot.png")


def heatmap_3d(csv_path="data/sensor_log.csv"):
    """
    Interactive 3D heatmap using Open3D.
    Plots the rover path as a coloured point cloud where colour encodes
    a scalar intensity (here: LIDAR front range as proxy for terrain difficulty).
    """
    if not HAS_OPEN3D:
        print("Open3D not installed — skipping 3D heatmap. "
              "Install with: pip install open3d")
        return

    df = pd.read_csv(csv_path)
    points = df[["gps_x", "gps_y", "gps_z"]].values

    # Colour by normalised lidar_front (low range = red/hot, high = blue/cool)
    intensity = df["lidar_front"].values
    norm = (intensity - intensity.min()) / (intensity.max() - intensity.min() + 1e-8)
    colors = plt.cm.jet(norm)[:, :3]  # RGB from matplotlib colourmap

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(colors)

    print("Launching Open3D viewer (close window to exit)...")
    o3d.visualization.draw_geometries(
        [pcd],
        window_name="Rover Path — LIDAR Intensity Heatmap",
        width=1024, height=768,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sensor", action="store_true", help="Plot sensor data")
    parser.add_argument("--trajectory", action="store_true", help="Plot planner trajectory")
    parser.add_argument("--heatmap3d", action="store_true", help="Open3D 3D heatmap")
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()

    if args.all or args.sensor:
        plot_sensor_data()
    if args.all or args.trajectory:
        plot_trajectory()
    if args.all or args.heatmap3d:
        heatmap_3d()
    if not any(vars(args).values()):
        print("Use --sensor, --trajectory, --heatmap3d, or --all")


if __name__ == "__main__":
    main()
