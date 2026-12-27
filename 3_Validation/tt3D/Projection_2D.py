"""Project 3D ball trajectories into the broadcast camera of the simulation, at the frame rate of the training data.

The camera is calibrated exactly as in 1_Simulation/Simulation.ipynb (same known pixels of the table corners and net
posts), so the 2D trajectories obtained here can be given to the network trained on the simulated dataset.

Any 3D data can be projected with project_trajectory: give its times (s) and positions (m) in the frame of the
simulation: origin at the centre of the table surface, x along the length, y across, z up, z = 0 for the ball centre
at a bounce. load_tt3d converts the TT3D evaluation dataset (3D_gt/*.csv) to this frame.

Usage: python Projection_2D.py
Output: tt3d_projected_50Hz.csv, same columns as the simulated dataset (traj_id, N, x_m, y_m, z_m, x_px, y_px, visible)
plus 'file', the name of the source file.
"""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

DIR = Path(__file__).resolve().parent
GT_DIR = DIR / "3D_gt"                       # TT3D ground truth: Timestamp, X, Y, Z
OUTPUT = DIR / "tt3d_projected_50Hz.csv"

FPS = 50                                     # frame rate of the training data
BALL_RADIUS = 0.02                           # m

# --- Table and net (m), as in Simulation.ipynb ---
TABLE_L, TABLE_W = 2.74, 1.525               # length, width
NET_H = 0.1525                               # height of the net above the table
NET_OVERHANG = 0.1525                        # the net posts stand this far outside the table

# --- Broadcast camera of the simulation: pixels of known points, used to calibrate it (as in Simulation.ipynb) ---
IMAGE_W, IMAGE_H = 1280, 720
#   corner1 = far right, corner2 = near right, corner3 = near left, corner4 = far left
CORNERS_PX = {"corner1": (806.0, 347.0), "corner2": (832.2, 443.3),
              "corner3": (442.0, 447.2), "corner4": (467.6, 350.4)}
NET_PX = {"net1": (636.9, 437.6), "net2": (636.4, 323.6)}  # top of the net posts: near side, far side
CORNERS_3D = {"corner1": (TABLE_L/2, TABLE_W/2, 0.0), "corner2": (TABLE_L/2, -TABLE_W/2, 0.0),
              "corner3": (-TABLE_L/2, -TABLE_W/2, 0.0), "corner4": (-TABLE_L/2, TABLE_W/2, 0.0)}
NET_3D = {"net1": (0.0, -TABLE_W/2 - NET_OVERHANG, NET_H), "net2": (0.0, TABLE_W/2 + NET_OVERHANG, NET_H)}

# ============================== Camera (3D -> pixels), as in Simulation.ipynb ==============================

@dataclass
class Camera:
    """Pinhole camera: position (m), angles (degrees), focal length (px)."""
    x: float; y: float; z: float
    yaw: float      # around the vertical axis, 0 = the camera looks towards +y
    pitch: float    # downwards, 0 = horizontal
    roll: float     # around the optical axis
    focal: float

    def axes(self):
        """Unit vectors (right, up, forward) of the camera."""
        a, p, r = np.radians([self.yaw, self.pitch, self.roll])
        forward = np.array([-np.sin(a)*np.cos(p), np.cos(a)*np.cos(p), -np.sin(p)])
        right = np.cross(forward, [0, 0, 1.0]); right /= np.linalg.norm(right)
        up = np.cross(right, forward)
        return np.cos(r)*right + np.sin(r)*up, -np.sin(r)*right + np.cos(r)*up, forward

    def project(self, P):
        """Pixels (..., 2) of the 3D points (..., 3); NaN behind the camera."""
        right, up, forward = self.axes()
        d = np.asarray(P, float) - np.array([self.x, self.y, self.z])
        depth = d @ forward
        with np.errstate(divide="ignore", invalid="ignore"):
            px = np.stack([IMAGE_W/2 + self.focal * (d @ right) / depth,
                           IMAGE_H/2 - self.focal * (d @ up) / depth], axis=-1)
        px[depth <= 1e-3] = np.nan
        return px

def in_image(px):
    """True for the pixels inside the image."""
    with np.errstate(invalid="ignore"):
        return (px[..., 0] >= 0) & (px[..., 0] < IMAGE_W) & (px[..., 1] >= 0) & (px[..., 1] < IMAGE_H)

def calibrate_camera():
    """Camera for which the corners of the table and the net posts fall on their known pixels (least squares).
    Returns the camera and the error on each point (px)."""
    P = np.array(list(CORNERS_3D.values()) + list(NET_3D.values()), float)
    px = np.array(list(CORNERS_PX.values()) + list(NET_PX.values()), float)
    residuals = lambda q: np.nan_to_num(Camera(*q).project(P) - px, nan=1e4).ravel()
    best = None
    for dist in (4, 8, 14):                               # several starting points, to find the best solution
        for pitch in (10, 30, 50):
            for focal in (800, 1500, 2800):
                start = [0, -dist, dist*np.tan(np.radians(pitch)), 0, pitch, 0, focal]
                res = least_squares(residuals, start)
                if best is None or res.cost < best.cost:
                    best = res
    cam = Camera(*best.x)
    return cam, np.linalg.norm(cam.project(P) - px, axis=1)

# ============================== Any 3D trajectory -> 2D ==============================

def resample(t, P, fps=FPS):
    """Positions at a regular frame rate (linear interpolation). t: times (s), P: positions (n, 3)."""
    t = np.asarray(t, float) - t[0]
    t_new = np.arange(0, t[-1] + 1e-9, 1 / fps)
    return np.stack([np.interp(t_new, t, P[:, k]) for k in range(3)], axis=1)

def project_trajectory(cam, t, P, fps=FPS):
    """One 3D trajectory (frame of the simulation), resampled at fps and projected: table with the columns
    N (image number) | x_m, y_m, z_m | x_px, y_px | visible (1 = in the image)."""
    P = resample(t, np.asarray(P, float), fps)
    px = cam.project(P)
    return pd.DataFrame({"N": np.arange(len(P)), "x_m": P[:, 0], "y_m": P[:, 1], "z_m": P[:, 2],
                         "x_px": px[:, 0], "y_px": px[:, 1], "visible": in_image(px).astype(int)})

# ============================== TT3D dataset ==============================

def load_tt3d(path):
    """Times (s) and positions (m) of a TT3D trajectory, in the frame of the simulation."""
    d = pd.read_csv(path)
    # TT3D: X across, Y along the table -> simulation: x along, y across (quarter turn around z)
    P = np.c_[d["Y"], -d["X"], d["Z"] - BALL_RADIUS]   # z = 0 for the ball centre at a bounce, as in the simulation
    return d["Timestamp"].to_numpy(), P

if __name__ == "__main__":
    cam, errors = calibrate_camera()
    print(f"Camera: position ({cam.x:.2f}, {cam.y:.2f}, {cam.z:.2f}) m, pitch {cam.pitch:.1f} deg, focal {cam.focal:.0f} px")
    print(f"Calibration error: {errors.mean():.2f} px on average, {errors.max():.2f} px at most")
    tables = []
    for i, path in enumerate(sorted(GT_DIR.glob("*.csv"))):
        table = project_trajectory(cam, *load_tt3d(path))
        table.insert(0, "traj_id", i)
        table.insert(1, "file", path.stem)
        tables.append(table)
    result = pd.concat(tables).round({"x_m": 5, "y_m": 5, "z_m": 5, "x_px": 2, "y_px": 2})
    result.to_csv(OUTPUT, index=False)
    print(f"{len(tables)} trajectories ({len(result)} points, {100 * result['visible'].mean():.0f}% in the image) "
          f"-> {OUTPUT.name}")
