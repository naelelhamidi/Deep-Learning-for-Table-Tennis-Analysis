"""Plot the 50 Hz trajectories of one resampled CSV in the image of each camera, in the style of the
simulation plots (Simulation_3D_des_trajectoires/camera_ext.py, tracer): one colour per trajectory,
black dot at the start, brown dot at the bounce, green table, grey net.

Choose the file with FILE below or on the command line: python Plot_trajectories.py --file Slice_1
One panel per camera, all trajectories of interest of the file on the same table (columns segA / segB give
the trajectories, interestA / interestB the shots of interest; if the feeder side was not filled in,
every trajectory is shown).
Table: clicked corners. Net base: homography table plane -> image. Net height: vertical image offset
given by the ChArUco projection matrices (table corners triangulated from both cameras).
"""
import argparse
import itertools
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

SCRIPT_DIR = Path(__file__).resolve().parent  # .../Reconstruction_3D_trajectories/50Hz_Sampling
CSV_DIR = SCRIPT_DIR / "resampled_50Hz"
DATA_DIR = SCRIPT_DIR.parent / "donnees"
CORNERS_FILE = DATA_DIR / "calibration_table_corners.json"
CALIB_FILE = DATA_DIR / "calibration_ChArUco"
OUT_DIR = SCRIPT_DIR / "plots"
FILE = "Topspins"               # file to plot (name of the CSV without _50Hz.csv)
SAVE = False                      # also save the figure in plots/
FPS = 50
IMAGE_L, IMAGE_H = 1280, 720      # image size (px), as in the simulation
lt, Lt, hf = 1.525, 2.74, 0.1525  # table width, table length, net height (m), as in the simulation
NET_DEBORD = 0.1525               # net post overhang on each side of the table (m)
COLORS = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple", "tab:cyan"]  # as in camera_ext.py

def homography(src, dst):
    """3x3 matrix mapping the 4 points src to dst."""
    A, b = [], []
    for (x, y), (u, v) in zip(src, dst):
        A += [[x, y, 1, 0, 0, 0, -u * x, -u * y], [0, 0, 0, x, y, 1, -v * x, -v * y]]
        b += [u, v]
    return np.append(np.linalg.solve(np.array(A, float), np.array(b, float)), 1).reshape(3, 3)

def apply_h(H, pts):
    p = np.c_[pts, np.ones(len(pts))] @ H.T
    return p[:, :2] / p[:, 2:]

def project(P, X):
    """Pixels of the 3D points X (n, 3) through the 3x4 projection matrix P."""
    p = np.c_[X, np.ones(len(X))] @ P.T
    return p[:, :2] / p[:, 2:]

def triangulate(PA, PB, pa, pb):
    """3D point seen at pixel pa in camera A and pb in camera B (linear DLT)."""
    M = np.array([pa[0] * PA[2] - PA[0], pa[1] * PA[2] - PA[1], pb[0] * PB[2] - PB[0], pb[1] * PB[2] - PB[1]])
    X = np.linalg.svd(M)[2][-1]
    return X[:3] / X[3]

def order_corners(c):
    """Clicked corners reordered so that 0-1 and 2-3 are the short sides (table ends)."""
    c = np.asarray(c, float)
    edge = lambda i: np.linalg.norm(c[(i + 1) % 4] - c[i])
    return np.roll(c, -1, axis=0) if edge(0) + edge(2) > edge(1) + edge(3) else c

def table_geometry(corners, P=None):
    """Per camera: table polygon, net base and net top in pixels."""
    geo = {}
    cA, cB = order_corners(corners["A"]), order_corners(corners["B"])
    L, W = Lt / 2, lt / 2 + NET_DEBORD
    table_pts = [(-Lt / 2, -lt / 2), (-Lt / 2, lt / 2), (Lt / 2, lt / 2), (Lt / 2, -lt / 2)]
    offset = {"A": np.zeros(2), "B": np.zeros(2)}
    if P is not None:   # vertical offset of the net top, from the triangulated table
        PA, PB = P
        best = min(itertools.permutations(range(4)), key=lambda perm: sum(
            np.linalg.norm(project(PA, [triangulate(PA, PB, cA[i], cB[perm[i]])])[0] - cA[i]) for i in range(4)))
        X = np.array([triangulate(PA, PB, cA[i], cB[best[i]]) for i in range(4)])
        n = np.cross(X[1] - X[0], X[3] - X[0]); n /= np.linalg.norm(n)
        scale = np.mean([np.linalg.norm(X[3] - X[0]) / Lt, np.linalg.norm(X[1] - X[0]) / lt])
        mid = X.mean(axis=0)
        for cam, Pc in (("A", PA), ("B", PB)):
            d = project(Pc, [mid + n * hf * scale])[0] - project(Pc, [mid])[0]
            if cam == "A" and d[1] > 0:   # the net must point up in the image
                n = -n
                d = -d
            offset[cam] = d if cam == "A" else project(Pc, [mid + n * hf * scale])[0] - project(Pc, [mid])[0]
    for cam, c in (("A", cA), ("B", cB)):
        H = homography(table_pts, c)
        base = apply_h(H, np.array([[0, -W], [0, W]]))
        geo[cam] = dict(table=c, base=base, top=base + offset[cam])
    return geo

def split_trajectories(df, cam):
    """List of (segment, (n, 3) array t, u, v) for the trajectories of interest of a camera,
    and whether the selection was applied (False if the feeder side was not filled in)."""
    d = df[["t", f"u{cam}", f"v{cam}", f"seg{cam}", f"interest{cam}"]].dropna(subset=[f"u{cam}", f"seg{cam}"])
    selected = d[f"interest{cam}"].notna().any()
    if selected:
        d = d[d[f"interest{cam}"].astype(bool)]
    trajs = [(int(sid), g[["t", f"u{cam}", f"v{cam}"]].to_numpy(float)) for sid, g in d.groupby(f"seg{cam}")]
    return [(sid, p) for sid, p in trajs if len(p) >= 2], selected

def find_bounces(p, k=3, amp=5):
    """Indices of the bounces of a trajectory (t, u, v): local maxima of v (v points down)."""
    v, out = p[:, 2], []
    for j in range(1, len(v) - 1):
        a, b = max(0, j - k), min(len(v), j + k + 1)
        if v[j] == v[a:b].max() and v[j] != v[j - 1] and v[j] - v[a] > amp and v[j] - v[b - 1] > amp:
            out.append(j)
    return out

def draw_table(ax, g):
    """Image frame, table (green) and net (grey), with the colours of the simulation plots."""
    ax.add_patch(plt.Rectangle((0, 0), IMAGE_L, IMAGE_H, fill=False, ec="0.6", lw=1))
    ax.add_patch(plt.Polygon(g["table"], closed=True, fc="green", alpha=0.3, ec="none"))
    net = np.vstack([g["base"], g["top"][::-1]])
    ax.add_patch(plt.Polygon(net, closed=True, fc="gray", alpha=0.4, ec="gray"))

def plot_file(csv_path, geo):
    df = pd.read_csv(csv_path)
    fig, axes = plt.subplots(1, 2, figsize=(16, 5.5))
    for ax, cam in zip(axes, ("A", "B")):
        draw_table(ax, geo[cam])
        trajs, selected = split_trajectories(df, cam)
        for i, (sid, p) in enumerate(trajs):
            col = COLORS[i % len(COLORS)]
            ax.plot(p[:, 1], p[:, 2], color=col, lw=1.2, label=f"{sid} : {p[0, 0]:.2f}-{p[-1, 0]:.2f} s")
            ax.scatter(p[0, 1], p[0, 2], color="k", s=12, zorder=3)          # start
            for j in find_bounces(p):
                ax.scatter(p[j, 1], p[j, 2], color="brown", s=12, zorder=3)  # bounce
        ax.plot([], [], "o", color="k", ms=3, label="départ")
        ax.plot([], [], "o", color="brown", ms=3, label="rebond")
        ax.set_xlim(-0.05 * IMAGE_L, 1.05 * IMAGE_L); ax.set_ylim(1.05 * IMAGE_H, -0.05 * IMAGE_H)
        ax.set_aspect("equal")
        ax.grid(color="0.85", lw=0.8); ax.set_axisbelow(True)
        ax.set_xlabel("x (px)"); ax.set_ylabel("y (px)")
        side = "cam0, côté salle" if cam == "A" else "cam1, côté fenêtre"
        what = "trajectoires d'intérêt" if selected else "trajectoires (côté non renseigné)"
        ax.set_title(f"Caméra {cam} ({side}) : {len(trajs)} {what}")
        ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.suptitle(csv_path.stem.replace("_50Hz", "") + " - trajectoires échantillonnées à 50 Hz")
    fig.tight_layout()
    return fig

def load_projections(path):
    """The two 3x4 projection matrices of the ChArUco calibration file, or None if it is missing."""
    if not path.exists():
        return None
    text = path.read_text()
    proj = json.loads(text[text.index("[["):text.rindex("]]") + 2])  # numbers only -> valid JSON
    return np.array(proj[0]), np.array(proj[1])

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Plot the 50 Hz trajectories of one file.")
    ap.add_argument("--file", default=FILE, help="tracking file name, e.g. Slice_1 or 'Topspins backhand'")
    ap.add_argument("--save", action="store_true", default=SAVE, help="also save the figure in plots/")
    a, _ = ap.parse_known_args()      # parse_known_args: also works with %run in Jupyter
    csv_path = CSV_DIR / f"{a.file}_RT_50Hz.csv"
    if not csv_path.exists():
        names = sorted(p.name[:-len("_50Hz.csv")] for p in CSV_DIR.glob("*_50Hz.csv"))
        raise SystemExit(f"{csv_path.name} not found. Available files: {names}")
    with open(CORNERS_FILE) as f:
        geo = table_geometry(json.load(f), load_projections(CALIB_FILE))
    fig = plot_file(csv_path, geo)
    if a.save:
        OUT_DIR.mkdir(exist_ok=True)
        fig.savefig(OUT_DIR / f"{csv_path.stem}.png", dpi=110, bbox_inches="tight")
    plt.show()