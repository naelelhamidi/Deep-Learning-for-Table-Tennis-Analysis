"""Click the table corners and the net in the first image of each calibration video.

Each point has a known 3D position on the table, so it can be used to correct the camera calibration.
Unlike Corners_calibration.py, a point outside the image (or hidden) can be skipped.

Table frame (m): origin at the centre of the table surface, z up.
  x along the length: end 1 = table end on the LEFT of image A (x < 0), end 2 = on the right (x > 0).
  y across: side 1 = side of the table NEAREST to camera A (y < 0), side 2 = far side (y > 0).
Camera B faces camera A: in image B, end 1 is on the RIGHT and side 1 at the TOP (far from camera B).
Fill in the dimensions below with your measurements (default values: regulation table and net).

Controls: left click = place the point asked in the title, n = point not visible (skip),
backspace = undo the last point. The zoom tool of the toolbar can be used (clicks are ignored while it is on).
Output: raw_data_tracking/calibration_table_net_points.json
"""
import json
import subprocess
from pathlib import Path
import cv2
import matplotlib.pyplot as plt

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR / "raw_data_tracking"
VIDEOS = {"A": DATA_DIR / "Calibration_cameraA_am0.mkv",   # camera A = am0 (room side)
          "B": DATA_DIR / "Calibration_cameraB_am1.mkv"}   # camera B = am1 (window side)
OUTPUT = DATA_DIR / "calibration_table_net_points.json"

TABLE_LENGTH = 2.74   # m
TABLE_WIDTH = 1.525   # m
NET_LENGTH = 1.83     # m, from the outer side of one post to the other
NET_HEIGHT = 0.1525   # m, top of the net above the table surface
NET_BOTTOM_HEIGHT = 0.0  # m, bottom of the net at its outer ends, above the table surface (negative if below)

L, W, N, H, B = TABLE_LENGTH / 2, TABLE_WIDTH / 2, NET_LENGTH / 2, NET_HEIGHT, NET_BOTTOM_HEIGHT
POINTS = [  # (name, instruction, 3D position in the table frame)
    ("corner_end1_side1", "table corner: end 1 (left in image A), side 1 (near camera A)", (-L, -W, 0)),
    ("corner_end1_side2", "table corner: end 1 (left in image A), side 2 (far from camera A)", (-L, W, 0)),
    ("corner_end2_side2", "table corner: end 2 (right in image A), side 2 (far from camera A)", (L, W, 0)),
    ("corner_end2_side1", "table corner: end 2 (right in image A), side 1 (near camera A)", (L, -W, 0)),
    ("net_bottom_side1", "bottom of the net at the table edge, side 1", (0, -W, 0)),
    ("net_bottom_side2", "bottom of the net at the table edge, side 2", (0, W, 0)),
    ("net_end_bottom_side1", "bottom of the net at its outer end, side 1", (0, -N, B)),
    ("net_end_bottom_side2", "bottom of the net at its outer end, side 2", (0, N, B)),
    ("post_top_side1", "top of the net at the outer post, side 1", (0, -N, H)),
    ("post_top_side2", "top of the net at the outer post, side 2", (0, N, H)),
]

def read_first_frame(video_path):
    """First frame of a video in RGB (OpenCV, fallback to ffmpeg)."""
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")
    cap = cv2.VideoCapture(str(video_path))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        png = video_path.with_suffix(".png")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(video_path), "-frames:v", "1", str(png)],
                       check=True)
        frame = cv2.imread(str(png))
        if frame is None:
            raise IOError(f"No frame could be read from {video_path}")
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

def draw_points(ax, clicked):
    """Numbered red crosses on the clicked points (skipped points are not drawn)."""
    for k, uv in enumerate(clicked, start=1):
        if uv is not None:
            ax.plot(*uv, "r+", ms=15, mew=1.5)
            ax.annotate(str(k), uv, color="r", xytext=(5, 5), textcoords="offset points")

def pick_points(cam, image, reference=None):
    """Click the POINTS in one image, in order. reference = (image A, points of A), shown on the left for camera B."""
    clicked = []
    if reference is None:
        fig, ax = plt.subplots(figsize=(14, 8))
    else:
        fig, (ax_ref, ax) = plt.subplots(1, 2, figsize=(20, 7))
        ax_ref.imshow(reference[0]); draw_points(ax_ref, reference[1])
        ax_ref.set_title("Camera A (reference: same numbers = same physical points)\n"
                         "B faces A: what is on the left of image A is on the right of image B, top <-> bottom")
        ax_ref.axis("off")

    def refresh():
        ax.clear(); ax.imshow(image); draw_points(ax, clicked); ax.axis("off")
        if len(clicked) < len(POINTS):
            hint = "\nin image B: end 1 = RIGHT, side 1 = TOP (far from camera B)" if cam == "B" else ""
            ax.set_title(f"Camera {cam}, point {len(clicked) + 1}/{len(POINTS)}: {POINTS[len(clicked)][1]}{hint}\n"
                         "click = place | n = not visible | backspace = undo", fontsize=10)
        fig.canvas.draw_idle()

    def on_click(event):
        if getattr(fig.canvas.toolbar, "mode", "") or event.inaxes != ax or event.button != 1:
            return
        clicked.append((float(event.xdata), float(event.ydata)))
        finish_or_refresh()

    def on_key(event):
        if event.key == "n":
            clicked.append(None)
        elif event.key == "backspace" and clicked:
            clicked.pop()
        else:
            return
        finish_or_refresh()

    def finish_or_refresh():
        if len(clicked) == len(POINTS):
            plt.close(fig)
        else:
            refresh()

    fig.canvas.mpl_connect("button_press_event", on_click)
    fig.canvas.mpl_connect("key_press_event", on_key)
    refresh()
    plt.show()
    if len(clicked) < len(POINTS):
        raise SystemExit(f"Window closed before the end (camera {cam}): nothing saved.")
    return clicked

if __name__ == "__main__":
    images = {cam: read_first_frame(path) for cam, path in VIDEOS.items()}
    uv = {"A": pick_points("A", images["A"])}
    uv["B"] = pick_points("B", images["B"], reference=(images["A"], uv["A"]))
    result = {
        "dimensions_m": {"table_length": TABLE_LENGTH, "table_width": TABLE_WIDTH,
                         "net_length": NET_LENGTH, "net_height": NET_HEIGHT, "net_bottom_height": NET_BOTTOM_HEIGHT},
        "frame": "origin at the table centre, z up; end 1 (x < 0) = left in image A; side 1 (y < 0) = near camera A",
        "points": {name: {"xyz": list(xyz), "A": uv["A"][k], "B": uv["B"][k]}
                   for k, (name, _, xyz) in enumerate(POINTS)},
    }
    with open(OUTPUT, "w") as f:
        json.dump(result, f, indent=2)
    for cam in "AB":
        n = sum(p is not None for p in uv[cam])
        print(f"Camera {cam}: {n}/{len(POINTS)} points clicked" + (" (at least 6 recommended)" if n < 6 else ""))
    print("Saved:", OUTPUT.relative_to(SCRIPT_DIR))
