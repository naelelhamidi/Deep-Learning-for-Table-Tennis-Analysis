""" Allows to set the positions of the table's corner according to the first image of the Slice_1 video.
It remains the saim for every other videos since the cameras' settings are unmodified during the recording of the trajectories
It uploaded the file 'calibration_table_corners.json' in the file 'raw_data_tracking' """

import json
import subprocess
import cv2
import matplotlib.pyplot as plt
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent

def read_first_frame(video_path):
    """Return the first frame of a video (OpenCV, fallback to ffmpeg)."""
    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")
    cap = cv2.VideoCapture(str(video_path))
    ok, frame = cap.read()
    cap.release()
    if ok:
        return frame
    print(f"OpenCV cannot decode {video_path.name}, trying ffmpeg...")
    png_path = video_path.with_suffix(".png")  # same name, .png extension
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(video_path),
                    "-frames:v", "1", str(png_path)], check=True)
    frame = cv2.imread(str(png_path))
    if frame is None:
        raise IOError(f"ffmpeg could not extract a frame from {video_path}")
    return frame

def pick_points(video_path, n_points=4):
    """Show the first frame of a video and return the pixel coords of n clicked points."""
    frame = read_first_frame(video_path)
    print(Path(video_path).name, "resolution:", frame.shape[1], "x", frame.shape[0])
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))  # BGR -> RGB
    points = []
    def on_click(event):
        if fig.canvas.toolbar.mode or event.inaxes != ax:  # ignore clicks while zooming
            return
        points.append((event.xdata, event.ydata))
        ax.plot(event.xdata, event.ydata, "r+", ms=15)
        ax.annotate(str(len(points)), (event.xdata, event.ydata), color="r")
        fig.canvas.draw()
        if len(points) == n_points:
            plt.close(fig)
    fig.canvas.mpl_connect("button_press_event", on_click)
    plt.show()
    return points

corners = {"A": pick_points(SCRIPT_DIR / "raw_data_tracking" / "Calibration_cameraA_am0.mkv"),  # camera A = am0 (room side)
           "B": pick_points(SCRIPT_DIR / "raw_data_tracking" / "Calibration_cameraB_am1.mkv")}  # camera B = am1 (window side)e)
with open(SCRIPT_DIR / "raw_data_tracking" / "calibration_table_corners.json", "w") as f:
    json.dump(corners, f, indent=2)