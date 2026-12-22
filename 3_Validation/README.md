# Validation on Real Recordings

The network is trained on simulated trajectories only. To test it on real ones, shots were recorded with two cameras placed on either side of the table: camera A (room side) and camera B (window side). Seeing the ball from two points of view makes it possible to compute its 3D trajectory by triangulation, which gives a reference for the network.

## Processing Steps

All the files are in `Reconstruction_3D_trajectories/`.

| Step | Script | Input | Output |
|---|---|---|---|
| 0 | `Corners_calibration.py` | One image of each camera | `donnees/calibration_table_corners.json` |
| 1 | `real_timestamps/add_real_timestamps.py` | `donnees/<name>.json` and the two videos | `csv_real_timestamps/<name>_RT.csv` |
| 2 | `50Hz_Sampling/Interpolation.py` | `<name>_RT.csv` | `resampled_50Hz/<name>_RT_50Hz.csv` |
| 3 | `50Hz_Sampling/Plot_sampled_trajectories.py` | `<name>_RT_50Hz.csv` | Figure |

Steps 0 and 1 need the videos, which are not in the repository, but their results are: start from step 2.

```bash
cd Reconstruction_3D_trajectories/50Hz_Sampling
python Interpolation.py
python Plot_sampled_trajectories.py --file Slice_1
```

Available recordings: `Slice_1`, `Slice_2`, `Slice_backhand`, `Topspins`, `Topspins_backhand`, `Sidespins`, `Long_rally_1`, `Long_rally_2`.

## Data (`donnees/`)

- **`<name>.json`**: export of the tracking tool. 2D position of the ball in each camera, and a 3D position computed by the tool.
- **`calibration_ChArUco`**: 3 × 4 projection matrix of each camera, obtained with a ChArUco board.
- **`calibration_table_corners.json`**: pixels of the four table corners in each camera.

## Step 1: Synchronizing the Two Cameras

The 3D positions given by the tracking tool are imprecise because the two cameras are not synchronized:

- each camera actually records **36 to 40 images per second**, at irregular intervals, although the video files are labeled 60 fps;
- the tool places both cameras on a common 60 Hz grid and, for each slot, uses the image of each camera closest in time. The two images behind one 3D point can therefore be a few tens of milliseconds apart, and the same image is often used twice.

Fortunately, each image is stored in the video with its capture time, given by the clock of the computer, the same for both cameras. `add_real_timestamps.py` reads these times with `ffprobe`, finds the image used by the tool in each slot, and writes its real capture time next to the position of the ball. This reconstruction of how the tool works agrees with the data on 94 to 98 % of the rows.

## Step 2: Cleaning and Resampling at 50 Hz

For each camera separately, `Interpolation.py`:

1. keeps one row per real image, with its capture time;
2. removes the images where the tracking jumps to another ball, and splits the series where the ball is lost or replaced by another one;
3. splits the series at each racket hit, detected when the ball changes direction. Table bounces are not split: they are part of a shot, as in the simulation;
4. interpolates linearly inside each trajectory and resamples both cameras at the same instants, at 50 Hz like the training trajectories;
5. marks the shots of interest, the ones hit towards the player who feeds the balls. The side where this player stood is given for each recording in `FEEDER_SIDE`.

Output columns: `t`, `uA`, `vA`, `uB`, `vB` (pixels), `segA`, `segB` (trajectory number), `interestA`, `interestB`.

## Next Steps

1. Triangulate the shots of interest to obtain their 3D trajectories.
2. Check them: reprojection error, vertical acceleration close to g, comparison with the 3D positions of the tool.
3. Compare them with the network. It was trained for the broadcast camera of the match videos, not for cameras A and B, so their pixels cannot be used directly: the triangulated trajectories will be projected into the simulated broadcast camera, given to the network, and its 3D output compared with the triangulated trajectories.
