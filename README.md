# Deep Learning for Table Tennis Analysis

Reconstructing the 3D trajectory of a table tennis ball from its 2D position in a video, with a bidirectional LSTM trained on physically simulated trajectories.

## Contents

- [Context and Objective](#context-and-objective)
- [Repository Structure](#repository-structure)
- [Getting Started](#getting-started)
- [Methodology and Progress](#methodology-and-progress)
- [Simulating Trajectories to Build the RNN Training Dataset](#simulating-trajectories-to-build-the-rnn-training-dataset)
- [The Neural Network](#the-neural-network)
- [Validation on Real Stereo Recordings](#validation-on-real-stereo-recordings)
- [References](#references)

## Context and Objective

In professional match videos, tracking provides the ball's 2D position in the image, frame by frame. However, it does not provide its depth: a single point in the image corresponds to an entire line of possible 3D positions. Only bounces on the table resolve this ambiguity, since the ball is then at a known height.

The goal is to estimate the 3D trajectory of each shot.

The 3D coordinate system has its origin at the center of the table, at the height of the playing surface. The x-axis runs along the length of the table (so the plane of the net is x = 0), the y-axis along its width, and the z-axis is vertical.

The ultimate goal is to use these 3D positions to estimate, in real time, the probability of winning the point.

No 3D measurements are available from actual matches. The idea is therefore to rely on the physics of ball flight: we simulate a large number of trajectories whose 3D positions are known, project them onto the camera's image plane, and train a neural network to learn the inverse mapping (2D → 3D).

## Repository Structure

```
Deep-Learning-for-Table-Tennis-Analysis/
├── Simulation_3D_des_trajectoires/      # 1. Physics simulation + camera model -> training dataset
│   ├── Ping_pong_sliderV2.py            #    Interactive viewer: one trajectory, initial conditions set with sliders
│   ├── camera_ext.py                    #    First batch simulator (RK4 + bounce), writes base_trajectoires.csv
│   ├── DataSetSimulee2D.py              #    Main dataset generator: calibrated pinhole camera, 3D + 2D trajectories
│   └── base_trajectoires.csv            #    Output of camera_ext.py
│
├── DeepLearning_3D_Trajectories/        # 2. 2D -> 3D network
│   ├── dataset_trajectoires.csv         #    Training dataset (output of DataSetSimulee2D.py)
│   ├── LSTM_test_hyperparametres.py     #    Baselines, sanity check and hyperparameter search
│   ├── LSTM_optiparameters.py           #    Final training of the selected BiLSTM
│   ├── Weights_trained_BiLSTM.pt        #    Trained weights (output of LSTM_optiparameters.py)
│   ├── normalisation.npz                #    Normalization statistics needed to reuse the weights
│   ├── predicted_trajectories.csv       #    True vs predicted 3D trajectories
│   ├── Trajectories_comparison.py       #    Plots random true vs predicted trajectories
│   └── Trajectories_comparison.png      #    Example output
│
└── 3D_Validation_Trajectories/          # 3. Validation on real stereo recordings
    ├── Dataset_to_validate/             #    Raw recordings (videos + tracking JSON), not versioned
    └── Reconstruction_3D_trajectories/
        ├── Corners_calibration.py       #    Click the table corners on one frame of each camera
        ├── Data_cleaning.ipynb          #    Exploration notebook
        ├── donnees/                     #    Tracking JSON, ChArUco calibration, table corners
        │   └── All_videos/              #    Videos (not versioned) and capture times of each image (*_pts.csv)
        ├── real_timestamps_delivery/
        │   ├── add_real_timestamps.py   #    Adds the real capture time of each image to the tracking JSON
        │   └── json_real_timestamps/    #    Tracking JSON with real timestamps (*_RT.json)
        └── 50Hz_Sampling/
            ├── Interpolation.py         #    Cleans and splits each camera's track, resamples it at 50 Hz
            ├── Plot_sampled_trajectories.py  # Plots the shots of interest of one file on the table
            └── resampled_50Hz/          #    Resampled 2D trajectories of both cameras (*_RT_50Hz.csv)
```

Videos and raw recordings are not stored in the repository (they are listed in `.gitignore`).

## Getting Started

Requirements: Python 3, `numpy`, `pandas`, `matplotlib`, `scipy`, `torch`; `opencv-python` and `ffmpeg` for the validation part.

```bash
pip install numpy pandas matplotlib scipy torch opencv-python
```

Each step can be run independently, since its inputs are already in the repository.

```bash
# 1. Generate simulated trajectories (appended to dataset_trajectoires.csv)
cd Simulation_3D_des_trajectoires
python DataSetSimulee2D.py -n 500 --workers 4     # add 500 trajectories using 4 cores
python DataSetSimulee2D.py -n 5 --visu both       # add 5 trajectories and plot them in 2D and 3D
python DataSetSimulee2D.py --verif                # only display the calibrated camera

# 2. Train the network and compare its predictions with the ground truth
cd ../DeepLearning_3D_Trajectories
python LSTM_test_hyperparametres.py               # optional: reproduce the hyperparameter study
python LSTM_optiparameters.py                     # final training
python Trajectories_comparison.py                 # plot 10 random test trajectories

# 3. Stereo recordings: real timestamps, 50 Hz resampling, plot of one file
cd ../3D_Validation_Trajectories/Reconstruction_3D_trajectories
python real_timestamps_delivery/add_real_timestamps.py
python 50Hz_Sampling/Interpolation.py             # fill FEEDER_SIDE first to keep only the shots of interest
python 50Hz_Sampling/Plot_sampled_trajectories.py --file Slice_1_RT
```

## Methodology and Progress

- [x] Determine the camera projection model (how a 3D point maps to an image point)
- [x] Simulate a large number of known 3D trajectories and project them into 2D
- [x] Train a 2D → 3D neural network
- [ ] Validate the network on real stereo recordings, whose 3D trajectories are reconstructed by triangulation (in progress)
- [ ] Use A. Erades's real-match tracking datasets and other tools to validate the model; add Gaussian noise to the 2D training trajectories if the results are not satisfying
- [ ] Estimate the probability of winning the point from the reconstructed 3D positions

## Simulating Trajectories to Build the RNN Training Dataset

### Generating 3D Trajectories

Trajectories are generated by integrating the equations of motion of the ball between two contacts (racket or table), using a fourth-order Runge–Kutta (RK4) scheme with a fine time step. Three forces are taken into account:

- gravity;
- aerodynamic drag (air resistance, quadratic in velocity);
- the Magnus force, caused by the ball's spin (topspin, backspin, and sidespin).

Each trajectory starts from a randomly sampled initial state: impact position within the playing area, velocity, direction, and spin about all three axes. Only realistic trajectories are retained: they must clear the net and bounce on the opponent's side of the table.

The 3D positions are then sampled at the video frame rate and projected using the camera model to produce 2D trajectories that have the same characteristics as real tracking data.

### The Camera Model: Projecting Trajectories into 2D

The camera model links the simulated world (known 3D positions) to the real world (2D positions only). The broadcast camera is assumed to remain the same across all matches, and zoom and other disturbances are disregarded. It is calibrated once using reference points with known dimensions (table corners and net), and then validated against additional known points that were not used during calibration, to check that they are projected to the correct image locations.

This step is critical: if the virtual camera used in the simulation differs from the real camera, the network will learn an incorrect 2D → 3D mapping, introducing a systematic bias that training cannot correct. Since the camera is positioned far from the table, perspective effects are relatively weak. Depth is therefore the least constrained dimension by the image and the one most sensitive to calibration errors.

### Validation of the Simulation

A separate validation script is used to assess the realism of the simulated trajectories. It overlays them with real trajectories obtained from tracking data to check whether the simulation (physics + projection) accurately reproduces what is observed in actual matches.

The final dataset consists of thousands of trajectories, to which Gaussian noise will be added to simulate the measurement uncertainty inherent in real-match tracking data.

## The Neural Network

### The Problem

This is a supervised sequence regression task: the input is a sequence of 2D positions (x_px, y_px), with variable length, and the output is the corresponding 3D position (x_m, y_m, z_m) at each frame. Training minimizes the mean squared error (MSE) between the network's predictions and the ground-truth 3D positions from the simulations. The error is measured in centimeters, separately for each axis.

### Why a Bidirectional LSTM?

**LSTM**: a network with memory that processes the sequence frame by frame, retaining the information that matters. This is essential here: an isolated 2D position is insufficient to recover depth. It is the shape of the entire trajectory that provides the necessary information (gravity provides the scale, while table bounces provide an anchor).

**Bidirectional**: the network processes the trajectory in both directions, allowing the depth estimate at any given frame to rely on both past and future information (for example, the subsequent bounce). Since trajectories are reconstructed offline, this is perfectly acceptable, and it has proven to deliver by far the largest performance improvement.

### Training and Network Optimization

**Trajectory-level split (70 % training / 15 % validation / 15 % test)**: no trajectory is ever split across different subsets, ensuring that the test set genuinely contains previously unseen trajectories.

**Input and output normalization, computed using the training set only**: brings x, y, and z to comparable scales (otherwise, x, which ranges over ±2.9 m, would dominate z) and prevents information leakage into the test set. Errors are subsequently converted back into centimeters.

**Variable-length sequences: zero-padding + packing**: trajectories range from 12 to 83 frames. Packing prevents the LSTM from processing padding zeros, which is particularly important for a bidirectional network.

**Masked loss function**: the MSE ignores padded frames, ensuring that only actual frames contribute to the error.

**One 3D output per frame**: the network reconstructs the entire 3D trajectory, from which the relevant positions (at impact and at the net) can then be extracted.

**Adam optimizer**: adaptively adjusts the learning rate for each parameter. It converges quickly and is relatively insensitive to hyperparameter tuning, making it a good default choice for an LSTM.

**Gradient clipping**: limits the gradient magnitude at each update to prevent exploding gradients (which can cause training to diverge and produce NaN values).

**LSTM gates**: these, rather than gradient clipping, address the vanishing gradient problem. This is the main reason for using an LSTM instead of a standard recurrent neural network, particularly when dealing with longer sequences.

**Early stopping**: validation error is monitored during training, which stops when performance no longer improves. The best-performing model is then restored. This helps prevent overfitting while reducing computational cost.

**Baselines**: two reference models are used to assess the network's performance: a mean-value predictor and a feedforward network without memory that processes each point independently.

**Sanity check**: the network must be able to overfit a very small batch of trajectories (error ≈ 0). Otherwise, there is likely a bug, and there is no point in tuning hyperparameters until it has been fixed.

### Hyperparameter Selection

To identify the optimal neural network architecture, several networks with different configurations are trained and compared, retaining only the one that minimizes the error function while keeping computational time reasonable.

Experiments were conducted on a subset of 2,000 trajectories (maximum of 40 epochs, with early stopping), changing one parameter at a time, in order of expected impact: network directionality → learning rate → model capacity (number of layers × number of neurons).

The error plateaus as early as two layers: the largest network (3 × 128) provides only a marginal improvement despite requiring 3.5 times as much computation. We also observe that the error along the y-axis remains around 4.6 to 5 cm, regardless of network size. This indicates that model capacity is not the limiting factor in depth estimation.

The following configuration was therefore selected:

- Type: Bidirectional LSTM
- Layers: 2
- Hidden units per layer: 64
- Optimizer: Adam, learning rate 3e-3
- Batch size: 32
- Gradient clipping: 1.0
- Early stopping: patience of 10 epochs (maximum of 100 epochs)

## Validation on Real Stereo Recordings

To test the network on real data, shots were recorded with two cameras placed on either side of the table: camera A (`camA`, room side) and camera B (`camB`, window side). The ball is tracked in both videos, and its 3D trajectory can be reconstructed by triangulation, giving a reference to compare the network's predictions with.

### Data

- **Tracking JSON** (one per recording: slices, topspins, sidespins, long rallies): 2D position of the ball in each camera, plus a 3D position computed by the tracking tool.
- **Calibration**: 3 × 4 projection matrix of each camera, obtained with a ChArUco board (`donnees/calibration_ChArUco`), and pixel coordinates of the four table corners in each camera (`donnees/calibration_table_corners.json`).

### Synchronization of the Two Cameras

The 3D positions given by the tracking tool are imprecise because the two cameras are not synchronized:

- each camera actually records about 36 to 40 images per second, at irregular intervals, although the video files are labeled 60 fps;
- the tracking tool places both cameras on a common 60 Hz grid and, for each slot, uses the image of each camera closest in time. The two images used for one 3D point can therefore be taken up to a few tens of milliseconds apart, and repeated values appear in the 2D data.

Each video frame carries its real capture time (Unix time, same clock for both cameras). `add_real_timestamps.py` recovers, for every row of the tracking data, the video frame used by the tool and its real capture time. The grid rule is verified on 94 to 98 % of the rows for every recording. The resulting files are in `json_real_timestamps/`.

### Resampling at 50 Hz

`Interpolation.py` builds, for each camera, the series of real images with their capture times, removes the jumps of the tracking to another ball, and splits the series into trajectories (tracking gaps, racket hits). Each trajectory is then interpolated linearly and resampled on a common 50 Hz grid, the frame rate of the simulated training trajectories. The shots of interest (the ones hit towards the player who feeds the balls) are flagged from the side where that player stood, given for each recording in `FEEDER_SIDE`. `Plot_sampled_trajectories.py` displays them on the table, one recording at a time.

### Next Steps

1. Triangulate the resampled trajectories of the shots of interest.
2. Check the reconstruction (reprojection error, vertical acceleration close to g) and compare it with the tool's 3D positions and with the network's predictions.

## References

- A. Erades, R. Vuillemot. How Camera Angle Impact Table Tennis Ball Bounce Tracking. Sports Physics, 2025. https://eradesaymeric.github.io/pdf/paper_2025_sports_physics.pdf
- A. Frachet, R. Vuillemot, A. Erades (2026). Analyse avancée de matchs de tennis de table [Advanced Table Tennis Match Analysis]. Applied Research Project, École Centrale de Lyon, LIRIS Laboratory.
- G. Calmet, A. Erades, R. Vuillemot. Exploring Table Tennis Analytics: Domination, Expected Score and Shot Diversity. Machine Learning and Data Mining for Sports Analytics, Turin, 2023. https://hal.science/hal-04240982/file/_MLSA23__Analyzing_Table_Tennis_Games_using_Detailed_Sports_Data.pdf
