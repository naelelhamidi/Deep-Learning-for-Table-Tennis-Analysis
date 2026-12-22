# The Neural Network (2D → 3D)

The network receives the 2D positions of the ball in the image (x_px, y_px), frame by frame, and returns its 3D position (x_m, y_m, z_m) at each frame. It is trained on simulated trajectories, for which the 3D positions are known.

![True (blue) and predicted (red) trajectories of the test set](Trajectories_comparison.png)

## Files

| File | Role |
|---|---|
| `LSTM_test_hyperparameters.py` | Trains the different networks, compares them, then trains the best one on all the trajectories and saves its weights |
| `LSTM_optiparameters.py` | Loads these weights and passes all the 2D trajectories through the network (no training) |
| `Trajectories_comparison.py` | Plots random true vs predicted trajectories |
| `dataset_trajectoires.csv` | 10,221 simulated trajectories, created by `1_Simulation/Simulation.ipynb` |
| `Weights_trained_BiLSTM.pt`, `normalisation.npz` | Trained weights, and the statistics needed to use them |
| `predicted_trajectories.csv` | True and predicted positions of all the trajectories; the `split` column gives their set (train, val or test) |

## Results

Test set: 1,534 simulated trajectories, without measurement noise.

| Model | RMSE x | RMSE y | RMSE z |
|---|---|---|---|
| Always predicting the mean position | 141 cm | 42 cm | 21 cm |
| Feedforward network without memory * | 5.5 cm | 26.6 cm | 14.0 cm |
| **Bidirectional LSTM** | **1.6 cm** | **2.6 cm** | **1.4 cm** |

The mean 3D error is 2.5 cm. Without memory, y and z cannot be separated: one point in the image is not enough to recover the depth.

\* Trained on a subset of 2,000 trajectories and evaluated on its validation set, so only an order of magnitude.

## Why a Bidirectional LSTM?

**LSTM**: a network with memory that processes the sequence frame by frame, retaining the information that matters. It is the shape of the entire trajectory that gives the depth: gravity provides the scale, and table bounces provide an anchor.

**Bidirectional**: the network reads the trajectory in both directions, so the estimate at any given frame relies on both past and future information (for example, the next bounce). It brings by far the largest improvement. In return, the shot must be finished before its trajectory can be reconstructed.

## Training

- **Split by trajectory (70 % training / 15 % validation / 15 % test)**: a trajectory is never cut between two sets, so the test set only contains trajectories the network has never seen.
- **Normalization, computed on the training set only**: brings x, y and z to comparable scales, without leaking information from the test set.
- **Zero-padding + packing**: trajectories have 12 to 83 frames. Packing prevents the LSTM from processing the zeros added to give them the same length.
- **Masked loss**: the mean squared error (MSE) ignores the padded frames.
- **Adam optimizer**: adapts the learning rate of each parameter; converges quickly without much tuning.
- **Gradient clipping**: limits the size of the updates, to prevent the training from diverging.
- **Early stopping**: training stops when the validation error no longer improves, and the best network is restored. This limits overfitting.
- **Sanity check**: the network must be able to learn a single batch by heart (error ≈ 0). Otherwise there is a bug to fix before tuning anything.

## Choice of the Hyperparameters

The tests use 2,000 trajectories (at most 40 epochs, with early stopping) and change one parameter at a time, in order of expected impact: direction of the network, learning rate, then capacity (layers × hidden units).

The error no longer improves much beyond two layers: the largest network (3 × 128) brings only a marginal gain for 3.5 times more computation. In these tests, the error along y stays around 4.6 to 5 cm whatever the size of the network, so capacity is not what limits the depth estimation.

Selected configuration:

| Parameter | Value |
|---|---|
| Type | Bidirectional LSTM |
| Layers × hidden units | 2 × 64 |
| Optimizer | Adam, learning rate 3e-3 |
| Batch size | 32 |
| Gradient clipping | 1.0 |
| Early stopping | patience of 10 epochs, 100 epochs at most |

## Usage

The scripts can be run from any folder.

```bash
python LSTM_test_hyperparameters.py                    # compare the networks, train the best one, save its weights
python LSTM_optiparameters.py                          # pass all the 2D trajectories through this network
python Trajectories_comparison.py                      # plot 10 random test trajectories
```

The first script **replaces the saved weights**, and is not needed to use the network already trained. It can also run a single step:

```bash
python LSTM_test_hyperparameters.py baselines sanity   # checks made before the search
python LSTM_test_hyperparameters.py tests              # compare the networks, without saving any weights
python LSTM_test_hyperparameters.py final              # train the selected configuration above, without the search
```

The best network is the one with the lowest validation error, whatever its size. The ranking of all the networks compared is displayed and saved in `hyperparameters_results.csv`.

The split depends on the dataset: if trajectories are added to `dataset_trajectoires.csv`, the network must be trained again. Otherwise, trajectories it has already seen could end up in the test set.
