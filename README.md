# AnomalyEventDetection

Unsupervised detection of abnormal events in surveillance video, implementing the spatiotemporal autoencoder from [Abnormal Event Detection in Videos using Spatiotemporal Autoencoder](https://arxiv.org/abs/1701.01546) (Chong and Tay, 2017). The model is trained only on footage of normal activity. At run time, a window of frames that it can't reconstruct well, such as a cyclist or a cart on a pedestrian walkway, is flagged as an anomaly and labelled on the video.

<img src="ReadMeData/AnomalyEventDetection.gif" width="432" height="240">

[Demo video on YouTube](https://www.youtube.com/watch?v=HG30ynuQZxU)

## How it works

<img src="docs/architecture.drawio.svg" alt="Detection pipeline (input, 10-frame window, preprocessing, autoencoder, reconstruction error, threshold, label) and the model's layers">

1. **Preprocessing** (`preprocessing.py`): frames are extracted from the videos (`Vid2Frame`), resized to 227×227, converted to grayscale and normalised over the whole dataset, then saved as NumPy arrays of 10-frame windows (227×227×10×1).
2. **Model** (`ModelWrapper.BuildModel`): a spatial encoder of two `Conv3D` layers, a temporal encoder and decoder of three `ConvLSTM2D` layers, and a spatial decoder of two `Conv3DTranspose` layers, trained to reproduce its input with mean squared error. The ConvLSTM layers keep the spatial layout in their recurrent state, so the model learns both what normal scenes look like and how they move.
3. **Training** (`train.py`): one model per dataset, for up to 50 epochs (batch size 32, Adam), holding out 10% for validation, keeping the checkpoint with the lowest validation loss and stopping early after 10 epochs without improvement.
4. **Detection** (`DeployModel.py`): each 10-frame window is scored by its reconstruction error (the Euclidean distance between input and reconstruction, divided by the number of elements). A window whose error exceeds the threshold for that dataset (0.00026 for UCSD, 0.00040 for Avenue, or your own value) is labelled "Anomalies Detected". The label is drawn on the video, and every window's error and frame counts are logged to `Test History.json`.

## Running it

Requirements: Python 3.7, TensorFlow 2 (`tf.keras`), OpenCV, NumPy, Pillow, tqdm and matplotlib.

**Data.** Download the [UCSD Anomaly Detection Dataset](http://www.svcl.ucsd.edu/projects/anomaly/dataset.html) and/or the [CUHK Avenue Dataset](http://www.cse.cuhk.edu.hk/leojia/projects/detectabnormal/dataset.html) into `Datasets/`. Avenue comes as videos: convert them to frames with `Vid2Frame` first. Then set `paths` in the `__main__` block of `preprocessing.py` to the training folders and run it; it writes `Train_Data/Train_<dataset>.npy`.

**Training.** `python train.py` trains a model for every array in `Train_Data/` and saves `checkpoints/Train_<dataset>_Model.h5` together with its training history.

**Detection.** `DeploySystem` supports four input modes:

| `serve_type` | Input |
|---|---|
| `'real-time'` | the default webcam |
| `'video'` | a video file (`path`) |
| `'frames'` | a folder of frames (`path`, `frames_ext`) |
| `'npy'` | a preprocessed `.npy` array (`path`) |

```python
from DeployModel import DeploySystem

DeploySystem('video', 'checkpoints/Train_AvenueDataset_Model.h5',
             preset_threshold=True, data_model='Avenue', path='clip.mp4')
```

Pass `preset_threshold=False, threshold=<value>` to use your own threshold. `config_gpu=True` caps TensorFlow's GPU memory (`ModelWrapper.TF_GPUsetup`), which avoids the cuDNN "Failed to get convolution algorithm" error described in [issue #1](https://github.com/irdanish11/AnomalyEventDetection/issues/1).

## Results

No quantitative evaluation was done: frame-level AUC and EER, the metrics the paper reports, were not computed on UCSD or Avenue. The thresholds are fixed values chosen for each dataset, not calibrated against labelled frames. The GIF and the YouTube video show the detector running on test footage.

## Versions

- `1.0` (this branch): the 3D spatiotemporal autoencoder described above.
- `v0.1` (branch `Version-1`): an earlier model with time-distributed 2D convolutions and ConvLSTM layers on 128×128 frames, which interleaves each grayscale frame with its Canny edge map.

## Limitations

- The thresholds are fixed per dataset and don't transfer to new cameras or scenes. On a new demo clip, every window scored above the Avenue threshold (`Test History.json`).
- No AUC or EER was measured, so the detector's accuracy isn't quantified.
- The scripts were written and run on Windows: `train.py` splits file paths on `\`, and some settings, such as the dataset folders, are edited in each script's `__main__` block.

## Reference

Yong Shean Chong and Yong Haur Tay. *Abnormal Event Detection in Videos using Spatiotemporal Autoencoder.* International Symposium on Neural Networks (ISNN), 2017. [arXiv:1701.01546](https://arxiv.org/abs/1701.01546)

## License

MIT
