# Self-Driving Car: Lane & Vehicle Detection + Behavioral Cloning

A computer-vision / deep-learning project with two parts:

1. **Perception (Section 5):** detect lane lines on road video with OpenCV (Canny + Hough Transform), and detect vehicles with YOLO.
2. **Driving (Section 14):** train a CNN (NVIDIA model) to predict the steering angle from the front-camera image, then let it drive a car in the Udacity simulator.

The base code comes from a self-driving-cars online course. I updated it to run on current library versions (Keras 3, pandas 3, NumPy 2) and added my own scripts, marked below.

## Project structure

```
Section 5 Resources (Finding Lanes)/
  Source Code/
    lanes_yolo.py     lane detection (based on the course code) + YOLO vehicle detection
                      on any video, and saves the result video
Section 14 - Behavioral Cloning/
  train.py            my updated training script (Keras 3)
  test_model.py       checks the trained model against the recorded data (no simulator needed)
  drive.py            connects the model to the simulator
  model.h5            trained model
```

Other course sections (the neural-network basics) are not included here.

## Setup

Python 3.10 - 3.12 is recommended (TensorFlow does not support newer versions yet).

```bash
python -m venv venv
# Windows PowerShell:  .\venv\Scripts\Activate.ps1
# macOS / Linux:       source venv/bin/activate
pip install -r requirements.txt
```

## Part 1: lanes and vehicles (Section 5)

```bash
cd "Section 5 Resources (Finding Lanes)/Source Code"

# lane lines + vehicles (downloads the small YOLO weights on first run)
python lanes_yolo.py --video my_video.mp4 --out result.mp4 --skip 3
```

The script needs the `ultralytics` package (included in `requirements.txt`).
The lane detection works like the course code (grayscale, Gaussian blur, Canny edges,
region of interest, Hough transform, average slope/intercept), with extras: it does not crash when a
lane line is missing, lines are smoothed over time, and areas where vehicles were detected are
removed before looking for lane lines.

Useful options for `lanes_yolo.py`: `--no-show`, `--show-roi` (draw the lane search area), `--roi`, `--conf`, `--smooth`, `--hold-boxes`, `--hold-lines`. Run with `--help` for the full list.

Notes:
- Works best on videos from a camera mounted on the windshield (no dashboard in view) with clear lane markings.
- Each lane is drawn as a straight line, so sharp curves are not followed.

## Part 2: behavioral cloning (Section 14)

1. Download the training data inside the Section 14 folder:
   ```bash
   cd "Section 14 - Behavioral Cloning"
   git clone https://github.com/rslim087a/track
   ```
2. Train (saves `model.h5`):
   ```bash
   python train.py
   ```
   If a run gets stuck (the script tells you), try `python train.py --seed 1`.
3. Check the model without the simulator:
   ```bash
   python test_model.py
   ```
4. Download the Udacity simulator (Term 1): https://github.com/udacity/self-driving-car-sim
   Start it, choose the first track (Lake Track) and **Autonomous Mode**.
5. In another terminal:
   ```bash
   python drive.py
   ```

Notes:
- The model is trained only on the first track, so it does not drive well on the other one.
- The simulator is an old Unity build and may crash on some Windows laptops.

## Results

Add your own results here, for example:

- `test_model.py`: model MSE ___ vs always-straight MSE ___, correlation ___
- Screenshots / short video of the car driving and of the lane + vehicle detection (put small files in a `demo/` folder)

## Credits

- Course code and the training data: https://github.com/rslim087a/track
- Simulator: https://github.com/udacity/self-driving-car-sim
- Vehicle detection: [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)
- Model architecture: NVIDIA, "End to End Learning for Self-Driving Cars"