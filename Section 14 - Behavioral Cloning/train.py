import argparse
import os
import random
import ntpath

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import cv2
from sklearn.utils import shuffle
from sklearn.model_selection import train_test_split

import keras
from keras.models import Sequential, load_model
from keras.layers import Input, Conv2D, Flatten, Dense
from keras.optimizers import Adam

parser = argparse.ArgumentParser()
parser.add_argument('--epochs', type=int, default=10)
parser.add_argument('--steps', type=int, default=300, help='steps per epoch')
parser.add_argument('--val-steps', type=int, default=100)
parser.add_argument('--seed', type=int, default=0, help='change it if a run gets stuck')
parser.add_argument('--no-show', action='store_true', help='do not open plot windows')
args = parser.parse_args()

random.seed(args.seed)
np.random.seed(args.seed)
keras.utils.set_random_seed(args.seed)

# ---------------------------------------------------------------
# 1. Load the driving log
# (run first, once, in the terminal:  git clone https://github.com/rslim087a/track)
# ---------------------------------------------------------------
datadir = 'track'
columns = ['center', 'left', 'right', 'steering', 'throttle', 'reverse', 'speed']
data = pd.read_csv(os.path.join(datadir, 'driving_log.csv'), names=columns)


def path_leaf(path):
    head, tail = ntpath.split(path)
    return tail


for col in ['center', 'left', 'right']:
    data[col] = data[col].apply(path_leaf)

# ---------------------------------------------------------------
# 2. Balance the steering data (too many samples near 0)
# ---------------------------------------------------------------
num_bins = 25
samples_per_bin = 400
hist, bins = np.histogram(data['steering'], num_bins)
center = (bins[:-1] + bins[1:]) * 0.5

steer = data['steering'].values
remove_list = []
for j in range(num_bins):
    idx = np.where((steer >= bins[j]) & (steer <= bins[j + 1]))[0]
    idx = shuffle(idx)
    remove_list.extend(idx[samples_per_bin:])

print('total data:', len(data))
remove_list = np.unique(remove_list)
data = data.drop(data.index[remove_list]).reset_index(drop=True)
print('removed:', len(remove_list))
print('remaining:', len(data))

hist2, _ = np.histogram(data['steering'], num_bins)
plt.figure(figsize=(10, 3))
plt.bar(center, hist2, width=0.05)
plt.plot((data['steering'].min(), data['steering'].max()), (samples_per_bin, samples_per_bin))
plt.title('Steering distribution after balancing')
plt.savefig('steering_distribution.png')
if not args.no_show:
    plt.show()


# ---------------------------------------------------------------
# 3. Build image paths + steering (center, left +0.15, right -0.15)
# ---------------------------------------------------------------
def load_img_steering(datadir, df):
    image_path = []
    steering = []
    for i in range(len(df)):
        row = df.iloc[i]
        angle = float(row['steering'])
        image_path.append(os.path.join(datadir, row['center'].strip()))
        steering.append(angle)
        image_path.append(os.path.join(datadir, row['left'].strip()))
        steering.append(angle + 0.15)
        image_path.append(os.path.join(datadir, row['right'].strip()))
        steering.append(angle - 0.15)
    return np.asarray(image_path), np.asarray(steering)


image_paths, steerings = load_img_steering(os.path.join(datadir, 'IMG'), data)
X_train, X_valid, y_train, y_valid = train_test_split(
    image_paths, steerings, test_size=0.2, random_state=6)
print('Training Samples: {}\nValid Samples: {}'.format(len(X_train), len(X_valid)))


# ---------------------------------------------------------------
# 4. Augmentation (plain OpenCV/numpy, no imgaug needed)
# ---------------------------------------------------------------
def zoom(image):
    h, w = image.shape[:2]
    scale = np.random.uniform(1.0, 1.3)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), 0, scale)
    return cv2.warpAffine(image, M, (w, h), borderMode=cv2.BORDER_REPLICATE)


def pan(image):
    h, w = image.shape[:2]
    tx = np.random.uniform(-0.1, 0.1) * w
    ty = np.random.uniform(-0.1, 0.1) * h
    M = np.float32([[1, 0, tx], [0, 1, ty]])
    return cv2.warpAffine(image, M, (w, h), borderMode=cv2.BORDER_REPLICATE)


def img_random_brightness(image):
    factor = np.random.uniform(0.2, 1.2)
    return np.clip(image.astype(np.float32) * factor, 0, 255).astype(np.uint8)


def img_random_flip(image, steering_angle):
    image = cv2.flip(image, 1)
    return image, -steering_angle


def random_augment(image_path, steering_angle):
    image = mpimg.imread(image_path)
    if np.random.rand() < 0.5:
        image = pan(image)
    if np.random.rand() < 0.5:
        image = zoom(image)
    if np.random.rand() < 0.5:
        image = img_random_brightness(image)
    if np.random.rand() < 0.5:
        image, steering_angle = img_random_flip(image, steering_angle)
    return image, steering_angle


# ---------------------------------------------------------------
# 5. Preprocessing + batch generator
# ---------------------------------------------------------------
def img_preprocess(img):
    img = img[60:135, :, :]
    img = cv2.cvtColor(img, cv2.COLOR_RGB2YUV)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    img = cv2.resize(img, (200, 66))
    img = img / 255
    return img


def batch_generator(image_paths, steering_ang, batch_size, istraining):
    while True:
        batch_img = []
        batch_steering = []
        for _ in range(batch_size):
            random_index = random.randint(0, len(image_paths) - 1)
            if istraining:
                im, steering = random_augment(image_paths[random_index],
                                              steering_ang[random_index])
            else:
                im = mpimg.imread(image_paths[random_index])
                steering = steering_ang[random_index]
            batch_img.append(img_preprocess(im))
            batch_steering.append(steering)
        yield (np.asarray(batch_img, dtype=np.float32),
               np.asarray(batch_steering, dtype=np.float32))


# ---------------------------------------------------------------
# 6. NVIDIA model
# ---------------------------------------------------------------
def nvidia_model():
    model = Sequential([
        Input(shape=(66, 200, 3)),
        Conv2D(24, (5, 5), strides=(2, 2), activation='elu'),
        Conv2D(36, (5, 5), strides=(2, 2), activation='elu'),
        Conv2D(48, (5, 5), strides=(2, 2), activation='elu'),
        Conv2D(64, (3, 3), activation='elu'),
        Conv2D(64, (3, 3), activation='elu'),
        Flatten(),
        Dense(100, activation='elu'),
        Dense(50, activation='elu'),
        Dense(10, activation='elu'),
        Dense(1),
    ])
    model.compile(loss='mse', optimizer=Adam(learning_rate=1e-3))
    return model


model = nvidia_model()
model.summary()

class SaveBest(keras.callbacks.Callback):
    """Saves model.h5 whenever val_loss improves, and stops a run that is stuck."""

    def __init__(self, path):
        super().__init__()
        self.path, self.best = path, float('inf')

    def on_epoch_end(self, epoch, logs=None):
        v = (logs or {}).get('val_loss')
        if v is None:
            return
        if v < self.best:
            self.best = v
            self.model.save(self.path)
            print(f'   -> saved {self.path} (val_loss {v:.4f})')
        # predicting a constant gives val_loss around 0.10-0.12 on this data
        if epoch == 3 and v > 0.10:
            print('   !! val_loss is still at the "constant prediction" level after 4 epochs.')
            print('   !! This run is stuck. Stopping: run again with  --seed 1  (or 2).')
            self.model.stop_training = True


history = model.fit(
    batch_generator(X_train, y_train, 100, True),
    steps_per_epoch=args.steps,
    epochs=args.epochs,
    validation_data=batch_generator(X_valid, y_valid, 100, False),
    validation_steps=args.val_steps,
    callbacks=[SaveBest('model.h5')],
    verbose=2,
)

# ---------------------------------------------------------------
# 7. Quick check of the saved (best) model on validation images
# ---------------------------------------------------------------
best = load_model('model.h5', compile=False)
Xv, yv = next(batch_generator(X_valid, y_valid, 500, False))
pv = best.predict(Xv, verbose=0).flatten()
corr = float(np.corrcoef(pv, yv)[0, 1]) if pv.std() > 0 else 0.0
print()
print('Check on 500 validation images')
print(f'  prediction spread (std): {pv.std():.3f}   (true: {yv.std():.3f})')
print(f'  correlation pred/true  : {corr:.3f}')
print(f'  MSE model              : {np.mean((pv - yv) ** 2):.4f}   (always-zero: {np.mean(yv ** 2):.4f})')
if pv.std() < 0.03 or corr < 0.4:
    print('  RESULT: model did NOT learn well. Run again with --seed 1 (or train longer).')
else:
    print('  RESULT: model learned. OK to use with drive.py.')

plt.figure()
plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])
plt.legend(['training', 'validation'])
plt.title('Loss')
plt.xlabel('Epoch')
plt.savefig('loss.png')
if not args.no_show:
    plt.show()