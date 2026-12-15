import os
import ntpath
import random

import numpy as np
import pandas as pd
import cv2
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from keras.models import load_model

datadir = 'track'
columns = ['center', 'left', 'right', 'steering', 'throttle', 'reverse', 'speed']
data = pd.read_csv(os.path.join(datadir, 'driving_log.csv'), names=columns)
data['center'] = data['center'].apply(lambda p: ntpath.split(p)[1])


def img_preprocess(img):
    img = img[60:135, :, :]
    img = cv2.cvtColor(img, cv2.COLOR_RGB2YUV)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    img = cv2.resize(img, (200, 66))
    img = img / 255
    return img


model = load_model('model.h5', compile=False)

random.seed(1)
idx = random.sample(range(len(data)), 300)

raw, X, y = [], [], []
for i in idx:
    path = os.path.join(datadir, 'IMG', data['center'].iloc[i].strip())
    img = mpimg.imread(path)
    raw.append(img)
    X.append(img_preprocess(img))
    y.append(float(data['steering'].iloc[i]))

X = np.array(X, dtype=np.float32)
y = np.array(y)
pred = model.predict(X, verbose=0).flatten()

mse = np.mean((pred - y) ** 2)
baseline = np.mean(y ** 2)  # error if the model always predicted 0 (go straight)
corr = np.corrcoef(pred, y)[0, 1]
print(f'Model MSE:             {mse:.4f}')
print(f'Always-straight MSE:   {baseline:.4f}')
print(f'Correlation pred/true: {corr:.3f}')
print('Good sign: model MSE lower than always-straight MSE, correlation clearly above 0.')

# Plot 1: true vs predicted steering
plt.figure(figsize=(5, 5))
plt.scatter(y, pred, s=8)
lim = max(abs(y).max(), abs(pred).max()) * 1.1
plt.plot([-lim, lim], [-lim, lim], 'r--')
plt.xlabel('True steering')
plt.ylabel('Predicted steering')
plt.title('Closer to the red line = better')
plt.tight_layout()
plt.savefig('test_scatter.png')

# Plot 2: a few sample frames with true vs predicted angle
fig, axs = plt.subplots(2, 3, figsize=(12, 6))
for ax, k in zip(axs.ravel(), range(6)):
    ax.imshow(raw[k])
    ax.set_title(f'true {y[k]:+.2f} | pred {pred[k]:+.2f}')
    ax.axis('off')
plt.tight_layout()
plt.savefig('test_samples.png')
plt.show()