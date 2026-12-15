
import base64
from io import BytesIO

import cv2
import eventlet
import eventlet.wsgi
import numpy as np
import socketio
from flask import Flask
from keras.models import load_model
from PIL import Image

sio = socketio.Server()
app = Flask(__name__)

# Maximum target speed
speed_limit = 5

# Steering smoothing settings
previous_steering = None
SMOOTHING_FACTOR = 0.35


def img_preprocess(img):
    img = img[60:135, :, :]
    img = cv2.cvtColor(img, cv2.COLOR_RGB2YUV)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    img = cv2.resize(img, (200, 66))
    img = img / 255
    return img


@sio.on('telemetry')
def telemetry(sid, data):
    global previous_steering

    speed = float(data['speed'])

    image = Image.open(BytesIO(base64.b64decode(data['image'])))
    image = np.asarray(image)

    image = img_preprocess(image)
    image = np.array([image], dtype=np.float32)

    # Predict steering angle
    raw_steering = float(
        model.predict(image, verbose=0)[0][0]
    )

    # Apply steering smoothing
    if previous_steering is None:
        steering_angle = raw_steering
    else:
        steering_angle = (
            SMOOTHING_FACTOR * raw_steering
            + (1 - SMOOTHING_FACTOR) * previous_steering
        )

    previous_steering = steering_angle

    # Calculate throttle
    throttle = max(0.0, min(0.3, 1.0 - speed / speed_limit))

    print(
        'Raw Steering: {:.4f} | '
        'Smooth Steering: {:.4f} | '
        'Throttle: {:.4f} | Speed: {:.2f}'.format(
            raw_steering,
            steering_angle,
            throttle,
            speed
        )
    )

    send_control(steering_angle, throttle)


@sio.on('connect')
def connect(sid, environ):
    global previous_steering

    print('Connected')

    previous_steering = None
    send_control(0, 0)


def send_control(steering_angle, throttle):
    sio.emit('steer', data={
        'steering_angle': str(steering_angle),
        'throttle': str(throttle)
    })


if __name__ == '__main__':
    model = load_model('model.h5', compile=False)

    app = socketio.Middleware(sio, app)

    eventlet.wsgi.server(
        eventlet.listen(('', 4567)),
        app
    )
