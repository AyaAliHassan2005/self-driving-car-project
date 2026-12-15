"""Lane detection + YOLO vehicle detection on a road video.

Setup (once, inside your venv):
    pip install ultralytics

Run:
    python lanes_yolo.py --video my_video.mp4 --out result.mp4

The first run downloads the small YOLO weights file (yolo11n.pt, a few MB).
Detected vehicles are boxed in green, and their areas are removed from the edge
image BEFORE the lane search, so cars don't create fake lane lines.
"""
import argparse

import cv2
import numpy as np

# COCO class ids that count as vehicles
VEHICLE_CLASSES = {2: 'car', 3: 'motorcycle', 5: 'bus', 7: 'truck'}


# ----------------------------------------------------------------------------
# Lane detection (same idea as the course code, made safer)
# ----------------------------------------------------------------------------
# Search area, as fractions of the frame (x, y). Default = triangle in front of the car,
# good for the course video. Change it with --roi (see --help) for other cameras.
DEFAULT_ROI = [(0.15, 1.0), (0.43, 0.35), (0.86, 1.0)]
ROI = list(DEFAULT_ROI)
# Hough settings. Lower threshold / min_line = finds shorter, fainter lines (more noise too).
HOUGH = {'threshold': 100, 'min_line': 40, 'gap': 5}


def set_roi(points):
    global ROI
    ROI = list(points)


def make_points(image, line):
    slope, intercept = line
    h = image.shape[0]
    if ROI == DEFAULT_ROI:
        y1, y2 = h, int(h * 3 / 5)
    else:                                   # draw lines only inside the custom search area
        y1 = int(h * max(y for _, y in ROI))
        y2 = int(h * min(y for _, y in ROI))
    x1 = int((y1 - intercept) / slope)
    x2 = int((y2 - intercept) / slope)
    return [[x1, y1, x2, y2]]


def find_lane_points(image, lines):
    """Returns (left, right); each is [[x1,y1,x2,y2]] or None when that side was not found."""
    left_fit, right_fit = [], []
    if lines is None:
        return None, None
    # reshape so it works whether OpenCV returns (N,1,4) or (N,4)
    for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
        if x1 == x2:
            continue
        slope, intercept = np.polyfit((x1, x2), (y1, y2), 1)
        if abs(slope) < 0.3:                  # ignore near-horizontal lines
            continue
        (left_fit if slope < 0 else right_fit).append((slope, intercept))

    left = make_points(image, np.average(left_fit, axis=0)) if left_fit else None
    right = make_points(image, np.average(right_fit, axis=0)) if right_fit else None
    return left, right


def average_slope_intercept(image, lines):
    """Old interface: list of the lines found, or None."""
    found = [p for p in find_lane_points(image, lines) if p is not None]
    return found if found else None


class LaneSmoother:
    """Stops the lane lines from jumping or blinking.

    - smooths each line over time (alpha: 0.1 = very smooth/slow, 1.0 = no smoothing)
    - if a line is missing in a frame, keeps drawing the last one for `hold` frames
    """

    def __init__(self, alpha=0.2, hold=20):
        self.alpha, self.hold = alpha, hold
        self.state = {'L': None, 'R': None}
        self.missing = {'L': 0, 'R': 0}

    def update(self, left, right):
        for side, pts in (('L', left), ('R', right)):
            if pts is not None:
                new = np.array(pts[0], dtype=float)
                old = self.state[side]
                if old is None:
                    self.state[side] = new
                else:                          # blend only the x positions; y is fixed
                    self.state[side] = old.copy()
                    self.state[side][[0, 2]] = (1 - self.alpha) * old[[0, 2]] + self.alpha * new[[0, 2]]
                    self.state[side][[1, 3]] = new[[1, 3]]
                self.missing[side] = 0
            else:
                self.missing[side] += 1
                if self.missing[side] > self.hold:
                    self.state[side] = None
        return [[[int(v) for v in s]] for s in self.state.values() if s is not None] or None


def canny(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    return cv2.Canny(blur, 50, 150)


def region_of_interest(edges):
    h, w = edges.shape[:2]
    mask = np.zeros_like(edges)
    poly = np.array([[(int(x * w), int(y * h)) for x, y in ROI]], np.int32)
    cv2.fillPoly(mask, poly, 255)
    return cv2.bitwise_and(edges, mask)


def display_lines(img, lines):
    line_image = np.zeros_like(img)
    if lines is not None:
        for line in lines:
            for x1, y1, x2, y2 in line:
                cv2.line(line_image, (x1, y1), (x2, y2), (255, 0, 0), 10)
    return line_image


# ----------------------------------------------------------------------------
# Vehicle detection
# ----------------------------------------------------------------------------
def make_yolo_detector(weights, conf):
    """Return detect(frame) -> list of (x1, y1, x2, y2, label, score)."""
    try:
        from ultralytics import YOLO
    except ImportError:
        raise SystemExit('ultralytics is not installed. Run:  pip install ultralytics')

    model = YOLO(weights)

    def detect(frame):
        result = model(frame, conf=conf, classes=list(VEHICLE_CLASSES), verbose=False)[0]
        boxes = []
        if result.boxes is not None and len(result.boxes):
            xyxy = result.boxes.xyxy.cpu().numpy()
            cls = result.boxes.cls.cpu().numpy().astype(int)
            score = result.boxes.conf.cpu().numpy()
            for (x1, y1, x2, y2), c, s in zip(xyxy, cls, score):
                boxes.append((int(x1), int(y1), int(x2), int(y2),
                              VEHICLE_CLASSES.get(int(c), str(c)), float(s)))
        return boxes

    return detect


def _iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


class BoxHolder:
    """Keeps a vehicle box on screen for `hold` frames after YOLO misses it.

    A new detection that overlaps an old box (IoU > 0.3) replaces it; an old box with
    no match is kept (and marked with its age) until it has been missing for too long.
    """

    def __init__(self, hold=8):
        self.hold = hold
        self.tracks = []                       # [box6, age]

    def update(self, detections):
        new_tracks, used = [], set()
        for det in detections:
            new_tracks.append([det, 0])
        for box, age in self.tracks:
            matched = any(_iou(box, d) > 0.3 for d, _ in new_tracks[:len(detections)])
            if not matched and age < self.hold:
                new_tracks.append([box, age + 1])
        self.tracks = new_tracks
        return [t[0] for t in self.tracks]


def mask_vehicles(edges, boxes, pad=10):
    """Blank out the edge pixels inside every vehicle box (plus a small margin)."""
    h, w = edges.shape[:2]
    out = edges.copy()
    for x1, y1, x2, y2, _, _ in boxes:
        out[max(0, y1 - pad):min(h, y2 + pad), max(0, x1 - pad):min(w, x2 + pad)] = 0
    return out


def draw_vehicles(img, boxes):
    for x1, y1, x2, y2, label, score in boxes:
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(img, f'{label} {score:.2f}', (x1, max(15, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    return img


# ----------------------------------------------------------------------------
# One frame
# ----------------------------------------------------------------------------
def process_frame(frame, detect, boxes=None, smoother=None):
    """Returns (annotated_frame, lane_lines, vehicle_boxes)."""
    if boxes is None:
        boxes = detect(frame)
    edges = mask_vehicles(canny(frame), boxes)
    cropped = region_of_interest(edges)
    lines = cv2.HoughLinesP(cropped, 2, np.pi / 180, HOUGH['threshold'], np.array([]),
                            minLineLength=HOUGH['min_line'], maxLineGap=HOUGH['gap'])
    if smoother is None:
        averaged = average_slope_intercept(frame, lines)
    else:
        averaged = smoother.update(*find_lane_points(frame, lines))
    combo = cv2.addWeighted(frame, 0.8, display_lines(frame, averaged), 1, 1)
    draw_vehicles(combo, boxes)
    cv2.putText(combo, f'Vehicles: {len(boxes)}', (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
    return combo, averaged, boxes


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--video', required=True, help='input road video')
    p.add_argument('--out', default='lanes_yolo_output.mp4', help='output video')
    p.add_argument('--model', default='yolo11n.pt', help='YOLO weights (n=fast, s/m=more accurate)')
    p.add_argument('--conf', type=float, default=0.25,
                   help='min detection confidence (lower = fewer missed vehicles, more false ones)')
    p.add_argument('--hold-boxes', type=int, default=8,
                   help='keep a vehicle box for this many frames after YOLO misses it (0 = off)')
    p.add_argument('--smooth', type=float, default=0.2,
                   help='lane smoothing 0.05-1.0 (small = steadier, 1.0 = off)')
    p.add_argument('--hold-lines', type=int, default=20,
                   help='keep drawing a lane line for this many frames after it is lost (0 = off)')
    p.add_argument('--skip', type=int, default=1,
                   help='run YOLO every N frames (reuse boxes in between) to speed up on CPU')
    p.add_argument('--no-show', action='store_true', help='do not open a window')
    p.add_argument('--roi', default=None,
                   help='lane search area as fractions "x1,y1,x2,y2,...": bottom-left, top-left, '
                        'top-right, bottom-right. Example: --roi "0.18,0.56,0.42,0.40,0.62,0.40,0.88,0.56"')
    p.add_argument('--hough-threshold', type=int, default=100,
                   help='lower (e.g. 30) = detect fainter/shorter lane lines')
    p.add_argument('--min-line', type=int, default=40, help='shortest line to keep, in pixels')
    p.add_argument('--display-width', type=int, default=960, help='width of the preview window')
    p.add_argument('--show-roi', action='store_true',
                   help='draw the lane search triangle in yellow (to see if it fits your video)')
    args = p.parse_args()

    HOUGH['threshold'] = args.hough_threshold
    HOUGH['min_line'] = args.min_line
    if args.roi:
        vals = [float(v) for v in args.roi.split(',')]
        if len(vals) < 6 or len(vals) % 2:
            raise SystemExit('--roi needs pairs of numbers: x1,y1,x2,y2,x3,y3[,x4,y4]')
        set_roi(list(zip(vals[0::2], vals[1::2])))

    detect = make_yolo_detector(args.model, args.conf)

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f'Cannot open video: {args.video}')
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))

    frames = both = vehicles_total = 0
    boxes = []
    smoother = LaneSmoother(alpha=args.smooth, hold=args.hold_lines)
    holder = BoxHolder(hold=args.hold_boxes)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frames % max(1, args.skip) == 0:
            boxes = holder.update(detect(frame))
        combo, averaged, boxes = process_frame(frame, detect, boxes, smoother)
        if args.show_roi:
            tri = region_of_interest(np.full((h, w), 255, np.uint8))
            cnts, _ = cv2.findContours(tri, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(combo, cnts, -1, (0, 255, 255), 3)

        writer.write(combo)
        frames += 1
        vehicles_total += len(boxes)
        if averaged is not None and len(averaged) == 2:
            both += 1
        if not args.no_show:
            # shrink only the preview window; the saved video keeps full resolution
            scale = min(1.0, args.display_width / w)
            preview = cv2.resize(combo, (int(w * scale), int(h * scale)))
            cv2.imshow('lanes + vehicles', preview)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    writer.release()
    cv2.destroyAllWindows()
    print(f'Processed {frames} frames. Both lane lines found in {both}.')
    print(f'Average vehicles per frame: {vehicles_total / max(1, frames):.2f}')
    print(f'Saved result to {args.out}')


if __name__ == '__main__':
    main()