"""Keyframe tracking and the standalone Pi camera / UART rangefinder interface."""

import time

import cv2
import numpy as np

FRAME_W, FRAME_H = 640, 400
FPS = 120
EXPOSURE_US = 25000
GAIN = 1.0
FOCAL_PX = 650.0  # фокус в пикселях (лучше откалибровать)
CX = (FRAME_W - 1) / 2.0  # главная точка (пока центр кадра)
CY = (FRAME_H - 1) / 2.0

KEYFRAME_SHIFT_PX = 15.0  # сменить опорный кадр, когда смещение от него больше этого
MIN_GOOD_POINTS = 20
FB_MAX_ERR = 1.0  # допустимая ошибка проверки "туда-обратно", px
DIST_MAX_AGE = 0.5  # сколько секунд можно пользоваться последней дистанцией

LK_PARAMS = dict(
    winSize=(21, 21),
    maxLevel=3,
    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.01),
)


# ---------------- лидар ----------------
class TimeOfFlightSensor:
    def __init__(self, port="/dev/ttyAMA0", baudrate=115200):
        import serial  # UART dependency is only needed on the hardware path.

        self.ser = serial.Serial(port, baudrate=baudrate, timeout=0)
        self.rx = bytearray()
        self.last_distance = None
        self.last_time = 0.0

    def _update(self):
        n = self.ser.in_waiting
        if n:
            self.rx += self.ser.read(n)
        while len(self.rx) >= 9:
            if self.rx[0] != 0x59 or self.rx[1] != 0x59:
                del self.rx[0]
                continue
            pkt = self.rx[:9]
            if (sum(pkt[:8]) & 0xFF) != pkt[8]:
                del self.rx[0]
                continue
            del self.rx[:9]
            dist = pkt[2] + pkt[3] * 256
            if dist > 0:
                self.last_distance = dist
                self.last_time = time.time()

    def get_distance(self):
        self._update()
        if self.last_distance is not None and time.time() - self.last_time < DIST_MAX_AGE:
            return self.last_distance
        return None

    def close(self):
        self.ser.close()


# ---------------- каскадный поиск признаков ----------------
def get_dynamic_features(gray, dist, min_points=40):
    """Каскадный поиск признаков с динамической маской в зависимости от высоты."""
    h, w = gray.shape
    mask = np.zeros((h, w), dtype=np.uint8)

    # 1. Формируем динамическую маску
    if dist is None or dist < 60:
        margin = 30
        cv2.rectangle(mask, (margin, margin), (w - margin, h - margin), 255, -1)
    else:
        radius = max(60, int((h / 2) * (60 / dist)))
        center = (w // 2, h // 2)
        cv2.circle(mask, center, radius, 255, -1)

    # 2. Пытаемся найти углы (Shi-Tomasi)
    pts = cv2.goodFeaturesToTrack(
        gray, maxCorners=150, qualityLevel=0.03, minDistance=10, mask=mask
    )
    if pts is not None and len(pts) >= min_points:
        return pts

    # 3. Если углов мало, ищем пятна (Blobs)
    params = cv2.SimpleBlobDetector_Params()
    params.filterByArea = True
    params.minArea = 20
    params.filterByCircularity = False
    params.filterByConvexity = False
    params.filterByInertia = False
    detector = cv2.SimpleBlobDetector_create(params)

    masked_gray = cv2.bitwise_and(gray, gray, mask=mask)
    keypoints = detector.detect(masked_gray)

    if keypoints:
        blob_pts = np.array([[[kp.pt[0], kp.pt[1]]] for kp in keypoints], dtype=np.float32)
        if pts is not None:
            pts = np.vstack((pts, blob_pts))
        else:
            pts = blob_pts

    if pts is not None and len(pts) >= min_points:
        return pts

    # 4. Если детекторов недостаточно, используем регулярную сетку внутри маски.
    grid_pts = []
    step = 20
    for y in range(0, h, step):
        for x in range(0, w, step):
            if mask[y, x] == 255:
                grid_pts.append([[x, y]])

    if pts is not None:
        return np.vstack((pts, np.array(grid_pts, dtype=np.float32)))

    return np.array(grid_pts, dtype=np.float32)


# ---------------- расчет потока ----------------
def measure_shift(ref_gray, cur_gray, pts):
    """Сдвиг (px) от ref к cur: аффинная матрица + RANSAC."""
    p1, st1, _ = cv2.calcOpticalFlowPyrLK(ref_gray, cur_gray, pts, None, **LK_PARAMS)
    p0_back, st2, _ = cv2.calcOpticalFlowPyrLK(cur_gray, ref_gray, p1, None, **LK_PARAMS)

    fb_err = np.linalg.norm((pts - p0_back).reshape(-1, 2), axis=1)
    good = (st1.ravel() == 1) & (st2.ravel() == 1) & (fb_err < FB_MAX_ERR)

    if good.sum() < MIN_GOOD_POINTS:
        return None, p1, good

    good_pts_old = pts.reshape(-1, 2)[good]
    good_pts_new = p1.reshape(-1, 2)[good]

    # RANSAC находит только жесткие трансформации (сдвиг, поворот, масштаб)
    matrix, inliers = cv2.estimateAffinePartial2D(good_pts_old, good_pts_new, method=cv2.RANSAC)

    if matrix is None:
        return None, p1, good

    dx = matrix[0, 2]
    dy = matrix[1, 2]
    shift = np.array([dx, dy])

    # Оставляем только те точки, которые RANSAC признал правильными (inliers)
    final_good = np.zeros_like(good)
    final_good[good] = inliers.ravel() == 1

    return shift, p1, final_good


# ---------------- одометрия ----------------
class KeyframeOdometry:
    def __init__(self, first_gray, first_dist):
        self.key_gray = first_gray
        self.key_dist = first_dist  # высота именно в момент опорного кадра, см
        self.points = get_dynamic_features(self.key_gray, first_dist, MIN_GOOD_POINTS)
        self.key_x = 0.0
        self.key_y = 0.0
        self.x = 0.0
        self.y = 0.0

    def _commit(self, dist, new_key):
        # Текущие X/Y уже вычислены с учётом ДВУХ высот.
        # Нельзя повторно прибавлять пиксельный сдвиг * dist.
        self.key_x, self.key_y = self.x, self.y
        self.key_gray = new_key
        self.key_dist = dist
        self.points = get_dynamic_features(self.key_gray, dist, MIN_GOOD_POINTS)

    def update(self, gray, dist):
        # Без высоты опорного кадра пересчёт пикселей в сантиметры невозможен.
        if self.key_dist is None:
            if dist is not None:
                self._commit(dist, gray)
            return None, None, None, None

        # Если камера ослепла (не найдено точек), форсируем сброс
        if self.points is None or len(self.points) < MIN_GOOD_POINTS:
            self._commit(dist, gray)
            return None, None, None, None

        p0_used = self.points
        shift, p1, good = measure_shift(self.key_gray, gray, p0_used)

        if shift is None:
            # Оставляем последнюю подтверждённую позицию (без двойного учёта).
            self._commit(dist, gray)
            return None, p0_used, p1, good

        if dist is not None:
            # Одна и та же точка земли в опорном и текущем кадре.
            # Камера смотрит вниз и не вращается; поверхность плоская.
            p0 = p0_used.reshape(-1, 2)[good]
            p1_good = p1.reshape(-1, 2)[good]
            old_ground = (p0 - (CX, CY)) * (self.key_dist / FOCAL_PX)
            new_ground = (p1_good - (CX, CY)) * (dist / FOCAL_PX)
            delta_xy = np.median(old_ground - new_ground, axis=0)

            self.x = self.key_x + float(delta_xy[0])
            self.y = self.key_y + float(delta_xy[1])

        # При отсутствии ToF не менять ни координаты, ни опорный кадр:
        # после восстановления высоты можно досчитать движение от старого keyframe.
        if dist is not None and np.hypot(shift[0], shift[1]) > KEYFRAME_SHIFT_PX:
            self._commit(dist, gray)

        return shift, p0_used, p1, good


def draw_flow_arrows(frame, p0, p1, good):
    result = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR) if frame.ndim == 2 else frame.copy()
    if p0 is None or p1 is None or good is None:
        return result

    for a, b, ok in zip(p0.reshape(-1, 2), p1.reshape(-1, 2), good):
        if not ok:
            continue
        cv2.arrowedLine(
            result,
            (int(a[0]), int(a[1])),
            (int(b[0]), int(b[1])),
            (0, 255, 0),
            1,
            tipLength=0.3,
            line_type=cv2.LINE_AA,
        )
    return result


def to_gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def main():
    from picamera2 import Picamera2

    sensor = TimeOfFlightSensor()

    picam2 = Picamera2()
    config = picam2.create_video_configuration(
        main={"size": (FRAME_W, FRAME_H)},
        controls={"FrameRate": FPS},
    )
    picam2.configure(config)
    picam2.start()
    picam2.set_controls(
        {
            "AeEnable": False,
            "ExposureTime": EXPOSURE_US,
            "AnalogueGain": GAIN,
        }
    )
    if "AfMode" in picam2.camera_controls:
        picam2.autofocus_cycle()
    time.sleep(0.5)

    first_frame = to_gray(picam2.capture_array())
    first_dist = sensor.get_distance()

    # Инициализация одометрии с передачей первой дистанции для маски
    odo = KeyframeOdometry(first_frame, first_dist)
    frame_counter = 0

    try:
        while True:
            time0 = time.time()
            frame = picam2.capture_array()
            gray = to_gray(frame)
            dist = sensor.get_distance()

            shift, p0, p1, good = odo.update(gray, dist)

            if shift is None:
                print(f"Frame {frame_counter}: трекинг потерян, новый опорный кадр")
            elif dist is None:
                print(
                    f"Frame {frame_counter}: сдвиг=({shift[0]:+.2f}, {shift[1]:+.2f}) px, нет дистанции"
                )
            else:
                print(
                    f"Frame {frame_counter}: сдвиг от опорного=({shift[0]:+.2f}, {shift[1]:+.2f}) px, "
                    f"точек={good.sum()}, dist={dist}cm"
                )
            time1 = time.time() - time0
            print(
                f"TOTAL: x={odo.x:.2f}, y={odo.y:.2f}, time={(time.time() - time0) * 1000.0:0f}, fps={1 // time1}"
            )
            print("-----")

            cv2.imshow("Sparse Optical Flow", draw_flow_arrows(frame, p0, p1, good))
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
            frame_counter += 1
    finally:
        cv2.destroyAllWindows()
        picam2.stop()
        sensor.close()


if __name__ == "__main__":
    main()
