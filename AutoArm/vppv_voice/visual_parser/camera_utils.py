import queue
import math
import threading
import time

import cv2
import cv2 as cv
import numpy as np

from config.camera_sources import (
    CAMERA_CAPTURE_FOURCC,
    CAMERA_CAPTURE_HEIGHT,
    CAMERA_CAPTURE_WIDTH,
    CAMERA_CROP_LEFT,
    CAMERA_CROP_RIGHT,
)


POINT_PICKER_HOOK = None
LAST_SAMPLE_RADIUS_PX = None
_RECTIFY_MAP_CACHE = {}
_RECTIFY_MAP_LOCK = threading.Lock()
# Qt hook reads this: "tissue" = circle + wheel + right-click tangent; "legacy_two_point" = two left-clicks only.
POINT_PICKER_UI_MODE = "legacy_two_point"


def set_point_picker_ui_mode(mode: str) -> None:
    global POINT_PICKER_UI_MODE
    m = str(mode or "").strip().lower()
    if m in ("tissue", "legacy_two_point"):
        POINT_PICKER_UI_MODE = m


def get_point_picker_ui_mode() -> str:
    return POINT_PICKER_UI_MODE


def set_point_picker_hook(hook_fn):
    """
    If set, this hook will be called instead of using OpenCV windows for SetPoints().
    Expected signature: hook_fn(windowname, img, temp_img, scale, w, h) -> points | None
    where points is a list of [orig_x, orig_y] in the original (img) coordinate space.
    """
    global POINT_PICKER_HOOK
    POINT_PICKER_HOOK = hook_fn


def set_last_sample_radius_px(radius_px):
    global LAST_SAMPLE_RADIUS_PX
    try:
        r = int(radius_px)
    except Exception:
        LAST_SAMPLE_RADIUS_PX = None
        return
    LAST_SAMPLE_RADIUS_PX = max(1, r)


def get_last_sample_radius_px(default=None):
    if LAST_SAMPLE_RADIUS_PX is None:
        return default
    return int(LAST_SAMPLE_RADIUS_PX)


def rectified_stereo_transform(calibration, intrinsics_left, intrinsics_right):
    """Return the left-to-right transform for images produced by ``my_rectify``."""
    if calibration is None or not calibration.isOpened():
        raise RuntimeError("Stereo calibration file is not open")

    width_node = calibration.getNode("width")
    height_node = calibration.getNode("height")
    baseline_node = calibration.getNode("baseline")
    if width_node.empty() or height_node.empty() or baseline_node.empty():
        raise RuntimeError("Stereo calibration must define width, height, and baseline")

    image_size = (
        int(round(width_node.real())),
        int(round(height_node.real())),
    )
    baseline_m = float(baseline_node.real())
    if image_size[0] <= 0 or image_size[1] <= 0:
        raise RuntimeError(f"Stereo calibration has invalid image size {image_size}")
    if not np.isfinite(baseline_m) or baseline_m <= 0.0:
        raise RuntimeError("Stereo calibration baseline must be positive and finite")

    matrices = {}
    for name in ("M1", "D1", "M2", "D2", "R", "T"):
        node = calibration.getNode(name)
        value = None if node.empty() else node.mat()
        if value is None or not np.all(np.isfinite(value)):
            raise RuntimeError(f"Stereo calibration has no valid {name} matrix")
        matrices[name] = np.asarray(value, dtype=np.float64)

    _, _, projection_left, projection_right, _, _, _ = cv2.stereoRectify(
        matrices["M1"],
        matrices["D1"],
        matrices["M2"],
        matrices["D2"],
        image_size,
        matrices["R"],
        matrices["T"].reshape(3, 1),
        flags=cv2.CALIB_ZERO_DISPARITY,
        alpha=0,
    )

    for configured, derived, label in (
        (intrinsics_left, projection_left[:, :3], "left"),
        (intrinsics_right, projection_right[:, :3], "right"),
    ):
        configured = np.asarray(configured, dtype=np.float64)
        if configured.shape != (3, 3) or not np.all(np.isfinite(configured)):
            raise RuntimeError(f"Configured {label} intrinsics must be a finite 3x3 matrix")
        # Minor OpenCV-version differences can move the rectified principal point
        # by a fraction of a pixel.
        if not np.allclose(configured, derived, rtol=1e-4, atol=0.5):
            raise RuntimeError(
                f"Configured {label} intrinsics do not match the stereo rectification"
            )

    projected_tx = float(projection_right[0, 3] / projection_right[0, 0])
    if not np.isfinite(projected_tx) or projected_tx == 0.0:
        raise RuntimeError("Stereo rectification produced an invalid horizontal baseline")

    transform = np.eye(4, dtype=np.float64)
    transform[0, 3] = math.copysign(baseline_m, projected_tx)
    return transform


def SetPoints(windowname, img):
    """
    Show a larger display window while keeping point coordinates consistent
    with the original image (so depth/pose math stays correct).
    """
    points = []

    h, w = img.shape[:2]
    target_w, target_h = 1280, 960
    scale = max(1.0, min(target_w / w, target_h / h))
    disp_w, disp_h = int(w * scale), int(h * scale)

    temp_img = cv2.resize(img, (disp_w, disp_h), interpolation=cv2.INTER_LINEAR)

    # If GUI is available, delegate point picking to it.
    if POINT_PICKER_HOOK is not None:
        return POINT_PICKER_HOOK(windowname, img, temp_img, scale, w, h)

    def onMouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            orig_x = int(round(x / scale))
            orig_y = int(round(y / scale))
            orig_x = min(max(orig_x, 0), w - 1)
            orig_y = min(max(orig_y, 0), h - 1)

            cv2.circle(temp_img, (x, y), 4, (102, 217, 239), -1)
            points.append([orig_x, orig_y])
            cv2.imshow(windowname, temp_img)

    cv2.namedWindow(windowname, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(windowname, disp_w, disp_h)
    cv2.imshow(windowname, temp_img)
    cv2.setMouseCallback(windowname, onMouse)
    key = cv2.waitKey(0)
    if key == 13:
        print("select point: ", points)
        del temp_img
        cv2.destroyAllWindows()
        return points
    elif key == 27:
        print("quit!")
        del temp_img
        cv2.destroyAllWindows()
        return
    else:
        print("retry")
        return SetPoints(windowname, img)


class VideoCapture:

  def __init__(
      self,
      name,
      width=CAMERA_CAPTURE_WIDTH,
      height=CAMERA_CAPTURE_HEIGHT,
      fourcc=CAMERA_CAPTURE_FOURCC,
      verbose=True,
      crop_left=CAMERA_CROP_LEFT,
      crop_right=CAMERA_CROP_RIGHT,
  ):
    self.name = name
    self.width = width
    self.height = height
    self.fourcc = fourcc
    self.verbose = verbose
    self.crop_left = max(0, int(crop_left or 0))
    self.crop_right = max(0, int(crop_right or 0))
    self._first_frame_logged = False
    self._cap_lock = threading.Lock()
    self._latest_lock = threading.Lock()
    self._latest_frame = None
    self._latest_at = 0.0
    self._released = False
    self._is_live_device = isinstance(name, int) or (
        isinstance(name, str) and name.startswith("/dev/video")
    )

    if self._is_live_device:
      self.cap = cv2.VideoCapture(name, cv2.CAP_V4L2)
      if not self.cap.isOpened():
        self.cap = cv2.VideoCapture(name)
      self._configure_live_device()
    else:
      self.cap = cv2.VideoCapture(name)

    if not self.cap.isOpened():
      raise RuntimeError(f"Could not open video source: {name}")

    video_name='test_record/{}.mp4'.format(str(name).split('/')[-1])
    #self.output_video = cv2.VideoWriter(video_name, cv2.VideoWriter_fourcc(*'mp4v'), 60, (800, 600))

    self.q = queue.Queue(maxsize=1)
    self._stop = threading.Event()
    self._reader_thread = threading.Thread(target=self._reader, name="VideoCapture._reader")
    self._reader_thread.daemon = True
    self._reader_thread.start()
    #t.join()

  def _configure_live_device(self):
    # Request the console's full output mode before removing its side bars.
    if self.fourcc:
      self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*self.fourcc))
    if self.width:
      self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
    if self.height:
      self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)

    if self.verbose:
      actual_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
      actual_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
      fourcc_value = int(self.cap.get(cv2.CAP_PROP_FOURCC))
      fourcc_name = "".join(chr((fourcc_value >> (8 * i)) & 0xFF) for i in range(4))
      print(
          f"VideoCapture({self.name}): requested {self.width}x{self.height}, "
          f"actual {actual_width}x{actual_height}, FOURCC={fourcc_name}"
      )

  # read frames as soon as they are available, keeping only most recent one
  def _reader(self):
    while not self._stop.is_set():
      try:
        with self._cap_lock:
          if self._released or not self.cap.isOpened():
            break
          ret, frame = self.cap.read()
      except cv2.error:
        # Common when release() races read() or the backend returns a bad buffer.
        break
      if not ret:
        if self.verbose:
          print(f"VideoCapture({self.name}): camera read failed")
        break
      if self._is_live_device and (self.crop_left or self.crop_right):
        frame_width = frame.shape[1]
        crop_end = frame_width - self.crop_right
        if self.crop_left >= crop_end:
          if self.verbose:
            print(
                f"VideoCapture({self.name}): invalid horizontal crop "
                f"({self.crop_left}, {self.crop_right}) for width {frame_width}"
            )
          break
        frame = frame[:, self.crop_left:crop_end]
      if self.verbose and not self._first_frame_logged:
        print(f"VideoCapture({self.name}): first frame shape {frame.shape}")
        self._first_frame_logged = True
      with self._latest_lock:
        self._latest_frame = frame
        self._latest_at = time.time()
      #self.output_video.write(frame)
      try:
        self.q.get_nowait()   # discard previous (unprocessed) frame
      except queue.Empty:
        pass
      self.q.put(frame)

  def read(self, timeout=None):
    if timeout is None:
      return self.q.get()
    return self.q.get(timeout=timeout)

  def latest(self):
    with self._latest_lock:
      if self._latest_frame is None:
        return None
      return self._latest_frame.copy()

  def latest_snapshot(self):
    """Non-consuming recorder snapshot; skip if the cache lock is busy."""
    if not self._latest_lock.acquire(blocking=False):
      return None
    try:
      if self._latest_frame is None:
        return None
      frame, timestamp = self._latest_frame, self._latest_at
    finally:
      self._latest_lock.release()
    return frame.copy(), timestamp

  def _latest_age(self):
    with self._latest_lock:
      if not self._latest_at:
        return None
      return time.time() - self._latest_at

  def is_healthy(self, max_age=None):
    if self._released:
      return False
    thread = getattr(self, "_reader_thread", None)
    if thread is None or not thread.is_alive():
      return False
    raw_cap = getattr(self, "cap", None)
    if raw_cap is not None:
      try:
        if not raw_cap.isOpened():
          return False
      except Exception:
        return False
    if max_age is not None:
      age = self._latest_age()
      if age is None or age > max_age:
        return False
    return True
  
  def release(self):
      if self._released:
        return True
      self._stop.set()
      if threading.current_thread() is not self._reader_thread:
        self._reader_thread.join(timeout=2.0)
        if self._reader_thread.is_alive():
          raise RuntimeError(f"VideoCapture({self.name}) reader did not stop")
      with self._cap_lock:
        if self._released:
          return True
        self.cap.release()
        self._released = True
      #self.output_video.release()
      return True


def my_rectify(left_image, right_image, fs):
    if left_image is None or right_image is None:
        raise ValueError("Stereo rectification requires two non-empty images")
    if left_image.shape[:2] != right_image.shape[:2]:
        raise ValueError(
            "Stereo rectification requires matching image sizes: "
            f"left={left_image.shape[:2]}, right={right_image.shape[:2]}"
        )

    height, width = left_image.shape[:2]
    cache_key = (id(fs), width, height)
    with _RECTIFY_MAP_LOCK:
        maps = _RECTIFY_MAP_CACHE.get(cache_key)
        if maps is None:
            stereo_R = fs.getNode("R").mat().astype(np.float64)
            stereo_T = fs.getNode("T").mat().astype(np.float64).reshape(3, 1)
            stereo_M1 = fs.getNode("M1").mat().astype(np.float64)
            stereo_D1 = fs.getNode("D1").mat().astype(np.float64)
            stereo_M2 = fs.getNode("M2").mat().astype(np.float64)
            stereo_D2 = fs.getNode("D2").mat().astype(np.float64)

            R1, R2, P1, P2, Q, roi_left, roi_right = cv.stereoRectify(stereo_M1, stereo_D1, stereo_M2, stereo_D2, (width, height), stereo_R, stereo_T, flags=cv.CALIB_ZERO_DISPARITY, alpha=0)

            # print(P1)
            # print(P2)
            # print(Q)
            # exit()
            leftMapX, leftMapY = cv.initUndistortRectifyMap(
                stereo_M1, stereo_D1, R1, P1, (width, height), cv.CV_32FC1
            )
            rightMapX, rightMapY = cv.initUndistortRectifyMap(
                stereo_M2, stereo_D2, R2, P2, (width, height), cv.CV_32FC1
            )
            maps = (leftMapX, leftMapY, rightMapX, rightMapY)
            _RECTIFY_MAP_CACHE[cache_key] = maps

    leftMapX, leftMapY, rightMapX, rightMapY = maps
    left_rectified = cv.remap(left_image, leftMapX, leftMapY, cv.INTER_LINEAR, cv.BORDER_CONSTANT)
    right_rectified = cv.remap(right_image, rightMapX, rightMapY, cv.INTER_LINEAR, cv.BORDER_CONSTANT)

    return left_rectified, right_rectified


def get_F(fs):
    fn_R = fs.getNode("R")
    fn_T = fs.getNode("T")
    fn_M1 = fs.getNode("M1")
    fn_D1 = fs.getNode("D1")
    fn_M2 = fs.getNode("M2")
    fn_D2 = fs.getNode("D2")

    stereo_R = fn_R.mat().astype(np.float64)
    stereo_T = fn_T.mat().astype(np.float64).transpose()

    stereo_M1 = fn_M1.mat().astype(np.float64)
    stereo_D1 = fn_D1.mat()
    stereo_M2 = fn_M2.mat().astype(np.float64)
    stereo_D2 = fn_D2.mat()

    K1_inv_t = np.linalg.inv(stereo_M1.transpose())
    K2_inv = np.linalg.inv(stereo_M2)

    T_mat = np.array(
        [
            [0.0, -stereo_T[2][0], stereo_T[1][0]],
            [stereo_T[2][0], 0.0, -stereo_T[0][0]],
            [-stereo_T[1][0], stereo_T[0][0], 0.0],
        ]
    )

    F = np.dot(K1_inv_t, np.dot(np.dot(T_mat, stereo_R), K2_inv))
    return F


def gaussian_blur(image, kernel_size=(15, 15), sigma=0):
    return cv2.GaussianBlur(image, kernel_size, sigma)
