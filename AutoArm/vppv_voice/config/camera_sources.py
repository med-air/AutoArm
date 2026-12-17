"""Single source of truth for stereo capture and calibration selection."""

LEFT_CAMERA_SOURCE = "/dev/video0"
RIGHT_CAMERA_SOURCE = "/dev/video1"

CAMERA_CAPTURE_WIDTH = 800#1920
CAMERA_CAPTURE_HEIGHT = 600#1080
CAMERA_CAPTURE_FOURCC = "MJPG"

# The endoscope console embeds a 1480-pixel image between two 220-pixel bars.
CAMERA_CROP_LEFT = 0#220
CAMERA_CROP_RIGHT = 0#220
CAMERA_FRAME_SIZE = (800,600)#(1480, 1080)

# Prefer files named camera_params_<profile>.py and
# endoscope_calibration_<profile>.yaml when they exist for the selected camera.
CAMERA_CALIBRATION_PROFILE = "800x600"#"1480x1080"

# Calibration session used by both startup validation and runtime loading.
# Relative paths start at vppv_voice, regardless of the working directory.
# Set to None to select camera_intrinsics/<serial>/<zoom> instead.
# SURGICALCOPILOT_CAMERA_CALIBRATION_DIR can override this for one launch.
CAMERA_CALIBRATION_DIR = "config/camera_calibration"
