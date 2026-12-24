import math
import threading
import time

import cv2
import numpy as np
from constants import MAV_COM, MAV_MSG_FREQ
from gz.msgs.image_pb2 import Image
from gz.transport import Node
from mavLink_handler import FlightMode, MavLinkHandler


CAMERA_TOPIC = "/iris/downward_camera"
RGB_INT8 = Image.DESCRIPTOR.fields_by_name[
    "pixel_format_type"
].enum_type.values_by_name["RGB_INT8"].number
TARGET_LATITUDE = 32.143586
TARGET_LONGITUDE = 34.914777
WORLD_ORIGIN_LATITUDE = 32.143270
WORLD_ORIGIN_LONGITUDE = 34.914392
WORLD_HEADING_DEGREES = 0.0
DRONE_START_WORLD_X_METERS = 91.044026
DRONE_START_WORLD_Y_METERS = 46.368284
MAX_START_POSITION_ERROR_METERS = 25.0
MAX_TARGET_DISTANCE_METERS = 100.0
FLIGHT_ALTITUDE_METERS = 2.0
POSITION_TOLERANCE_METERS = 1.0
TAKEOFF_TIMEOUT_SECONDS = 45
FLIGHT_TIMEOUT_SECONDS = 120
CAMERA_HORIZONTAL_FOV_RADIANS = 1.047
CAMERA_VERTICAL_FOV_RADIANS = 0.785
BALL_CENTER_TOLERANCE_METERS = 0.08
MAX_ALIGNMENT_STEP_METERS = 1.0
MAX_ALIGNMENT_ATTEMPTS = 8
ALIGNMENT_FLIGHT_TIMEOUT_SECONDS = 30
ALIGNMENT_DETECTION_CONFIRMATION_FRAMES = 2
VISUAL_LOCK_TIMEOUT_SECONDS = 15


def image_to_bgr(image: Image) -> np.ndarray:
    if image.pixel_format_type != RGB_INT8:
        raise ValueError(
            f"Unsupported Gazebo camera pixel format: {image.pixel_format_type}"
        )
    if image.width <= 0 or image.height <= 0 or image.step < image.width * 3:
        raise ValueError("Gazebo camera published invalid image dimensions")

    pixels = np.frombuffer(image.data, dtype=np.uint8)
    if pixels.size != image.height * image.step:
        raise ValueError("Gazebo camera image data does not match the frame size")
    rgb = pixels.reshape(image.height, image.step)[:, : image.width * 3]
    return cv2.cvtColor(
        rgb.reshape(image.height, image.width, 3),
        cv2.COLOR_RGB2BGR,
    )


def detect_red_ball(frame: np.ndarray) -> tuple[int, int, int] | None:
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, 90, 70), (12, 255, 255))
    mask |= cv2.inRange(hsv, (168, 90, 70), (179, 255, 255))
    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        np.ones((5, 5), np.uint8),
    )
    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        np.ones((9, 9), np.uint8),
    )

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    candidates: list[tuple[float, int, int, int]] = []
    for contour in contours:
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)
        if area < 120 or perimeter <= 0:
            continue

        (center_x, center_y), radius = cv2.minEnclosingCircle(contour)
        circle_area = np.pi * radius * radius
        fill_ratio = area / circle_area if circle_area > 0 else 0
        circularity = 4 * np.pi * area / (perimeter * perimeter)
        if radius >= 5 and fill_ratio >= 0.55 and circularity >= 0.55:
            candidates.append(
                (area, int(center_x), int(center_y), int(radius))
            )

    if not candidates:
        return None
    _, center_x, center_y, radius = max(candidates)
    return center_x, center_y, radius


class GazeboRedBallCamera:
    def __init__(self, ball_found: threading.Event) -> None:
        self._ball_found = ball_found
        self._frame_ready = threading.Event()
        self._lock = threading.Lock()
        self._detection: tuple[int, int, int, int, int, float] | None = None
        self._callback_error: Exception | None = None
        self._consecutive_detections = 0
        self._node = Node()
        if not self._node.subscribe(Image, CAMERA_TOPIC, self._on_image):
            raise RuntimeError(
                f"Could not subscribe to Gazebo camera topic {CAMERA_TOPIC}"
            )

    def _on_image(self, image: Image) -> None:
        try:
            frame = image_to_bgr(image)
            detection = detect_red_ball(frame)
        except (ValueError, cv2.error) as error:
            with self._lock:
                self._callback_error = error
            self._frame_ready.set()
            return

        with self._lock:
            self._callback_error = None
            if detection is None:
                self._consecutive_detections = 0
                self._detection = None
            else:
                self._consecutive_detections += 1
                center_x, center_y, radius = detection
                height, width = frame.shape[:2]
                self._detection = (
                    center_x,
                    center_y,
                    radius,
                    width,
                    height,
                    time.monotonic(),
                )
                if self._consecutive_detections >= 3:
                    self._ball_found.set()
        self._frame_ready.set()

    def wait_for_frame(self, timeout: float = 10) -> None:
        if not self._frame_ready.wait(timeout):
            raise TimeoutError(
                f"No camera frames received on {CAMERA_TOPIC}; is Gazebo running?"
            )
        self._raise_callback_error()

    def wait_for_detection(
        self,
        timeout: float = VISUAL_LOCK_TIMEOUT_SECONDS,
    ) -> tuple[int, int, int, int, int]:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self._raise_callback_error()
            with self._lock:
                detection = self._detection
                consecutive_detections = self._consecutive_detections
            if (
                detection is not None
                and consecutive_detections >= ALIGNMENT_DETECTION_CONFIRMATION_FRAMES
                and time.monotonic() - detection[5] <= 0.5
            ):
                return detection[:5]
            time.sleep(0.05)
        raise TimeoutError(
            "Lost the red-ball camera lock; the drone is holding in LOITER "
            "instead of landing without visual confirmation"
        )

    def _raise_callback_error(self) -> None:
        with self._lock:
            error = self._callback_error
        if error is not None:
            raise RuntimeError(f"Could not decode Gazebo camera frame: {error}")


def world_xy_to_sitl_gps(x_meters: float, y_meters: float) -> tuple[float, float]:
    heading = math.radians(WORLD_HEADING_DEGREES)
    east_meters = x_meters * math.cos(heading) - y_meters * math.sin(heading)
    north_meters = x_meters * math.sin(heading) + y_meters * math.cos(heading)
    latitude = WORLD_ORIGIN_LATITUDE + math.degrees(north_meters / 6_371_000)
    longitude = WORLD_ORIGIN_LONGITUDE + math.degrees(
        east_meters
        / (6_371_000 * math.cos(math.radians(WORLD_ORIGIN_LATITUDE)))
    )
    return latitude, longitude


def gps_to_world_xy(latitude: float, longitude: float) -> tuple[float, float]:
    east_meters = (
        math.radians(longitude - WORLD_ORIGIN_LONGITUDE)
        * 6_371_000
        * math.cos(math.radians(WORLD_ORIGIN_LATITUDE))
    )
    north_meters = math.radians(latitude - WORLD_ORIGIN_LATITUDE) * 6_371_000
    heading = math.radians(WORLD_HEADING_DEGREES)
    world_x = east_meters * math.cos(heading) + north_meters * math.sin(heading)
    world_y = -east_meters * math.sin(heading) + north_meters * math.cos(heading)
    return world_x, world_y


def sitl_gps_to_world_xy(latitude: float, longitude: float) -> tuple[float, float]:
    return gps_to_world_xy(latitude, longitude)


def ball_offset_from_camera(
    detection: tuple[int, int, int, int, int],
    altitude_meters: float,
) -> tuple[float, float]:
    center_x, center_y, _, width, height = detection
    image_angle_x = (center_x - width / 2) * CAMERA_HORIZONTAL_FOV_RADIANS / width
    image_angle_y = (center_y - height / 2) * CAMERA_VERTICAL_FOV_RADIANS / height

    # The downward camera is mounted at 90 degrees yaw: image-right maps to +X,
    # while image-down maps to -Y in the Gazebo world.
    return (
        altitude_meters * math.tan(image_angle_x),
        -altitude_meters * math.tan(image_angle_y),
    )


def gps_distance_meters(
    first: tuple[float, float],
    second: tuple[float, float],
) -> float:
    latitude = math.radians((first[0] + second[0]) / 2)
    north = math.radians(second[0] - first[0]) * 6_371_000
    east = math.radians(second[1] - first[1]) * 6_371_000 * math.cos(latitude)
    return math.hypot(north, east)


def wait_for_gps_position(mavlink: MavLinkHandler) -> tuple[float, float, float]:
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        position = mavlink.get_curr_gps_position(timeout=1)
        if position is not None and position[0] != 0 and position[1] != 0:
            return position
    raise TimeoutError("Timed out waiting for the SITL GPS position")


def center_over_ball_and_land(
    mavlink: MavLinkHandler,
    camera: GazeboRedBallCamera,
) -> None:
    mavlink.change_flight_mode(FlightMode.LOITER)
    time.sleep(0.75)

    for attempt in range(1, MAX_ALIGNMENT_ATTEMPTS + 1):
        detection = camera.wait_for_detection()
        current_latitude, current_longitude, altitude = wait_for_gps_position(mavlink)
        offset_x, offset_y = ball_offset_from_camera(detection, altitude)
        distance = math.hypot(offset_x, offset_y)
        print(
            f"Visual alignment {attempt}: ball offset "
            f"x={offset_x:.2f} m, y={offset_y:.2f} m.",
            flush=True,
        )

        if distance <= BALL_CENTER_TOLERANCE_METERS:
            break

        step_scale = min(MAX_ALIGNMENT_STEP_METERS, distance) / distance
        step_x = offset_x * step_scale
        step_y = offset_y * step_scale
        current_x, current_y = sitl_gps_to_world_xy(
            current_latitude,
            current_longitude,
        )
        correction_target = world_xy_to_sitl_gps(
            current_x + step_x,
            current_y + step_y,
        )
        mavlink.change_flight_mode(FlightMode.GUIDED)
        try:
            mavlink.fly_gps_pos(
                correction_target[0],
                correction_target[1],
                altitude_meters=max(FLIGHT_ALTITUDE_METERS, altitude),
                tolerance=0.15,
                timeout=ALIGNMENT_FLIGHT_TIMEOUT_SECONDS,
            )
        finally:
            mavlink.change_flight_mode(FlightMode.LOITER)
        time.sleep(0.5)
    else:
        raise RuntimeError(
            "Could not center the ball within the alignment limit; "
            "the drone is holding in LOITER instead of landing"
        )

    print("Ball is centered under the camera; landing.", flush=True)
    mavlink.change_flight_mode(FlightMode.LAND)
    mavlink.wait_for_arm_state(False, timeout=90)
    print("Landed and disarmed over the red ball.", flush=True)


def main() -> None:
    if not MAV_COM.startswith("udp:127.0.0.1:"):
        raise RuntimeError(
            "This mission is simulation-only; configure MAV_COM to a local SITL UDP endpoint"
        )

    mavlink = MavLinkHandler(MAV_COM, MAV_MSG_FREQ)
    ball_found = threading.Event()
    camera = GazeboRedBallCamera(ball_found)
    camera.wait_for_frame()
    current_latitude, current_longitude, _ = wait_for_gps_position(mavlink)
    current_position = (current_latitude, current_longitude)
    expected_start = world_xy_to_sitl_gps(
        DRONE_START_WORLD_X_METERS,
        DRONE_START_WORLD_Y_METERS,
    )
    start_error = gps_distance_meters(current_position, expected_start)
    print(
        f"Current GPS: {current_latitude:.7f}, {current_longitude:.7f} "
        f"(start-point error {start_error:.1f} m).",
        flush=True,
    )
    if start_error > MAX_START_POSITION_ERROR_METERS:
        raise RuntimeError(
            "SITL GPS does not match the Gazebo drone start position. "
            "Start SITL with "
            "--custom-location=32.143270,34.914392,0,0 and try again."
        )

    target_world_x, target_world_y = gps_to_world_xy(
        TARGET_LATITUDE,
        TARGET_LONGITUDE,
    )
    sitl_target = world_xy_to_sitl_gps(target_world_x, target_world_y)
    target_distance = gps_distance_meters(
        current_position,
        sitl_target,
    )
    if target_distance > MAX_TARGET_DISTANCE_METERS:
        raise RuntimeError(
            f"Target is {target_distance:.1f} m from the drone, beyond the "
            f"{MAX_TARGET_DISTANCE_METERS:.0f} m mission safety limit"
        )

    print(
        f"Taking off to {FLIGHT_ALTITUDE_METERS:.1f} m, then flying to "
        f"{TARGET_LATITUDE}, {TARGET_LONGITUDE} "
        f"(SITL command {sitl_target[0]:.7f}, {sitl_target[1]:.7f}; "
        f"world x={target_world_x:.1f} m, y={target_world_y:.1f} m).",
        flush=True,
    )
    mavlink.change_flight_mode(FlightMode.GUIDED)
    if not mavlink.is_armed():
        mavlink.arm()
    mavlink.wait_for_arm_state(True, timeout=30)
    mavlink.takeoff(
        FLIGHT_ALTITUDE_METERS,
        wait_until_reached=True,
        tolerance=0.2,
        timeout=TAKEOFF_TIMEOUT_SECONDS,
    )
    ball_found.clear()
    mavlink.fly_gps_pos(
        sitl_target[0],
        sitl_target[1],
        altitude_meters=FLIGHT_ALTITUDE_METERS,
        tolerance=POSITION_TOLERANCE_METERS,
        timeout=FLIGHT_TIMEOUT_SECONDS,
        stop_event=ball_found,
    )
    if ball_found.is_set():
        print("Red ball detected; stopping route and centering over it.", flush=True)
        center_over_ball_and_land(mavlink, camera)
        return
    print(
        "Target reached; the drone is holding position in GUIDED mode.",
        flush=True,
    )


if __name__ == "__main__":
    main()
