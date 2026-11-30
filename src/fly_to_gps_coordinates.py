import math
import time

from constants import MAV_COM, MAV_MSG_FREQ
from mavLink_handler import FlightMode, MavLinkHandler


TARGET_LATITUDE = 32.143586
TARGET_LONGITUDE = 34.914777
WORLD_ORIGIN_LATITUDE = 32.143270
WORLD_ORIGIN_LONGITUDE = 34.914392
WORLD_HEADING_DEGREES = 26.6
DRONE_START_WORLD_X_METERS = 101.8
DRONE_START_WORLD_Y_METERS = 3.2
MAX_START_POSITION_ERROR_METERS = 25.0
MAX_TARGET_DISTANCE_METERS = 100.0
FLIGHT_ALTITUDE_METERS = 2.0
POSITION_TOLERANCE_METERS = 1.0
TAKEOFF_TIMEOUT_SECONDS = 45
FLIGHT_TIMEOUT_SECONDS = 120


def world_xy_to_sitl_gps(x_meters: float, y_meters: float) -> tuple[float, float]:
    latitude = WORLD_ORIGIN_LATITUDE + math.degrees(y_meters / 6_371_000)
    longitude = WORLD_ORIGIN_LONGITUDE + math.degrees(
        x_meters / (6_371_000 * math.cos(math.radians(WORLD_ORIGIN_LATITUDE)))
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


def main() -> None:
    if not MAV_COM.startswith("udp:127.0.0.1:"):
        raise RuntimeError(
            "This mission is simulation-only; configure MAV_COM to a local SITL UDP endpoint"
        )

    mavlink = MavLinkHandler(MAV_COM, MAV_MSG_FREQ)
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
    mavlink.fly_gps_pos(
        sitl_target[0],
        sitl_target[1],
        altitude_meters=FLIGHT_ALTITUDE_METERS,
        tolerance=POSITION_TOLERANCE_METERS,
        timeout=FLIGHT_TIMEOUT_SECONDS,
    )
    print(
        "Target reached; the drone is holding position in GUIDED mode.",
        flush=True,
    )


if __name__ == "__main__":
    main()
