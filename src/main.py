from constants import MAV_COM, MAV_MSG_FREQ
from logger_handler import logger
from mavLink_handler import FlightMode, MavLinkHandler
from record_video import RecordVideo
from scan_handler import *
# (
#     FIELD_BOUNDARY,
#     LEFT_SCAN_BOUNDARY,
#     SCAN_FORWARD,
#     SCAN_START,
#     TAKEOFF_POINT,
#     FieldScan,
# )


def main() -> None:



    logger.info("Starting YDT 2027 autonomous field scan demo")
    try:
        mavlink = MavLinkHandler(MAV_COM, MAV_MSG_FREQ)
    except Exception:
        logger.exception("Unable to connect to the flight controller")
        raise
    # cam_buffer = deque(maxlen=1)
    # camera = Camera(cam_buffer, True)
    # recorder = RecordVideo(cam_buffer,True) 

    # wait 4 GUIDED mode
    mavlink.change_flight_mode(FlightMode.GUIDED)
    mavlink.arm()  # Attempt to arm the drone
    mavlink.takeoff(3,True,0.1,timeout=120)  # Attempt to take off to an altitude of 3 meters
    logger.info("Takeoff completed.")
    p_list = generate_triangle_grid_gps(POINT_A, POINT_B, POINT_C)
    for point in p_list:
        mavlink.fly_gps_pos(
            point[0],
            point[1],
            altitude_meters=3.0,
            tolerance=0.5,
            timeout=120,
        )
        print(f"Target {point}:", point)
        print("Reported position:", mavlink.get_curr_gps_position(timeout=2))
    mavlink.change_flight_mode(FlightMode.RTL)





    # mavlink.land(True)  # Attempt to land the drone
    # logger.info("Landing completed.")

    # scanner = FieldScan(
    #     mavlink,
    #     FIELD_BOUNDARY,
    #     TAKEOFF_POINT,
    #     SCAN_START,
    #     SCAN_FORWARD,
    #     scan_boundary_points=LEFT_SCAN_BOUNDARY,
    #     altitude_meters=3.0,
    #     line_spacing_meters=2.0,
    # )
    # logger.info("Starting YDT 2027 autonomous field scan demo from F, with the first sweep B to C")
    # if not scanner.execute():
    #     logger.error("Field scan stopped before completing")
    #     return

    # logger.info("Scan complete; returning to F to land")
    # mavlink.land(wait_until_reached=True, timeout=120)
    # logger.info("Landed at F")


if __name__ == "__main__":
    main()