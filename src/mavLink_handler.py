import threading
from enum import IntEnum

from pymavlink import mavutil
import math
import time
from constants import*
from logger_handler import logger


class FlightMode(IntEnum):
    STABILIZE = 0
    GUIDED = 4
    LOITER = 5
    RTL = 6
    LAND = 9


class NotGuidedException(Exception):
    def __init__(self, message="Drone not in GUIDED mode"):
        self.message = message
        super().__init__(self.message)


class MavLinkCommandError(Exception):
    def __init__(self, message="MavLink command failed"):
        self.message = message
        super().__init__(self.message)

class MavLinkHandler:
    def __init__(self, connection_string,msg_frq=1): # msg freq in Hz
        self._last_pos = 0
        self._connection = self._connect(connection_string,msg_frq)
        
    def _check_guided_mode(self):
        mode = self.get_curr_mode()
        logger.debug(f"mode={mode}")
        if mode != FlightMode.GUIDED:
            raise NotGuidedException
        else:
            return True 
    def wait_until_guided(self):
        mode = self.get_curr_mode()
        logger.debug(f"mode={mode.name}")
        while mode != FlightMode.GUIDED:
            mode = self.get_curr_mode()
            logger.debug(f"mode={mode.name}")
    def _connect(self,connection_string,msg_frq):
        the_connection = mavutil.mavlink_connection(connection_string,source_system=1,baud=BAUD_RATE)
        the_connection.wait_heartbeat()
        logger.info("Heartbeat from system (system %u component %u)" % (the_connection.target_system, the_connection.target_component))

        # ask to get all messages in a rate of msg_frq Hz
        data_rate = msg_frq # Hz
        the_connection.mav.request_data_stream_send(the_connection.target_system, the_connection.target_component,
        mavutil.mavlink.MAV_DATA_STREAM_ALL, data_rate, 1)
        return the_connection


    # wait for the next message of type. msg_type can be str or list of str. passing empty string will return the next message of any type
    # for list of message type in ardupilot: https://ardupilot.org/copter/docs/ArduCopter_MAVLink_Messages.html#requestable-messages
    # some common ones: ATTITUDE, RAW_IMU, HEARTBEAT, WIND, RC_CHANNELS
    def _get_message(self, msg_type:str, timeout=None):
        if msg_type == "" or msg_type is None:
            if timeout is None:
                msg = self._connection.recv_match(blocking=True)
            else:
                msg = self._connection.recv_match(blocking=True, timeout=timeout)
            if msg is None:
                logger.warning("Timeout waiting for any message")
                return None
            logger.debug(msg.get_type())
            return msg

        # Get the first message of the type (blocking)
        if timeout is None:
            msg = self._connection.recv_match(type=msg_type, blocking=True)
        else:
            msg = self._connection.recv_match(type=msg_type, blocking=True, timeout=timeout)
        if msg is None:
            logger.warning(f"Timeout waiting for message of type {msg_type}")
            return None

        # Drain the buffer for the same type to get the most recent one
        while True:
            next_msg = self._connection.recv_match(type=msg_type, blocking=False)
            if next_msg is None:
                break
            msg = next_msg

        return msg        


    def takeoff(self, takeoff_alt_meters, wait_until_reached=False, tolerance=0.5, timeout=30):
        """Command takeoff and optionally wait for the requested relative altitude."""
        if wait_until_reached and (tolerance < 0 or timeout <= 0):
            raise ValueError("tolerance must be non-negative and timeout must be positive")

        deadline = time.monotonic() + timeout if wait_until_reached else None

        # ******* TAKEOFF ******** 
        self._connection.mav.command_long_send(self._connection.target_system, self._connection.target_component,
                                                mavutil.mavlink.MAV_CMD_NAV_TAKEOFF, 0, 0, 0, 0, 0, 0, 0, takeoff_alt_meters)
        if deadline is None:
            msg = self._connection.recv_match(type='COMMAND_ACK', blocking=True)
        else:
            remaining = deadline - time.monotonic()
            msg = None if remaining <= 0 else self._connection.recv_match(
                type='COMMAND_ACK', blocking=True, timeout=remaining
            )
        if msg is None:
            error_msg = "Timeout waiting for TAKEOFF ACK"
            self.send_text(error_msg)
            raise MavLinkCommandError(error_msg)

        if msg.result != 0:
            self.send_text("Unable to Take off")
            if wait_until_reached:
                raise MavLinkCommandError("Unable to Take off")
        else:
            self.send_text("Taking off...")

        if not wait_until_reached:
            return

        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                error_msg = f"Timed out reaching takeoff altitude {takeoff_alt_meters}m"
                self.send_text(error_msg)
                raise MavLinkCommandError(error_msg)

            current_height = self.get_curr_height(timeout=remaining)
            if current_height is not None and abs(current_height - takeoff_alt_meters) <= tolerance:
                self.send_text(f"Takeoff altitude reached: {current_height:.2f}m")
                return True

    def land(self, wait_until_reached=False, timeout=60):
        # ******* Land ********
        if wait_until_reached and timeout <= 0:
            raise ValueError("timeout must be positive")

        deadline = time.monotonic() + timeout if wait_until_reached else None
        self._connection.mav.command_long_send(self._connection.target_system, self._connection.target_component,
                                                mavutil.mavlink.MAV_CMD_NAV_LAND , 0, 0, 0, 0, 0, 0, 0, 0)
        if deadline is None:
            msg = self._connection.recv_match(type='COMMAND_ACK', blocking=True)
        else:
            remaining = deadline - time.monotonic()
            msg = None if remaining <= 0 else self._connection.recv_match(
                type='COMMAND_ACK', blocking=True, timeout=remaining
            )
        if msg is None:
            error_msg = "Timeout waiting for LAND ACK"
            self.send_text(error_msg)
            raise MavLinkCommandError(error_msg)

        if msg.result != 0:
            self.send_text("Unable to land")
            if wait_until_reached:
                raise MavLinkCommandError("Unable to land")
        else:
            self.send_text("Landing...")

        if not wait_until_reached:
            return

        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                error_msg = "Timed out waiting for landing"
                self.send_text(error_msg)
                raise MavLinkCommandError(error_msg)

            current_height = self.get_curr_height(timeout=remaining)
            if current_height is not None and current_height <= 0.1:
                self.send_text(f"Landing completed at {current_height:.2f}m")
                return True
    
    def lock_heading(self, heading_degrees):
        self._connection.mav.command_long_send(
            self._connection.target_system,
            self._connection.target_component,
            mavutil.mavlink.MAV_CMD_CONDITION_YAW,
            0,
            heading_degrees,  # target angle (0=North, 90=East, 180=South, 270=West)
            10,               # rotation speed deg/s
            1,                # direction: 1=CW, -1=CCW
            0,                # 0=absolute heading
            0, 0, 0
        )



    def set_motor_relay(self,relay,state):
        """
        state: 1 for ON, 0 for OFF
        """
        # MAV_CMD_DO_SET_RELAY (index 181)
        # Param 1: Relay number (0 for Relay1, 1 for Relay2, etc.)
        # Param 2: Setting (1 for ON, 0 for OFF)
        self._connection.mav.command_long_send(
            self._connection.target_system,
            self._connection.target_component,
            mavutil.mavlink.MAV_CMD_DO_SET_RELAY,
            0,      # Confirmation
            relay,      # Relay Instance (0 = RELAY1)
            state,  # 1 = ON, 0 = OFF
            0, 0, 0, 0, 0
        )
        status = "ON" if state == 1 else "OFF"
        logger.info(f"Motor Relay set to {status}")

    def move_servo(self, servo_channel, servo_angle):
        try:
            # ******* Send TEXT messages ********
            # Moves a servo connected to the ardupilot
            # aux_ch - use 7 for main_out 7, 8 for main_out 8
            # pwm - 900 = 0 degree, 2000 = 90 degree  
            logger.debug("requsting to move servo in FC")
            pwm_angle = int((2000 - 900) * (servo_angle / 90) + 900) 
            logger.debug(f"sending command move servo to FC with value: {pwm_angle}, channel: {servo_channel}, angle: {servo_angle}")
            self._connection.mav.command_long_send(self._connection.target_system, self._connection.target_component
            ,mavutil.mavlink.MAV_CMD_DO_SET_SERVO,0,servo_channel, pwm_angle, 0,0,0,0,0)
            # self.logger.debug("waiting to recev command ack from pix")
            # msg = self._connction.recv_match(type='COMMAND_ACK', blocking=True)
            # if msg.result != 0:
            #     self.logger.critical("Unable to move servo.")
            # else:
            #     self.logger.info("servo moved")
        except Exception as error:
            self.logger.exception("Failed to send move servo to FC")

    def send_text(self,msg):
        # ******* Send TEXT messages ********
        # how to send text that will show up on mission planner
        # use MAV_SEVERITY_WARNING. if you use MAV_SEVERITY_CRITICAL than it will not arm / takeoff. and MAV_SEVERITY_INFO will not always show up
        # can also use as b"Hello"
        self._connection.mav.statustext_send(mavutil.mavlink.MAV_SEVERITY_WARNING, bytes(msg,'utf-8'))
        logger.debug(msg)

    def change_flight_mode(self, mode: FlightMode):
        # ******* Change flight mode ********
        # mode values: https://ardupilot.org/copter/docs/parameters.html#fltmode1
        # see also https://ardupilot.org/dev/docs/mavlink-get-set-flightmode.html &
        mode = FlightMode(mode)
        self._connection.mav.command_long_send(self._connection.target_system, self._connection.target_component,
                                                mavutil.mavlink.MAV_CMD_DO_SET_MODE, 0, 1, int(mode), 0, 0, 0, 0, 0)
        msg = self._connection.recv_match(type='COMMAND_ACK',blocking=True)
        if msg is None:
            error_msg = f"Timeout waiting for ACK to change mode to {mode.name}"
            self.send_text(error_msg)
            raise MavLinkCommandError(error_msg)
        elif msg.result != 0:
            error_msg = f"Unable to change to mode {mode.name}"
            self.send_text(error_msg)
            raise MavLinkCommandError(error_msg)
        else:
            self.send_text(f"Mode changed to {mode.name}")

    def arm(self):
        # ******* ARM ********
        self._connection.mav.command_long_send(self._connection.target_system, self._connection.target_component,
                                                mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM, 0, 1, 0, 0, 0, 0, 0, 0)
        msg = self._connection.recv_match(type='COMMAND_ACK',blocking=True)
        if msg is None:
            error_msg = "Timeout waiting for ARM ACK"
            self.send_text(error_msg)
            raise MavLinkCommandError(error_msg)
        elif msg.result != 0:
            result = mavutil.mavlink.enums["MAV_RESULT"].get(msg.result)
            result_name = result.name if result is not None else "unknown result"
            error_msg = (
                f"Unable to ARM: autopilot returned {result_name} ({msg.result}), "
                f"detail={msg.result_param2}. Check the SITL console for the "
                "PreArm message explaining which check failed."
            )
            self.send_text(error_msg)
            raise MavLinkCommandError(error_msg)
        else:
            self.send_text("ARMED !!!!")

    def is_armed(self):
        msg = self._get_message("HEARTBEAT")
        while msg.type == mavutil.mavlink.MAV_TYPE_GCS:
            msg = self._get_message("HEARTBEAT")
        return bool(msg.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED)

    def wait_for_arm_state(self, armed, timeout=10):
        if timeout <= 0:
            raise ValueError("timeout must be positive")

        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break

            msg = self._get_message("HEARTBEAT", timeout=remaining)
            if msg is None:
                break
            if msg.type == mavutil.mavlink.MAV_TYPE_GCS:
                continue

            current_state = bool(
                msg.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED
            )
            if current_state == armed:
                return True

        state = "armed" if armed else "disarmed"
        raise TimeoutError(f"Timed out waiting for the vehicle to become {state}")

    def get_curr_mode(self):
        msg=self._get_message("HEARTBEAT")
        while msg.type ==6: # 6 is type GCS, we want to ignore these
            msg=self._get_message("HEARTBEAT")
        return FlightMode(msg.custom_mode)
        
    def get_curr_height(self, timeout=None):
        # msg = self._connection.recv_match(type='GLOBAL_POSITION_INT', blocking=True)
        msg = self._get_message('GLOBAL_POSITION_INT', timeout=timeout)
        if msg:
            if msg.get_type() == 'GLOBAL_POSITION_INT':
                alt_meter = msg.relative_alt / 1000
                self.send_text(f"Current height is {alt_meter} meters")
                return alt_meter
            else:
                self.send_text(f'didnt get the right message type')


    def get_curr_gps_position(self, timeout=None):
        msg = self._get_message("GLOBAL_POSITION_INT", timeout=timeout)
        if msg is None:
            return None
        return msg.lat / 1e7, msg.lon / 1e7, msg.relative_alt / 1000


    def ensure_height(self, target_height, tolerance=0.5, timeout=30):
        """
        Moves the drone up or down until it reaches the target height within tolerance.
        Returns True if target reached, False if timeout occurs.
        """
        start_time = time.time()
        logger.info(f"Ensuring height {target_height}m (tol: {tolerance}m)...")

        while time.time() - start_time < timeout:
            curr_h = self.get_curr_height()
            if curr_h is None:
                continue

            if abs(curr_h - target_height) <= tolerance:
                self.send_text(f"Height target reached: {curr_h:.2f}m")
                # Stop vertical movement
                self.send_ned_velocity(0, 0, 0, 100)
                return True

            # Determine velocity: -0.5 m/s (up) if too low, 0.5 m/s (down) if too high
            vel_z = -0.5 if curr_h < target_height else 0.5

            # Send velocity command
            self.send_ned_velocity(0, 0, vel_z, 100)  # Move vertically for 1 second


        self.send_text(f"Timed out reaching height {target_height}m")
        return False


    def fly_gps_pos(
        self,
        lat: float,
        lon: float,
        altitude_meters: float = 10.0,
        tolerance: float = 0.5,
        timeout: float = 120,
        stop_event: threading.Event | None = None,
    ) -> bool | None:
        if not -90 <= lat <= 90 or not -180 <= lon <= 180:
            raise ValueError("latitude and longitude are out of range")
        if altitude_meters < 0 or tolerance < 0 or timeout <= 0:
            raise ValueError(
                "altitude and tolerance must be non-negative; timeout must be positive"
            )

        self._check_guided_mode()
        self.send_text("Flying to target...")
        deadline = time.monotonic() + timeout

        while time.monotonic() < deadline:
            if stop_event is not None and stop_event.is_set():
                return False

            self._connection.mav.send(
                mavutil.mavlink.MAVLink_set_position_target_global_int_message(
                    10,
                    self._connection.target_system,
                    self._connection.target_component,
                    mavutil.mavlink.MAV_FRAME_GLOBAL_RELATIVE_ALT,
                    int(0b110111111000),
                    int(lat * 1e7),
                    int(lon * 1e7),
                    altitude_meters,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    1.57,
                    0.5,
                )
            )

            position = self.get_curr_gps_position(
                timeout=min(
                    0.2 if stop_event is not None else 1.0,
                    max(0, deadline - time.monotonic()),
                )
            )
            if stop_event is not None and stop_event.is_set():
                if position is not None:
                    self._connection.mav.send(
                        mavutil.mavlink.MAVLink_set_position_target_global_int_message(
                            10,
                            self._connection.target_system,
                            self._connection.target_component,
                            mavutil.mavlink.MAV_FRAME_GLOBAL_RELATIVE_ALT,
                            int(0b110111111000),
                            int(position[0] * 1e7),
                            int(position[1] * 1e7),
                            position[2],
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            1.57,
                            0.5,
                        )
                    )
                return False

            if position is not None:
                current_lat, current_lon, current_altitude = position
                mean_latitude = math.radians((lat + current_lat) / 2)
                north_meters = math.radians(lat - current_lat) * 6_371_000
                east_meters = (
                    math.radians(lon - current_lon)
                    * 6_371_000
                    * math.cos(mean_latitude)
                )
                horizontal_distance = math.hypot(north_meters, east_meters)
                if (
                    horizontal_distance <= tolerance
                    and abs(current_altitude - altitude_meters) <= tolerance
                ):
                    self.send_text("Target reached !")
                    return

            self._check_guided_mode()

        error_msg = f"Timed out flying to target ({lat}, {lon})"
        self.send_text(error_msg)
        raise MavLinkCommandError(error_msg)


    def fly_by_angles(self,roll_angle,pitch_angle,yaw_angle,duration,send_text=True):
        self._check_guided_mode()
        if send_text:
            self.send_text(f"ATT chnage r:{roll_angle},p:{pitch_angle}")
        # ******* Fly to using set attitude - doesnt requier GPS ********
        # e.g. to fly forward, pitch_angle=-5
        # see https://ardupilot.org/dev/docs/copter-commands-in-guided-mode.html#set-attitude-target
        # see https://github.com/dronekit/dronekit-python/blob/master/examples/set_attitude_target/set_attitude_target.py
        q = to_quaternion(roll_angle, pitch_angle, yaw_angle) # Quaternion
        self._connection.mav.send(mavutil.mavlink.MAVLink_set_attitude_target_message(10, self._connection.target_system,
                                self._connection.target_component, int(0b00000111), q, 0,0,0,0.5))

        start = time.time()
        while time.time() - start < duration:
            #self.send_text("attitude for "+str(int(duration - (time.time() - start)))+" sec")
            self._connection.mav.send(mavutil.mavlink.MAVLink_set_attitude_target_message(10, self._connection.target_system,
                                    self._connection.target_component, int(0b00000111), q, 0,0,0,0.5))
            time.sleep(0.1)
        # Reset attitude, or it will persist for 1s more due to the timeout
        q = to_quaternion(0,0,0) # Quaternion
        self._connection.mav.send(mavutil.mavlink.MAVLink_set_attitude_target_message(10, self._connection.target_system,
                                self._connection.target_component, int(0b00000111), q, 0,0,0,0.5))



    def send_ned_velocity(self,velocity_x, velocity_y, velocity_z, duration):
        """
        Move vehicle in direction based on specified velocity vectors.
        NED frame: +x is North (forward), +y is East (right), +z is Down (down).
        DURATION IN milliseconds,  SO 1000 = 1 SECOND
        """
        
        if velocity_z <0 and self.get_curr_height()> MAX_ALLOWED_ALT:
            velocity_z = 0 # This is to prevent the drone from flying too high during the search phase, which can cause it
            self.send_text(f"Moving up at {abs(velocity_z)} m/s")
            logger.info(f"reach max altitude, stop moving up and maintain current altitude")

            if (velocity_x == 0 and velocity_y ==0 and velocity_z ==0):
                return

        att = self._connection.recv_match(type='ATTITUDE', blocking=True)
        current_yaw = att.yaw  # radians, passed directly into the message

        msg = self._connection.mav.set_position_target_local_ned_encode(
            0,  # time_boot_ms
            self._connection.target_system,
            self._connection.target_component,
            mavutil.mavlink.MAV_FRAME_LOCAL_OFFSET_NED,
            0b0000101111000111,  # velocity + yaw enabled; bit 10 cleared = use yaw field
            0, 0, 0,             # x, y, z positions (not used)
            velocity_x, velocity_y, velocity_z,  # velocities in m/s
            0, 0, 0,             # acceleration (not used)
            current_yaw, 0       # hold current heading, yaw_rate=0
        )
        for _ in range(duration//10):  # Send the command every 0.01 seconds for the specified duration
            self._connection.mav.send(msg)
            time.sleep(0.01)
        # reset movment to 0,0,0 to stop the drone after the duration
        msg = self._connection.mav.set_position_target_local_ned_encode(
            0,  # time_boot_ms
            self._connection.target_system,
            self._connection.target_component,
            mavutil.mavlink.MAV_FRAME_LOCAL_OFFSET_NED,
            0b0000101111000111,  # velocity + yaw enabled; bit 10 cleared = use yaw field
            0, 0, 0,             # x, y, z positions (not used)
            0, 0, 0,  # velocities in m/s
            0, 0, 0,             # acceleration (not used)
            current_yaw, 0       # hold current heading, yaw_rate=0
        )
        self._connection.mav.send(msg)
        time.sleep(0.01)

            
def to_quaternion(roll = 0.0, pitch = 0.0, yaw = 0.0):
    """
    Convert degrees to quaternions
    """
    t0 = math.cos(math.radians(yaw * 0.5))
    t1 = math.sin(math.radians(yaw * 0.5))
    t2 = math.cos(math.radians(roll * 0.5))
    t3 = math.sin(math.radians(roll * 0.5))
    t4 = math.cos(math.radians(pitch * 0.5))
    t5 = math.sin(math.radians(pitch * 0.5))

    w = t0 * t2 * t4 + t1 * t3 * t5
    x = t0 * t3 * t4 - t1 * t2 * t5
    y = t0 * t2 * t5 + t1 * t3 * t4
    z = t1 * t2 * t4 - t0 * t3 * t5

    return [w, x, y, z]