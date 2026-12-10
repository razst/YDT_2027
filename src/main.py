from logger_handler import logger
from mavLink_handler import *
from constants import *
from collections import deque
import time
from record_video import *
if CAMERA_IDX == -1:
    from camera_handler_gazebo import *
else:
    from camera_handler import *

if __name__ == "__main__":

   logger.info("Starting autonumi script 2027...")
   # Connect the FC
   try:
      mavLink:MavLinkHandler = MavLinkHandler(MAV_COM,MAV_MSG_FREQ) 
   except Exception as e:
      logger.error("Unable to connect to FC")
      logger.error(f"Error: {e}")
      quit()
   logger.info("Connected to FC, about to ARM...")
   cam_buffer = deque(maxlen=1)
   camera = Camera(cam_buffer, True)
   recorder = RecordVideo(cam_buffer,True) 

   # wait 4 GUIDED mode
   mavLink.wait_until_guided()
   mavLink.arm()  # Attempt to arm the drone
   mavLink.takeoff(8,True,0.1,timeout=120)  # Attempt to take off to an altitude of 3 meters
   logger.info("Takeoff completed.")
   mavLink.send_ned_velocity(2, 0, 0, 2000)  # Move forward for 2 seconds
   mavLink.land(True)  # Attempt to land the drone
   logger.info("Landing completed.")
   


   quit()