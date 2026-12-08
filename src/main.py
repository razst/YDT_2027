from turtle import speed
from logger_handler import logger
from mavLink_handler import *
from constants import *
from camera_handler import *
from collections import deque # FIX 1: Import deque instead of queue
import time
from record_video import *


if __name__ == "__main__":

   logger.info("Starting autonumi script 2026...")
   # Connect the FC
   try:
      mavLink:MavLinkHandler = MavLinkHandler(MAV_COM,MAV_MSG_FREQ) 
   except Exception as e:
      logger.error("Unable to connect to FC")
      logger.error(f"Error: {e}")
      quit()
   logger.info("Connected to FC, about to ARM...")

   # wait 4 GUIDED mode
   # mavLink.wait_until_guided()
   mavLink.arm()  # Attempt to arm the drone
   mavLink.takeoff(3,True,0.1)  # Attempt to take off to an altitude of 3 meters
   logger.info("Takeoff completed.")
   mavLink.send_ned_velocity(2, 0, 0, 200)  # Move downwards for 5 seconds
   mavLink.land(True)  # Attempt to land the drone
   #logger.info("Landing completed.")
   


   quit()