import cv2
import time

# 1. Initialize the camera. '0' is typically the default built-in webcam.
cap = cv2.VideoCapture(0)

# Check if the webcam is opened correctly
if not cap.isOpened():
    print("Error: Could not open the camera.")
    exit()

cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
# cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
# cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
cap.set(cv2.CAP_PROP_FPS, 30)
actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
actual_fps = cap.get(cv2.CAP_PROP_FPS)
actual_fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
pixel_format = "".join(chr((actual_fourcc >> (8 * index)) & 0xFF) for index in range(4))
print(
    f"Camera mode: {actual_width}x{actual_height} at {actual_fps:.1f} FPS "
    f"({pixel_format.strip()})"
)
# if (actual_width, actual_height) != (1920, 1080):
    # print("Warning: Camera did not provide the requested 1080p resolution.")
if not 29 <= actual_fps <= 31:
    print("Warning: Camera did not provide the requested 30 FPS.")
print("Camera stream started. Press 'q' to quit.")

frame_count = 0
fps = 0.0
fps_window_start = time.perf_counter()

while True:
    # 2. Capture frame-by-frame
    ret, frame = cap.read()
    
    # If the frame wasn't grabbed successfully, break the loop
    if ret == False:
        print("Error: Can't receive frame. Exiting...")
        break

    frame_count += 1
    now = time.perf_counter()
    elapsed = now - fps_window_start
    if elapsed >= 1.0:
        fps = frame_count / elapsed
        frame_count = 0
        fps_window_start = now

    cv2.putText(
        frame,
        f"FPS: {fps:.1f}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )

    # 3. Display the frame in a window named 'Webcam Feed'
    cv2.imshow('Webcam Feed', frame)

    # 4. Stop the loop if the 'q' key is pressed
    # cv2.waitKey(1) waits for 1 millisecond for a key event
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# 5. Clean up: Release the camera hardware and close all window displays
cap.release()
cv2.destroyAllWindows()