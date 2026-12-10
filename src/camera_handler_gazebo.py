from collections import deque

import cv2
import numpy as np
# from gz.msgs10.image_pb2 import Image
# from gz.transport13 import Node
from gz.msgs.image_pb2 import Image
from gz.transport import Node
from logger_handler import logger


CAMERA_TOPIC = "/iris/downward_camera"
RGB_INT8 = Image.DESCRIPTOR.fields_by_name[
    "pixel_format_type"
].enum_type.values_by_name["RGB_INT8"].number


def image_to_bgr(image: Image) -> np.ndarray:
    if image.pixel_format_type != RGB_INT8:
        raise ValueError(
            f"Unsupported Gazebo camera pixel format: {image.pixel_format_type}"
        )
    if image.width <= 0 or image.height <= 0 or image.step < image.width * 3:
        raise ValueError("Gazebo camera published invalid image dimensions")

    pixels = np.frombuffer(image.data, dtype=np.uint8)
    if pixels.size != image.height * image.step:
        raise ValueError("Gazebo camera image data does not match its dimensions")

    rgb = pixels.reshape(image.height, image.step)[:, : image.width * 3]
    rgb = rgb.reshape(image.height, image.width, 3)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


class Camera:
    def __init__(
        self,
        frame_buffers,
        auto_start: bool = False,
    ) -> None:
        self.frame_buffers = (
            frame_buffers if isinstance(frame_buffers, list) else [frame_buffers]
        )
        self.stopped = True
        self._node: Node | None = None

        if auto_start:
            self.start()

    def _on_image(self, image: Image) -> None:
        if self.stopped:
            return

        try:
            frame = image_to_bgr(image)
        except (ValueError, cv2.error) as error:
            logger.error("Could not decode Gazebo camera frame: %s", error)
            return

        for frame_buffer in self.frame_buffers:
            frame_buffer.append(frame)

    def start(self) -> "Camera":
        if self._node is not None:
            return self

        node = Node()
        self.stopped = False
        self._node = node
        if not node.subscribe(Image, CAMERA_TOPIC, self._on_image):
            self._node = None
            self.stopped = True
            raise RuntimeError(
                f"Could not subscribe to Gazebo camera topic {CAMERA_TOPIC}"
            )

        logger.info("Gazebo camera subscribed to %s", CAMERA_TOPIC)
        return self

    def stop(self) -> None:
        self.stopped = True
        if self._node is not None:
            self._node.unsubscribe(CAMERA_TOPIC)
            self._node = None