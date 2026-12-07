#!/usr/bin/env python3
"""
record_video.py — Record MP4 video from a ROS 2 `sensor_msgs/msg/Image` camera topic.

Works in both headless runs (`headless_rendering:=true bridge_chase_camera:=true`) and
Gazebo GUI sessions (`gui:=true bridge_chase_camera:=true`). Can also be imported via
`VideoFrameRecorder` inside evaluation nodes.
"""

import argparse
import os
import time
from typing import Optional, Tuple
import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image


def image_msg_to_bgr(msg: Image) -> Optional[np.ndarray]:
    """Decode `sensor_msgs/msg/Image` (rgb8 / bgr8 / rgba8 / bgra8 / mono8) into a BGR uint8 array."""
    if msg.height == 0 or msg.width == 0:
        return None
    enc = msg.encoding.lower()
    arr = np.frombuffer(msg.data, dtype=np.uint8)
    if enc == 'rgb8':
        frame = arr.reshape((msg.height, msg.width, 3))
        return cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    if enc == 'bgr8':
        return arr.reshape((msg.height, msg.width, 3)).copy()
    if enc == 'rgba8':
        frame = arr.reshape((msg.height, msg.width, 4))
        return cv2.cvtColor(frame, cv2.COLOR_RGBA2BGR)
    if enc == 'bgra8':
        frame = arr.reshape((msg.height, msg.width, 4))
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
    if enc == 'mono8':
        frame = arr.reshape((msg.height, msg.width))
        return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    return None


class VideoFrameRecorder:
    """Writes incoming BGR/Image frames cleanly to an MP4 file via OpenCV."""

    def __init__(self, out_path: str, fps: float = 12.0):
        self.out_path = os.path.abspath(out_path)
        self.fps = float(fps)
        self.writer: Optional[cv2.VideoWriter] = None
        self.size: Optional[Tuple[int, int]] = None
        self.frame_count: int = 0

    def push_image_msg(self, msg: Image, hud_text: str = '') -> None:
        bgr = image_msg_to_bgr(msg)
        if bgr is None:
            return
        if hud_text:
            cv2.rectangle(bgr, (0, 0), (bgr.shape[1], 24), (20, 20, 20), -1)
            cv2.putText(bgr, hud_text, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 240, 240), 1)
        if self.writer is None:
            os.makedirs(os.path.dirname(self.out_path), exist_ok=True)
            h, w = bgr.shape[:2]
            self.size = (w, h)
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            self.writer = cv2.VideoWriter(self.out_path, fourcc, self.fps, self.size)
        if self.writer.isOpened():
            self.writer.write(bgr)
            self.frame_count += 1

    def close(self) -> int:
        if self.writer is not None:
            self.writer.release()
            self.writer = None
        return self.frame_count


class CameraRecorderNode(Node):
    def __init__(self, topic: str, out_path: str, fps: float):
        super().__init__('chase_camera_recorder')
        self.recorder = VideoFrameRecorder(out_path=out_path, fps=fps)
        self.create_subscription(Image, topic, self._on_img, 10)
        self.get_logger().info(f'Recording {topic} -> {out_path} @ {fps} FPS')

    def _on_img(self, msg: Image) -> None:
        self.recorder.push_image_msg(msg)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--topic', default='/chase_camera/image')
    parser.add_argument('--out', required=True)
    parser.add_argument('--fps', type=float, default=12.0)
    parser.add_argument('--duration', type=float, default=20.0, help='Wall-clock recording duration (s)')
    args = parser.parse_args()

    rclpy.init()
    node = CameraRecorderNode(topic=args.topic, out_path=args.out, fps=args.fps)
    t0 = time.monotonic()
    try:
        while rclpy.ok() and (time.monotonic() - t0) < args.duration:
            rclpy.spin_once(node, timeout_sec=0.05)
    except KeyboardInterrupt:
        pass
    finally:
        n_frames = node.recorder.close()
        print(f'[record_video] Wrote {n_frames} frames to {args.out}')
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()

