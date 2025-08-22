#!/usr/bin/env python3
import socket
import struct
from time import sleep

import rclpy
from rclpy.node import Node
from rclpy.executors import MultiThreadedExecutor
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup

from geometry_msgs.msg import Vector3Stamped
from std_msgs.msg import Int8

from siyi_sdk.siyi_sdk import SIYISDK

# Constants
_GET_GIMBAL_ATTITUDE_TOPIC = "a8_mini/get_gimbal_attitude"
_SET_GIMBAL_ATTITUDE_TOPIC = "a8_mini/set_gimbal_attitude"
_SET_SOFT_RESTART_TOPIC    = "a8_mini/set_soft_restart"
_CONTROLLER_NODE_NAME = "a8mini_controller_node"
_GIMBAL_FRAME_ID = "A8MINI_Camera_Gimbal"
A8MINI_SERVER_IP = "192.168.10.25"
A8MINI_SERVER_PORT = 37260
_PUBLISH_PERIOD_SEC = 0.05
_QUEUE_SIZE = 100
_THREAD_COUNT = 2
_SHUTDOWN_TIMEOUT_SEC = 3.0

class CameraControllerNode(Node):
    def __init__(self, node_name: str = _CONTROLLER_NODE_NAME) -> None:
        super().__init__(node_name)

        # Declare parameters
        self.declare_parameter('system_id', 1)
        self.declare_parameter('camera_server_ip', A8MINI_SERVER_IP)
        self.declare_parameter('camera_port', A8MINI_SERVER_PORT)
        self.declare_parameter('publish_period_sec', _PUBLISH_PERIOD_SEC)

        self.system_id = self.get_parameter('system_id').get_parameter_value().integer_value
        self.pub_period = self.get_parameter('publish_period_sec').get_parameter_value().double_value
        camera_server_ip = self.get_parameter('camera_server_ip').get_parameter_value().string_value
        camera_port = self.get_parameter('camera_port').get_parameter_value().integer_value

        self.camera_ip = camera_server_ip
        self.camera_port = camera_port
        self._seq = 0  # SDK SEQ (0~65535), low byte first

        # Initialize camera with retry
        self.camera = SIYISDK(server_ip=camera_server_ip, port=camera_port)
        max_retries = 3
        for attempt in range(max_retries):
            try:
                self.camera.connect()
                self.get_logger().info("Camera connected successfully.")
                break
            except Exception as e:
                self.get_logger().warn(f"Camera connection attempt {attempt + 1} failed: {str(e)}")
                if attempt == max_retries - 1:
                    self.get_logger().error("Failed to connect to camera after retries.")
                    raise
                sleep(1)

        # Callback groups
        self.publishers_callback_group = MutuallyExclusiveCallbackGroup()
        self.subscribers_callback_group = MutuallyExclusiveCallbackGroup()

        # Publishers and subscribers
        self.att_publisher_ = self.create_publisher(
            Vector3Stamped,
            f"drone{self.system_id}/{_GET_GIMBAL_ATTITUDE_TOPIC}",
            _QUEUE_SIZE,
            callback_group=self.publishers_callback_group
        )

        self.att_subscriber_ = self.create_subscription(
            Vector3Stamped,
            f"drone{self.system_id}/{_SET_GIMBAL_ATTITUDE_TOPIC}",
            self.set_attitude_callback,
            10,
            callback_group=self.subscribers_callback_group
        )

        self.soft_restart_subscriber_ = self.create_subscription(
            Int8,
            f"drone{self.system_id}/{_SET_SOFT_RESTART_TOPIC}",
            self.set_soft_restart_callback,
            10,
            callback_group=self.subscribers_callback_group
        )

        # Timer for periodic publishing
        self.timer_ = self.create_timer(
            self.pub_period,
            self.publish_data,
            callback_group=self.publishers_callback_group
        )

    @staticmethod
    def _crc16_ccitt_xmodem(data: bytes) -> int:
        """CRC-16/CCITT (XModem), poly=0x1021, init=0x0000."""
        crc = 0x0000
        poly = 0x1021
        for b in data:
            crc ^= (b << 8) & 0xFFFF
            for _ in range(8):
                if crc & 0x8000:
                    crc = ((crc << 1) ^ poly) & 0xFFFF
                else:
                    crc = (crc << 1) & 0xFFFF
        return crc

    def _build_packet(self, cmd_id: int, data: bytes) -> bytes:
        stx  = b'\x55\x66'                 # 0x6655, low byte first
        ctrl = b'\x01'                     # matches examples in manual
        dlen = struct.pack('<H', len(data))
        seq  = struct.pack('<H', self._seq & 0xFFFF)
        self._seq = (self._seq + 1) & 0xFFFF
        body = stx + ctrl + dlen + seq + bytes([cmd_id]) + data
        crc  = struct.pack('<H', self._crc16_ccitt_xmodem(body))  # low byte first
        return body + crc

    def request_soft_restart(self, camera_reboot: int, gimbal_reset: int) -> None:
        """Send CMD_ID 0x80 (Soft Restart). Args are 0/1."""
        camera_reboot &= 1
        gimbal_reset  &= 1
        pkt = self._build_packet(0x80, bytes([camera_reboot, gimbal_reset]))
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.sendto(pkt, (self.camera_ip, self.camera_port))
            sock.close()
            self.get_logger().warn(
                f"Soft restart sent (camera={camera_reboot}, gimbal={gimbal_reset})."
            )
        except Exception as e:
            self.get_logger().error(f"Soft restart send failed: {e}")

    def set_soft_restart_callback(self, msg: Int8) -> None:
        """Int8 bitmask: 1=Camera reboot, 2=Gimbal reset, 3=both."""
        mask = int(msg.data)
        cam = 1 if (mask & 0x01) else 0
        gim = 1 if (mask & 0x02) else 0
        if cam == 0 and gim == 0:
            self.get_logger().warn("Soft restart: no action (0).")
        self.request_soft_restart(cam, gim)

    def publish_data(self) -> None:
        """Publishes the current gimbal attitude."""
        self.get_attitude_callback()

    def get_attitude_callback(self) -> None:
        """Publishes the current roll, pitch, and yaw of the A8 Mini camera."""
        try:
            yaw, pitch, roll = self.camera.getAttitude()
            msg = Vector3Stamped()
            msg.vector.x = roll
            msg.vector.y = pitch
            msg.vector.z = yaw
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.header.frame_id = _GIMBAL_FRAME_ID
            self.att_publisher_.publish(msg)
        except Exception as e:
            self.get_logger().error(f"Failed to get gimbal attitude: {str(e)}")

    def set_attitude_callback(self, msg: Vector3Stamped) -> None:
        """Sets the gimbal attitude based on received Vector3Stamped message.

        Args:
            msg (Vector3Stamped): pitch (vector.y) and yaw (vector.z). Roll (vector.x) is ignored.
        """
        pitch = msg.vector.y
        yaw = msg.vector.z

        # Validate pitch and yaw ranges (A8 mini: pitch -90~25, yaw -135~135)
        if not (-90.0 <= pitch <= 25.0 and -135.0 <= yaw <= 135.0):
            self.get_logger().error(f"Invalid attitude: pitch={pitch}, yaw={yaw}")
            return

        self.get_logger().info(f"Gimbal attitude set to (pitch={pitch}, yaw={yaw}).")
        try:
            if pitch == 0.0 and yaw == 0.0:
                self.camera.requestCenterGimbal()
            else:
                self.camera.requestSetAngles(yaw, pitch)
        except Exception as e:
            self.get_logger().error(f"Failed to set gimbal attitude: {str(e)}")

    def destroy_node(self) -> None:
        """Resets gimbal to (0, 0, 0) and disconnects camera before node destruction."""
        try:
            self.get_logger().info("Resetting gimbal to (0, 0, 0) and disconnecting camera.")
            self.camera.requestCenterGimbal()
            sleep(0.5)  # Allow time for gimbal reset
            self.camera.disconnect()
        except Exception as e:
            self.get_logger().error(f"Error during cleanup: {str(e)}")
        super().destroy_node()

def main(args=None):
    rclpy.init(args=args)
    node = CameraControllerNode()
    executor = MultiThreadedExecutor(num_threads=_THREAD_COUNT)
    executor.add_node(node)

    try:
        node.get_logger().info("Camera controller node started.")
        executor.spin()
    except KeyboardInterrupt:
        node.get_logger().info("Camera controller node stopped manually.")
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == "__main__":
    main()
