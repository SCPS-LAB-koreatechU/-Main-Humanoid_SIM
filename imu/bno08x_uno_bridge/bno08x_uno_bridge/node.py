"""BNO08x(Arduino Uno 경유) -> ROS 2 sensor_msgs/Imu, MagneticField.

토픽·frame_id 는 업스트림 bno08x_driver 와 같게 맞춤 (imu, magnetic_field, bno085).
차이점: magnetic_field 는 REP-103/메시지 정의대로 Tesla 로 발행 (업스트림은 uT 그대로).
"""
import threading
import time

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Imu, MagneticField
from std_srvs.srv import Trigger
from geometry_msgs.msg import TransformStamped
from tf2_ros import TransformBroadcaster
import serial

from .protocol import FrameParser, ImuFrame, MagFrame, StatusFrame

ACC_NAMES = ('unreliable', 'low', 'medium', 'high')


class Bno08xUnoBridge(Node):
    def __init__(self):
        super().__init__('bno08x_uno_bridge')
        dp = self.declare_parameter
        self.port = dp('port', '/dev/ttyACM0').value
        self.baud = dp('baud', 115200).value
        self.frame_id = dp('frame_id', 'bno085').value
        self.pub_imu_en = dp('publish.imu.enabled', True).value
        self.imu_rate = dp('publish.imu.rate', 100).value
        self.pub_mag_en = dp('publish.magnetic_field.enabled', True).value
        self.mag_rate = dp('publish.magnetic_field.rate', 50).value
        self.mag_in_tesla = dp('magnetic_field_in_tesla', True).value
        self.gyro_var = dp('angular_velocity_variance', 1e-5).value
        self.accel_var = dp('linear_acceleration_variance', 1e-3).value
        self.mag_var = dp('magnetic_field_variance', 1e-12).value
        self.min_orient_var = dp('min_orientation_variance', 1e-4).value
        self.timeout = dp('data_timeout', 1.0).value
        # 방향 정확도가 high 로 이 시간(s) 유지되면 보정값을 센서 플래시에 1회 저장 (0 이면 끔)
        self.auto_save_after = dp('auto_save_calibration_after', 5.0).value
        # 시각화용: tf_parent_frame -> frame_id 로 센서 자세(회전만) 발행
        self.publish_tf = dp('publish_tf', False).value
        self.tf_parent = dp('tf_parent_frame', 'imu_world').value
        self.tf_height = dp('tf_height', 0.0).value
        self._tfb = TransformBroadcaster(self) if self.publish_tf else None

        self.imu_pub = self.create_publisher(Imu, 'imu', 10) if self.pub_imu_en else None
        self.mag_pub = (self.create_publisher(MagneticField, 'magnetic_field', 10)
                        if self.pub_mag_en else None)

        self._stop = threading.Event()
        self._stats = {'imu': 0, 'mag': 0}
        self._last_data = 0.0
        self._last_acc = None
        self._parser = FrameParser()
        self._ser = None
        self._ser_lock = threading.Lock()
        self._high_since = None
        self._auto_saved = False
        self._save_event = threading.Event()
        self.create_service(Trigger, '~/save_calibration', self._srv_save)
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        self.create_timer(10.0, self._report)
        self.get_logger().info(f'port={self.port} baud={self.baud} frame_id={self.frame_id} '
                               f'imu {self.imu_rate} Hz, mag {self.mag_rate} Hz')

    # ---------------- serial loop ----------------
    def _rate_cmd(self) -> bytes:
        imu_ms = max(2, min(1000, int(round(1000.0 / max(1, self.imu_rate)))))
        mag_ms = (max(2, min(1000, int(round(1000.0 / max(1, self.mag_rate)))))
                  if self.pub_mag_en else 0)
        return f'R {imu_ms} {mag_ms}\n'.encode()

    def _run(self):
        try:
            self._loop()
        except Exception as e:  # 종료 중 컨텍스트 무효화 등
            if not self._stop.is_set() and rclpy.ok():
                self.get_logger().error(f'serial thread crashed: {e!r}')

    def _loop(self):
        while not self._stop.is_set() and rclpy.ok():
            try:
                with serial.Serial(self.port, self.baud, timeout=0.05) as ser:
                    self._ser = ser
                    self.get_logger().info(f'{self.port} opened, waiting for Uno boot')
                    self._parser = FrameParser()
                    self._last_data = time.monotonic()
                    ready = False
                    last_rx = time.monotonic()
                    while not self._stop.is_set() and rclpy.ok():
                        data = ser.read(256)
                        frames = self._parser.feed(data)
                        if frames:
                            last_rx = time.monotonic()   # Uno 와 링크 살아 있음(상태 프레임 포함)
                        for f in frames:
                            if isinstance(f, StatusFrame):
                                self._on_status(f)
                                if f.code == 1:
                                    ready = True
                                    self._send(self._rate_cmd())
                            else:
                                self._last_data = time.monotonic()
                                if isinstance(f, ImuFrame):
                                    self._on_imu(f)
                                elif isinstance(f, MagFrame):
                                    self._on_mag(f)
                        if not ready and self._last_data and \
                                time.monotonic() - self._last_data > 4.0:
                            # 리셋 없이 이미 동작 중인 보드(DTR 리셋 비활성 등)
                            ready = True
                            self._send(self._rate_cmd())
                        if ready and self._high_since and not self._auto_saved and \
                                self.auto_save_after > 0 and \
                                time.monotonic() - self._high_since >= self.auto_save_after:
                            self._auto_saved = True
                            self.get_logger().info('orientation accuracy high for '
                                                   f'{self.auto_save_after:.0f} s -> auto-saving calibration')
                            self._send(b'S\n')
                        now = time.monotonic()
                        if ready and now - self._last_data > self.timeout:
                            self.get_logger().warn('no IMU data (Uno is re-initialising sensor)',
                                                   throttle_duration_sec=5.0)
                        # 포트를 다시 열면 Uno 가 리셋되므로, Uno 자체가 침묵할 때만 재접속
                        if now - last_rx > self.timeout + 3.0:
                            self.get_logger().warn('Uno silent, reopening serial port')
                            break
            except (serial.SerialException, OSError) as e:
                self._ser = None
                if self._stop.is_set() or not rclpy.ok():
                    return
                self.get_logger().warn(f'serial error: {e}; retry in 1 s',
                                       throttle_duration_sec=10.0)
                self._stop.wait(1.0)

    def _send(self, data: bytes) -> bool:
        ser = self._ser
        if ser is None:
            return False
        try:
            with self._ser_lock:
                ser.write(data)
            return True
        except (serial.SerialException, OSError):
            return False

    def _srv_save(self, req, res):
        self._save_event.clear()
        if not self._send(b'S\n'):
            res.success, res.message = False, 'serial port not open'
            return res
        ok = self._save_event.wait(1.0)
        acc = ACC_NAMES[self._last_acc] if self._last_acc is not None else 'unknown'
        res.success = ok
        res.message = (f'save DCD sent (orientation accuracy: {acc})' if ok
                       else 'no confirmation from Uno')
        return res

    # ---------------- handlers ----------------
    def _on_status(self, f: StatusFrame):
        if f.code == 1:
            how = ('attached without sensor reset (runtime calibration kept)' if f.b == 1
                   else 'sensor was reset (calibration reloaded from sensor flash)')
            self.get_logger().info(f'Uno ready: sensor 0x{f.a:02X}, {how}')
        elif f.code == 5:
            self._save_event.set()
            self.get_logger().info('calibration (DCD) saved to sensor flash')
        elif f.code == 4:
            self.get_logger().info(f'rate set: imu {f.a} ms, mag {f.b} ms')
        else:
            self.get_logger().warn(f'Uno status: {f.name}')

    def _on_imu(self, f: ImuFrame):
        self._stats['imu'] += 1
        acc = f.quat_status
        if acc != self._last_acc:
            self.get_logger().info(f'orientation accuracy: {ACC_NAMES[acc]} '
                                   f'(est {f.quat_acc_rad:.3f} rad)')
            self._last_acc = acc
        if acc == 3:
            if self._high_since is None:
                self._high_since = time.monotonic()
        else:
            self._high_since = None
        if not self.imu_pub:
            return
        m = Imu()
        m.header.stamp = self.get_clock().now().to_msg()
        m.header.frame_id = self.frame_id
        (m.orientation.x, m.orientation.y, m.orientation.z, m.orientation.w) = f.quat_xyzw
        ov = max(self.min_orient_var, f.quat_acc_rad ** 2)
        m.orientation_covariance = [ov, 0., 0., 0., ov, 0., 0., 0., ov]
        (m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z) = f.gyro
        m.angular_velocity_covariance = [self.gyro_var, 0., 0., 0., self.gyro_var, 0.,
                                         0., 0., self.gyro_var]
        (m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z) = f.accel
        m.linear_acceleration_covariance = [self.accel_var, 0., 0., 0., self.accel_var, 0.,
                                            0., 0., self.accel_var]
        self.imu_pub.publish(m)
        if self._tfb:
            t = TransformStamped()
            t.header.stamp = m.header.stamp
            t.header.frame_id = self.tf_parent
            t.child_frame_id = self.frame_id
            t.transform.translation.z = float(self.tf_height)
            t.transform.rotation = m.orientation
            self._tfb.sendTransform(t)

    def _on_mag(self, f: MagFrame):
        self._stats['mag'] += 1
        if not self.mag_pub:
            return
        k = 1e-6 if self.mag_in_tesla else 1.0
        m = MagneticField()
        m.header.stamp = self.get_clock().now().to_msg()
        m.header.frame_id = self.frame_id
        (m.magnetic_field.x, m.magnetic_field.y, m.magnetic_field.z) = (v * k for v in f.field_ut)
        m.magnetic_field_covariance = [self.mag_var, 0., 0., 0., self.mag_var, 0.,
                                       0., 0., self.mag_var]
        self.mag_pub.publish(m)

    def _report(self):
        imu, mag = self._stats['imu'] / 10.0, self._stats['mag'] / 10.0
        self._stats = {'imu': 0, 'mag': 0}
        p = self._parser
        self.get_logger().info(f'rx imu {imu:.1f} Hz, mag {mag:.1f} Hz, '
                               f'bad checksum {p.bad_checksum}, unknown {p.unknown_type}')

    def destroy_node(self):
        self._stop.set()
        self._thread.join(timeout=2.0)
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = Bno08xUnoBridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
