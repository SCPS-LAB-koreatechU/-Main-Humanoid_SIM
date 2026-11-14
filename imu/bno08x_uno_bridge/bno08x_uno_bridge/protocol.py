"""Uno 펌웨어(firmware/bno08x_uno_serial) 시리얼 프레임 파서. ROS 의존성 없음."""
import struct
from dataclasses import dataclass
from typing import List, Optional, Tuple

SYNC = b'\xaa\x55'
TYPE_IMU, TYPE_MAG, TYPE_STATUS = 1, 2, 3
_IMU = struct.Struct('<BI5f3f3fB')   # 50 B
_MAG = struct.Struct('<BI3fB')       # 18 B
_LEN = {TYPE_IMU: _IMU.size, TYPE_MAG: _MAG.size, TYPE_STATUS: 3}

STATUS_NAMES = {1: 'ready', 2: 'sensor begin failed', 3: 'watchdog re-init', 4: 'rate set',
                5: 'calibration saved'}


@dataclass
class ImuFrame:
    seq: int
    t_us: int
    quat_xyzw: Tuple[float, float, float, float]
    quat_acc_rad: float
    gyro: Tuple[float, float, float]
    accel: Tuple[float, float, float]
    quat_status: int
    gyro_status: int
    accel_status: int
    gyro_fresh: bool
    accel_fresh: bool


@dataclass
class MagFrame:
    seq: int
    t_us: int
    field_ut: Tuple[float, float, float]
    status: int


@dataclass
class StatusFrame:
    code: int
    a: int
    b: int

    @property
    def name(self) -> str:
        return STATUS_NAMES.get(self.code, f'unknown({self.code})')


def fletcher16(data: bytes) -> Tuple[int, int]:
    a = b = 0
    for x in data:
        a = (a + x) & 0xFF
        b = (b + a) & 0xFF
    return a, b


def encode(ftype: int, payload: bytes) -> bytes:
    """테스트용 인코더(펌웨어와 동일 형식)."""
    body = bytes([ftype, len(payload)]) + payload
    return SYNC + body + bytes(fletcher16(body))


def _decode(ftype: int, p: bytes):
    if ftype == TYPE_IMU:
        v = _IMU.unpack(p)
        st = v[13]
        return ImuFrame(v[0], v[1], tuple(v[2:6]), v[6], tuple(v[7:10]), tuple(v[10:13]),
                        st & 3, (st >> 2) & 3, (st >> 4) & 3, bool(st & 0x40), bool(st & 0x80))
    if ftype == TYPE_MAG:
        v = _MAG.unpack(p)
        return MagFrame(v[0], v[1], tuple(v[2:5]), v[5])
    if ftype == TYPE_STATUS:
        return StatusFrame(p[0], p[1], p[2])
    return None


class FrameParser:
    """바이트 스트림을 받아 프레임 목록을 돌려준다. 동기화가 깨져도 다음 SYNC 에서 복구."""

    MAX_BUF = 4096

    def __init__(self):
        self._buf = bytearray()
        self.bad_checksum = 0
        self.unknown_type = 0

    def feed(self, data: bytes) -> List[object]:
        self._buf += data
        out = []
        buf = self._buf
        while True:
            i = buf.find(SYNC)
            if i < 0:
                del buf[:-1]          # 마지막 0xAA 는 다음 0x55 와 이어질 수 있음
                break
            if i:
                del buf[:i]
            if len(buf) < 4:
                break
            ftype, ln = buf[2], buf[3]
            if _LEN.get(ftype) != ln:
                self.unknown_type += 1
                del buf[:2]
                continue
            if len(buf) < 6 + ln:
                break
            body = bytes(buf[2:4 + ln])
            if fletcher16(body) != (buf[4 + ln], buf[5 + ln]):
                self.bad_checksum += 1
                del buf[:2]
                continue
            frame = _decode(ftype, body[2:])
            del buf[:6 + ln]
            if frame is not None:
                out.append(frame)
        if len(buf) > self.MAX_BUF:
            del buf[:-self.MAX_BUF // 2]
        return out
