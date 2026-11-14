import struct
from bno08x_uno_bridge.protocol import (FrameParser, ImuFrame, MagFrame, StatusFrame,
                                        TYPE_IMU, TYPE_MAG, TYPE_STATUS, encode)


def imu_bytes(seq=7):
    return encode(TYPE_IMU, struct.pack('<BI5f3f3fB', seq, 1234, 0., 0., 0., 1., 0.1,
                                        0.01, 0.02, 0.03, 0., 0., 9.8, 0b11000011 | (2 << 2)))


def test_roundtrip_all_types():
    data = (imu_bytes() + encode(TYPE_MAG, struct.pack('<BI3fB', 1, 5, 10., 20., -40., 3))
            + encode(TYPE_STATUS, bytes([1, 0x4B, 10])))
    fr = FrameParser().feed(data)
    assert [type(f) for f in fr] == [ImuFrame, MagFrame, StatusFrame]
    imu = fr[0]
    assert imu.seq == 7 and imu.quat_xyzw == (0., 0., 0., 1.)
    assert imu.quat_status == 3 and imu.gyro_status == 2 and imu.gyro_fresh and imu.accel_fresh
    assert abs(imu.accel[2] - 9.8) < 1e-5
    assert fr[1].field_ut == (10., 20., -40.) and fr[1].status == 3
    assert fr[2].code == 1 and fr[2].a == 0x4B


def test_garbage_split_and_bad_checksum():
    p = FrameParser()
    good = imu_bytes()
    corrupt = bytearray(imu_bytes(8)); corrupt[10] ^= 0xFF
    stream = b'\x00\xaa\x13bootloader' + bytes(corrupt) + good + good
    out = []
    for i in range(0, len(stream), 5):          # 쪼개서 들어와도 복원
        out += p.feed(stream[i:i + 5])
    assert len(out) == 2 and all(f.seq == 7 for f in out)
    assert p.bad_checksum == 1
