// BNO08x -> Arduino Uno -> USB serial binary bridge
//
// 리포트 구성은 업스트림 bno08x_ros2_driver 와 동일:
//   Rotation Vector, Accelerometer(중력 포함), Gyroscope(calibrated), Magnetic Field(calibrated)
//
// 프레임: 0xAA 0x55 | type | len | payload[len] | ck_a ck_b   (Fletcher-16, type~payload 대상)
//   type 1 IMU    : seq u8, t_us u32, qx qy qz qw f32, q_acc_rad f32,
//                   gx gy gz f32 [rad/s], ax ay az f32 [m/s^2],
//                   status u8 (bit0-1 q acc, 2-3 gyro acc, 4-5 accel acc, 6 gyro fresh, 7 accel fresh)
//   type 2 MAG    : seq u8, t_us u32, mx my mz f32 [uT], acc u8
//   type 3 STATUS : code u8, a u8, b u8
//                   1=ready(a=addr, b=1 이면 센서 리셋 없이 재접속 → 보정 유지), 2=begin fail,
//                   3=watchdog reinit, 4=rate set, 5=calibration saved
// 명령(ASCII, '\n' 종료):
//   "R <imu_ms> <mag_ms>" -> 리포트 주기 변경 (mag_ms=0 이면 끔)
//   "S"                   -> 현재 동적 보정값(DCD)을 센서 플래시에 저장
// 시리얼 포트를 열면 Uno 는 리셋되므로 호스트는 STATUS ready 를 기다린다.
// Uno 리셋 때 센서까지 리셋하면 실행 중 보정이 사라지므로, 센서가 응답하면 리셋 없이 붙는다.

#include <Wire.h>
// begin() 은 항상 센서를 소프트 리셋한다. 리셋 없이 붙기 위해 I2C 주소/포트 멤버에 접근.
#define private public
#include "SparkFun_BNO080_Arduino_Library.h"
#undef private

#define BNO_ADDR      0x4B   // 이 보드는 ADR=High (스캔 결과)
#define BAUD          115200
#define WATCHDOG_MS   500

BNO080 imu;

uint16_t imuMs = 10;   // 100 Hz
uint16_t magMs = 20;   // 50 Hz
uint8_t imuSeq = 0, magSeq = 0;
uint32_t lastDataMs = 0;

float gx, gy, gz, ax, ay, az;
uint8_t gAcc = 0, aAcc = 0;
bool gFresh = false, aFresh = false;

char cmdBuf[24];
uint8_t cmdLen = 0;

// ---------- framing ----------
uint8_t ckA, ckB;
inline void putByte(uint8_t b) { Serial.write(b); ckA += b; ckB += ckA; }
inline void putBytes(const void *p, uint8_t n) { const uint8_t *q = (const uint8_t *)p; while (n--) putByte(*q++); }
void beginFrame(uint8_t type, uint8_t len) {
  Serial.write(0xAA); Serial.write(0x55);
  ckA = ckB = 0;
  putByte(type); putByte(len);
}
void endFrame() { Serial.write(ckA); Serial.write(ckB); }

void sendStatus(uint8_t code, uint8_t a = 0, uint8_t b = 0) {
  beginFrame(3, 3); putByte(code); putByte(a); putByte(b); endFrame();
}

// ---------- sensor ----------
void enableReports() {
  imu.enableRotationVector(imuMs);
  delay(5);
  imu.enableAccelerometer(imuMs);
  delay(5);
  imu.enableGyro(imuMs);
  delay(5);
  imu.enableMagnetometer(magMs);   // 0 이면 센서가 해당 리포트를 끔
}

// 리셋 없이 접속: 제품 ID 요청에 응답하면 센서가 이미 동작 중인 것
bool attachSensor() {
  imu._deviceAddress = BNO_ADDR;
  imu._i2cPort = &Wire;
  imu._int = 255;
  Wire.beginTransmission(BNO_ADDR);
  if (Wire.endTransmission() != 0) return false;
  imu.shtpData[0] = SHTP_REPORT_PRODUCT_ID_REQUEST;
  imu.shtpData[1] = 0;
  imu.sendPacket(CHANNEL_CONTROL, 2);
  for (uint8_t i = 0; i < 40; i++) {          // 이미 흐르는 리포트 사이에서 응답 찾기
    if (imu.receivePacket() && imu.shtpHeader[2] == CHANNEL_CONTROL &&
        imu.shtpData[0] == SHTP_REPORT_PRODUCT_ID_RESPONSE) {
      Wire.setClock(400000);
      enableReports();
      lastDataMs = millis();
      return true;
    }
  }
  return false;
}

bool startSensor() {
  Wire.setClock(100000);
  if (!imu.begin(BNO_ADDR, Wire)) return false;
  Wire.setClock(400000);
  enableReports();
  lastDataMs = millis();
  return true;
}

void handleCommand() {
  cmdBuf[cmdLen] = 0;
  if (cmdBuf[0] == 'R') {
    long a = 0, b = 0;
    char *p = cmdBuf + 1;
    a = strtol(p, &p, 10);
    b = strtol(p, &p, 10);
    if (a >= 2 && a <= 1000 && b >= 0 && b <= 1000) {
      imuMs = a; magMs = b;
      enableReports();
      sendStatus(4, (uint8_t)imuMs, (uint8_t)magMs);
    }
  } else if (cmdBuf[0] == 'S') {
    imu.saveCalibration();
    sendStatus(5);
  }
  cmdLen = 0;
}

void setup() {
  Serial.begin(BAUD);
  Wire.begin();
  // Wire.begin() 은 SDA/SCL 내부 풀업(5 V)을 켠다. BNO08x 는 3.3 V 칩이므로 끄고,
  // GY-BNO08X 모듈의 3.3 V 쪽 풀업만 사용한다.
  digitalWrite(SDA, LOW);
  digitalWrite(SCL, LOW);
  delay(200);
  if (attachSensor()) {
    sendStatus(1, BNO_ADDR, 1);
    return;
  }
  while (!startSensor()) {
    sendStatus(2);
    delay(1000);
  }
  sendStatus(1, BNO_ADDR, 0);
}

void loop() {
  // 명령 수신
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n' || c == '\r') { if (cmdLen) handleCommand(); }
    else if (cmdLen < sizeof(cmdBuf) - 1) cmdBuf[cmdLen++] = c;
  }

  uint8_t id = imu.getReadings();
  if (id) lastDataMs = millis();

  switch (id) {
    case SENSOR_REPORTID_GYROSCOPE:
      gx = imu.getGyroX(); gy = imu.getGyroY(); gz = imu.getGyroZ();
      gAcc = imu.getGyroAccuracy(); gFresh = true;
      break;
    case SENSOR_REPORTID_ACCELEROMETER:
      ax = imu.getAccelX(); ay = imu.getAccelY(); az = imu.getAccelZ();
      aAcc = imu.getAccelAccuracy(); aFresh = true;
      break;
    case SENSOR_REPORTID_MAGNETIC_FIELD: {
      float m[3] = { imu.getMagX(), imu.getMagY(), imu.getMagZ() };
      uint8_t acc = imu.getMagAccuracy();
      uint32_t t = micros();
      beginFrame(2, 18);
      putByte(magSeq++); putBytes(&t, 4); putBytes(m, 12); putByte(acc);
      endFrame();
      break;
    }
    case SENSOR_REPORTID_ROTATION_VECTOR: {
      float q[5] = { imu.getQuatI(), imu.getQuatJ(), imu.getQuatK(), imu.getQuatReal(),
                     imu.getQuatRadianAccuracy() };
      float g[3] = { gx, gy, gz };
      float a[3] = { ax, ay, az };
      uint8_t st = (imu.getQuatAccuracy() & 3) | ((gAcc & 3) << 2) | ((aAcc & 3) << 4)
                   | (gFresh ? 0x40 : 0) | (aFresh ? 0x80 : 0);
      uint32_t t = micros();
      beginFrame(1, 50);
      putByte(imuSeq++); putBytes(&t, 4); putBytes(q, 20); putBytes(g, 12); putBytes(a, 12); putByte(st);
      endFrame();
      gFresh = aFresh = false;
      break;
    }
    default:
      break;
  }

  // 센서가 리셋되거나 멈추면 재초기화
  if (millis() - lastDataMs > WATCHDOG_MS) {
    sendStatus(3);
    if (!startSensor()) { sendStatus(2); delay(200); }
    lastDataMs = millis();
  }
}
