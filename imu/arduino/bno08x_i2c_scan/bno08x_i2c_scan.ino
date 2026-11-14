// BNO08x I2C scan: 0x4A/0x4B 탐지 + SH-2 광고 패킷 일부 읽기
#include <Wire.h>

void setup() {
  Serial.begin(115200);
  while (!Serial) {}
  Wire.begin();
  Wire.setClock(100000);
  delay(300);  // BNO08x 부팅 대기
}

void loop() {
  Serial.println(F("--- scan ---"));
  uint8_t found = 0;
  for (uint8_t a = 1; a < 127; a++) {
    Wire.beginTransmission(a);
    uint8_t e = Wire.endTransmission();
    if (e == 0) {
      Serial.print(F("found 0x")); if (a < 16) Serial.print('0');
      Serial.println(a, HEX);
      found++;
    } else if (e == 4) {
      Serial.print(F("error at 0x")); Serial.println(a, HEX);
    }
  }
  Serial.print(F("total ")); Serial.println(found);

  // BNO08x 이면 SHTP 헤더(4바이트) 읽기
  for (uint8_t a = 0x4A; a <= 0x4B; a++) {
    if (Wire.requestFrom(a, (uint8_t)4) == 4) {
      uint8_t h[4]; for (int i = 0; i < 4; i++) h[i] = Wire.read();
      uint16_t len = ((uint16_t)(h[1] & 0x7F) << 8) | h[0];
      Serial.print(F("shtp@0x")); Serial.print(a, HEX);
      Serial.print(F(" len=")); Serial.print(len);
      Serial.print(F(" ch=")); Serial.print(h[2]);
      Serial.print(F(" seq=")); Serial.println(h[3]);
    }
  }
  delay(2000);
}
