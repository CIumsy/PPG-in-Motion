// PPG + motion stream: MAX30102 + MPU6050 on Seeed XIAO nRF52840
// Streams "red,ir,ax,ay,az" at 100 Hz over USB serial.
// ax, ay, az are raw MPU6050 readings at +/-4 g (8192 per g).
// If the MPU6050 is not found it still streams "red,ir" so the PPG keeps working.
//
// Wiring (both sensors share the I2C bus):
//   MAX30102: VIN-3V3, GND-GND, SDA-D4, SCL-D5
//   MPU6050 (GY-521): VCC-3V3, GND-GND, SDA-D4, SCL-D5 (leave AD0 unconnected = address 0x68)
// Library: SparkFun MAX3010x Pulse and Proximity Sensor Library

#include <Wire.h>
#include "MAX30105.h"  // the SparkFun library uses this name for MAX30102 too

const uint8_t MPU_ADDR = 0x68;
MAX30105 sensor;
bool haveImu = false;
int16_t ax = 0, ay = 0, az = 0;

void mpuWrite(uint8_t reg, uint8_t val) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(reg);
  Wire.write(val);
  Wire.endTransmission();
}

bool mpuBegin() {
  Wire.beginTransmission(MPU_ADDR);
  if (Wire.endTransmission() != 0) return false;  // nothing answered at 0x68
  mpuWrite(0x6B, 0x00);  // wake up (clear sleep bit)
  delay(50);
  mpuWrite(0x1C, 0x08);  // accelerometer range +/-4 g
  mpuWrite(0x1A, 0x03);  // digital low-pass filter about 44 Hz
  return true;
}

void mpuRead() {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x3B);  // ACCEL_XOUT_H
  if (Wire.endTransmission(false) != 0) return;
  if (Wire.requestFrom(MPU_ADDR, (uint8_t)6) != 6) return;
  uint8_t b[6];
  for (int i = 0; i < 6; i++) b[i] = Wire.read();  // read in order: high byte, then low byte
  ax = (int16_t)((b[0] << 8) | b[1]);
  ay = (int16_t)((b[2] << 8) | b[3]);
  az = (int16_t)((b[4] << 8) | b[5]);
}

void setup() {
  Serial.begin(115200);
  unsigned long t0 = millis();
  while (!Serial && millis() - t0 < 3000) {}

  if (!sensor.begin(Wire, I2C_SPEED_FAST)) {
    while (true) {
      Serial.println("# MAX30102 not found: check wiring (SDA-D4, SCL-D5, VIN-3V3, GND)");
      delay(1000);
    }
  }
  // brightness, sample average, LED mode (2 = red + IR), sample rate, pulse width, ADC range
  // 400 Hz with 4-sample averaging gives 100 Hz output
  sensor.setup(0x1F, 4, 2, 400, 411, 4096);

  haveImu = mpuBegin();
  if (haveImu) {
    Serial.println("# ready: red,ir,ax,ay,az at 100 Hz (accel +/-4 g)");
  } else {
    Serial.println("# MPU6050 not found at 0x68: streaming red,ir only");
  }
}

void loop() {
  sensor.check();  // read new samples from the MAX30102 FIFO
  if (sensor.available() && haveImu) mpuRead();  // one accel reading per batch of PPG samples
  while (sensor.available()) {
    Serial.print(sensor.getFIFORed());
    Serial.print(',');
    Serial.print(sensor.getFIFOIR());
    if (haveImu) {
      Serial.print(',');
      Serial.print(ax);
      Serial.print(',');
      Serial.print(ay);
      Serial.print(',');
      Serial.print(az);
    }
    Serial.println();
    sensor.nextSample();
  }
}
