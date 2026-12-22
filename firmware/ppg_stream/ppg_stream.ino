// PPG stream: MAX30102 on Seeed XIAO nRF52840
// Streams raw red and IR samples at 100 Hz over USB serial as "red,ir" lines.
//
// Wiring: VIN-3V3, GND-GND, SDA-D4, SCL-D5
// Library: SparkFun MAX3010x Pulse and Proximity Sensor Library

#include <Wire.h>
#include "MAX30105.h"  // the SparkFun library uses this name for MAX30102 too

MAX30105 sensor;

void setup() {
  Serial.begin(115200);
  unsigned long t0 = millis();
  while (!Serial && millis() - t0 < 3000) {}  // wait for USB serial, max 3 s

  if (!sensor.begin(Wire, I2C_SPEED_FAST)) {
    while (true) {
      Serial.println("# MAX30102 not found: check wiring (SDA-D4, SCL-D5, VIN-3V3, GND)");
      delay(1000);
    }
  }

  // LED brightness, sample average, LED mode (2 = red + IR), sample rate,
  // pulse width, ADC range. 400 Hz with 4-sample averaging gives 100 Hz output.
  byte ledBrightness = 0x1F;
  byte sampleAverage = 4;
  byte ledMode = 2;
  int sampleRate = 400;
  int pulseWidth = 411;
  int adcRange = 4096;
  sensor.setup(ledBrightness, sampleAverage, ledMode, sampleRate, pulseWidth, adcRange);

  Serial.println("# ready: red,ir at 100 Hz");
}

void loop() {
  sensor.check();  // read any new samples from the sensor FIFO
  while (sensor.available()) {
    Serial.print(sensor.getFIFORed());
    Serial.print(',');
    Serial.println(sensor.getFIFOIR());
    sensor.nextSample();
  }
}
