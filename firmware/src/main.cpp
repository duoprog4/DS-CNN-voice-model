// XIAO ESP32S3 Sense — onboard PDM mic capture -> PCM stream over USB Serial.
//
// Wiring: NONE needed. The mic is on the Sense expansion board:
//   GPIO42 = PDM CLK
//   GPIO41 = PDM DATA
//
// Protocol sent to host (over USB serial), one frame per utterance chunk:
//   'U' + uint32 LE count + int16 LE payload + uint16 LE checksum + 'E'
//   checksum = sum of all payload bytes mod 65536 (additive, little-endian)
// Sample rate: 16 kHz mono.

#include <ESP_I2S.h>
#include "esp_heap_caps.h"

static const int PIN_CLK  = 42;
static const int PIN_DATA = 41;
static const int SAMPLE_RATE = 16000;
static const int CHUNK_SAMPLE_COUNT = 48000;  // 48000 samples @ 16 kHz = 3 s of audio per frame
static const unsigned long SILENCE_TIMEOUT_MS = 1500;  // flush chunk if no samples for this long
static const unsigned long MAX_CHUNK_MS = 4000;        // hard cap so a dead stream can't hang loop()

static int16_t* g_buffer = nullptr;
static I2SClass i2s;

void setup() {
    Serial.begin(115200);
    while (!Serial && millis() < 3000) { delay(10); }

    // Prefer PSRAM for the audio buffer to keep internal SRAM free for the
    // future int8 model + inference tensors (see scope.md memory strategy).
    g_buffer = (int16_t*)heap_caps_malloc(CHUNK_SAMPLE_COUNT * sizeof(int16_t), MALLOC_CAP_SPIRAM);
    if (!g_buffer) {
        g_buffer = (int16_t*)heap_caps_malloc(CHUNK_SAMPLE_COUNT * sizeof(int16_t), MALLOC_CAP_INTERNAL);
    }
    if (!g_buffer) {
        Serial.println("Audio buffer allocation failed");
        while (true) delay(1000);
    }

    i2s.setPinsPdmRx(PIN_CLK, PIN_DATA);
    if (!i2s.begin(I2S_MODE_PDM_RX, SAMPLE_RATE, I2S_DATA_BIT_WIDTH_16BIT, I2S_SLOT_MODE_MONO)) {
        Serial.println("I2S PDM init failed");
        while (true) delay(1000);
    }

    Serial.println("PDM capture ready");
}

void loop() {
    size_t n = 0;
    unsigned long start = millis();
    unsigned long last_sample = millis();
    while (n < CHUNK_SAMPLE_COUNT) {
        int s = i2s.read();
        // Only -1 means "no data / error". 0 and any other value are valid samples
        // (digital silence is 0) -- never drop them.
        if (s == -1) {
            delay(1);
            // Flush short chunk on silence (no samples for SILENCE_TIMEOUT_MS)
            if (n > 0 && millis() - last_sample > SILENCE_TIMEOUT_MS) break;
            // Hard cap so a dead stream can't hang loop() forever
            if (millis() - start > MAX_CHUNK_MS) break;
            continue;
        }
        g_buffer[n++] = (int16_t)s;
        last_sample = millis();
    }
    if (n == 0) return;

    Serial.write('U');
    uint32_t count = (uint32_t)n;
    Serial.write((uint8_t *)&count, sizeof(count));
    Serial.write((uint8_t *)g_buffer, n * sizeof(int16_t));

    uint16_t checksum = 0;
    for (size_t i = 0; i < n * sizeof(int16_t); i++) {
        checksum = (uint16_t)(checksum + ((uint8_t *)g_buffer)[i]);
    }
    Serial.write((uint8_t *)&checksum, sizeof(checksum));
    Serial.write('E');
    Serial.flush();
    delay(5);
}
