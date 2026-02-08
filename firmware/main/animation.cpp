#include "animation.hpp"
#include "led.hpp"
#include "utils.hpp"

#include <cmath>

// Sine LUT: 256 entries, values 0-255 (representing 0.0-1.0)
// sin(i * 2pi / 256) mapped from [-1,1] to [0,255]
constexpr std::uint8_t SINE_LUT[256] = {
    128, 131, 134, 137, 140, 143, 146, 149, 152, 155, 158, 162, 165, 167, 170, 173, 176, 179, 182,
    185, 188, 190, 193, 196, 198, 201, 203, 206, 208, 211, 213, 215, 218, 220, 222, 224, 226, 228,
    230, 232, 234, 235, 237, 239, 240, 241, 243, 244, 245, 246, 248, 249, 250, 250, 251, 252, 253,
    253, 254, 254, 254, 255, 255, 255, 255, 255, 255, 255, 254, 254, 254, 253, 253, 252, 251, 250,
    250, 249, 248, 246, 245, 244, 243, 241, 240, 239, 237, 235, 234, 232, 230, 228, 226, 224, 222,
    220, 218, 215, 213, 211, 208, 206, 203, 201, 198, 196, 193, 190, 188, 185, 182, 179, 176, 173,
    170, 167, 165, 162, 158, 155, 152, 149, 146, 143, 140, 137, 134, 131, 128, 124, 121, 118, 115,
    112, 109, 106, 103, 100, 97,  93,  90,  88,  85,  82,  79,  76,  73,  70,  67,  65,  62,  59,
    57,  54,  52,  49,  47,  44,  42,  40,  37,  35,  33,  31,  29,  27,  25,  23,  21,  20,  18,
    16,  15,  14,  12,  11,  10,  9,   7,   6,   5,   5,   4,   3,   2,   2,   1,   1,   1,   0,
    0,   0,   0,   0,   0,   0,   1,   1,   1,   2,   2,   3,   4,   5,   5,   6,   7,   9,   10,
    11,  12,  14,  15,  16,  18,  20,  21,  23,  25,  27,  29,  31,  33,  35,  37,  40,  42,  44,
    47,  49,  52,  54,  57,  59,  62,  65,  67,  70,  73,  76,  79,  82,  85,  88,  90,  93,  97,
    100, 103, 106, 109, 112, 115, 118, 121, 124};

void SolidAnimation::update(const FrameTime &ft) { led::clear(this->color); };

void NotificationAnimation::reset(const FrameTime &ft) {
  this->done = false;
  this->finish = ft.t + NotificationAnimation::DURATION;
}

void NotificationAnimation::update(const FrameTime &ft) {
  if (ft.t >= this->finish) {
    this->done = true;
    return;
  }

  int64_t remaining = this->finish - ft.t;
  float brightness = (float)remaining / NotificationAnimation::DURATION;

  led::clear((int)(color.r * brightness), (int)(color.g * brightness), (int)(color.b * brightness));
}

void WaveAnimation::update(const FrameTime &ft) {
  int period_us = 1'000'000 / speed;

  int time_phase = ((ft.t % period_us) * 256) / period_us;

  for (int i = 0; i < led::LED_COUNT; i++) {
    int pos_phase = (i * 256) / led::LED_COUNT;
    std::uint8_t phase = (time_phase + (!reverse ? -pos_phase : pos_phase)) % 256;

    int brightness = SINE_LUT[phase];

    led::set_pixel(i, (color.r * brightness) / 256, (color.g * brightness) / 256,
                   (color.b * brightness) / 256);
  }
}

void RainbowAnimation::update(const FrameTime &ft) {
  int64_t period_us = period_ms * 1000;

  // Time offset: 0-255 over one rotation
  int time_offset = ((ft.t % period_us) * 256) / period_us;

  for (int i = 0; i < led::LED_COUNT; i++) {
    // Hue varies across strip + time offset
    std::uint8_t hue = ((i * 256) / led::LED_COUNT + time_offset) & 0xFF;

    led::set_pixel(i, hsv_to_rgb(hue, saturation, value));
  }
}
