#include "animation.hpp"
#include "led.hpp"
#include "utils.hpp"

#include <cmath>

void NotificationAnimation::reset(const FrameTime &ft) {
  this->done = false;
  this->finish = ft.t + NotificationAnimation::DURATION;
}

void NotificationAnimation::update(const FrameTime &ft) {
  if (ft.t >= this->finish) {
    this->done = true;
    return;
  }

  int remaining = this->finish - ft.t;
  int elapsed = DURATION - remaining;

  int brightness;
  if (elapsed < DURATION_RAMP) {
    brightness = elapsed * 255 / DURATION_RAMP;
  } else {
    brightness = remaining * 255 / (DURATION - DURATION_RAMP);
  }

  led::clear((color.r * brightness) / 255, (color.g * brightness) / 255,
             (color.b * brightness) / 255);
}

void PaletteAnimation::update(const FrameTime &ft) {
  if (palette.size == 1) {
    led::clear(palette.stops[0].color);
    return;
  }

  int64_t period_us = period_ms * 1000;

  // Time offset scrolls through one full palette range per period
  int time_offset = ((ft.t % period_us) * PALETTE_RANGE) / period_us;
  if (reverse)
    time_offset = PALETTE_RANGE - time_offset;

  for (int i = 0; i < led::LED_COUNT; i++) {
    int pos = (i * PALETTE_RANGE * scale) / led::LED_COUNT + time_offset;
    led::set_pixel(i, palette.sample(pos));
  }
}
