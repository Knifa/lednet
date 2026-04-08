#pragma once

#include "palette.hpp"
#include "settings.hpp"
#include "utils.hpp"

namespace led {

constexpr auto LED_COUNT = settings::LED_COUNT;

struct PaletteConfig {
  Palette palette;
  int speed_ms;
  int scale;
  bool reverse;
  int phase;
};

void task_main(void *);

void queue_notification(Color c, int repeat);

void set_palette(const PaletteConfig &cfg);
PaletteConfig get_palette();

void set_pixel(int i, Color c);
void set_pixel(int i, int r, int g, int b);

void clear(int r, int g, int b);
void clear(Color c);
void clear();

} // namespace led
