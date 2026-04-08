#pragma once

#include <algorithm>
#include <cstdint>

struct Color {
  std::uint8_t r = 0, g = 0, b = 0;
};

struct FrameTime {
  std::int64_t t;
  std::int64_t dt;
};

// HSV to RGB (all values 0-255)
// H: hue (0-255 maps to 0-360 degrees)
// S: saturation (0=gray, 255=full color)
// V: value/brightness (0=black, 255=full)
inline Color hsv_to_rgb(std::uint8_t h, std::uint8_t s, std::uint8_t v) {
  if (s == 0) {
    return {v, v, v};
  }

  int region = h / 43;
  int remainder = (h - (region * 43)) * 6;

  int p = (v * (255 - s)) / 255;
  int q = (v * (255 - ((s * remainder) / 255))) / 255;
  int t = (v * (255 - ((s * (255 - remainder)) / 255))) / 255;

  switch (region) {
  case 0:
    return {(std::uint8_t)v, (std::uint8_t)t, (std::uint8_t)p};
  case 1:
    return {(std::uint8_t)q, (std::uint8_t)v, (std::uint8_t)p};
  case 2:
    return {(std::uint8_t)p, (std::uint8_t)v, (std::uint8_t)t};
  case 3:
    return {(std::uint8_t)p, (std::uint8_t)q, (std::uint8_t)v};
  case 4:
    return {(std::uint8_t)t, (std::uint8_t)p, (std::uint8_t)v};
  default:
    return {(std::uint8_t)v, (std::uint8_t)p, (std::uint8_t)q};
  }
}

// HSL to RGB (all values 0-255)
// H: hue (0-255 maps to 0-360 degrees)
// S: saturation (0=gray, 255=full color)
// L: lightness (0=black, 128=pure color, 255=white)
inline Color hsl_to_rgb(std::uint8_t h, std::uint8_t s, std::uint8_t l) {
  if (s == 0) {
    return {l, l, l};
  }

  auto hue_to_rgb = [](int p, int q, int t) -> std::uint8_t {
    if (t < 0)
      t += 256;
    if (t > 255)
      t -= 256;
    if (t < 43)
      return (p + ((q - p) * t * 6) / 256);
    if (t < 128)
      return q;
    if (t < 170)
      return (p + ((q - p) * (170 - t) * 6) / 256);
    return p;
  };

  int q = (l < 128) ? (l * (255 + s)) / 255 : l + s - (l * s) / 255;
  int p = 2 * l - q;

  return {hue_to_rgb(p, q, h + 85), hue_to_rgb(p, q, h), hue_to_rgb(p, q, h - 85)};
}

struct HsvColor {
  std::uint8_t h, s, v;
};

// RGB to HSV (all values 0-255, inverse of hsv_to_rgb)
inline constexpr HsvColor rgb_to_hsv(Color c) {
  int r = c.r, g = c.g, b = c.b;
  int max_c = std::max({r, g, b});
  int min_c = std::min({r, g, b});
  int delta = max_c - min_c;

  std::uint8_t v = max_c;

  if (max_c == 0) {
    return {0, 0, 0};
  }

  std::uint8_t s = (delta * 255) / max_c;

  if (delta == 0) {
    return {0, s, v};
  }

  int h;
  if (max_c == r) {
    h = (43 * (g - b)) / delta;
  } else if (max_c == g) {
    h = 85 + (43 * (b - r)) / delta;
  } else {
    h = 171 + (43 * (r - g)) / delta;
  }

  if (h < 0)
    h += 256;

  return {(std::uint8_t)h, s, v};
}

// Blend two RGB colors by interpolating in HSV space.
// t=0 returns a, t=255 returns b. Hue interpolates via shortest arc.
inline constexpr Color lerp_color_hsv(Color a, Color b, std::uint8_t t) {
  auto ha = rgb_to_hsv(a);
  auto hb = rgb_to_hsv(b);

  // When a color is black or unsaturated, its hue is meaningless —
  // use the other color's hue to avoid phantom color shifts.
  if (ha.v == 0 || ha.s == 0)
    ha.h = hb.h;
  if (hb.v == 0 || hb.s == 0)
    hb.h = ha.h;

  int s = (ha.s * (255 - t) + hb.s * t) / 255;
  int v = (ha.v * (255 - t) + hb.v * t) / 255;

  // Shortest path around the hue wheel
  int diff = (int)hb.h - (int)ha.h;
  if (diff > 128)
    diff -= 256;
  if (diff < -128)
    diff += 256;

  int h = (int)ha.h + (diff * t) / 255;
  if (h < 0)
    h += 256;
  if (h >= 256)
    h -= 256;

  return hsv_to_rgb(h, s, v);
}
