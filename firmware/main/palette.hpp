#pragma once

#include "utils.hpp"

#include <array>
#include <cstdint>

inline constexpr std::size_t PALETTE_MAX_STOPS = 16;
inline constexpr int PALETTE_RANGE = 65536;

class Palette {
public:
  struct Stop {
    std::uint16_t pos;
    Color color;
    std::uint8_t blend = 255; // 0=hard step, 255=fully smooth
  };

  constexpr Palette() = default;

  // Construct from a brace-enclosed list of stops (sorted automatically by pos).
  template <std::size_t N>
    requires(N >= 1 && N <= PALETTE_MAX_STOPS)
  constexpr Palette(const Stop (&list)[N]) : size(N) {
    for (int i = 0; i < (int)N; ++i)
      stops[i] = list[i];
    // Insertion sort by position
    for (int i = 1; i < (int)N; ++i) {
      auto key = stops[i];
      int j = i - 1;
      while (j >= 0 && stops[j].pos > key.pos) {
        stops[j + 1] = stops[j];
        --j;
      }
      stops[j + 1] = key;
    }
  }

  // Sample the palette, interpolating between stops in HSV.
  // Always wraps at PALETTE_RANGE (65536).
  constexpr Color sample(int pos) const {
    // Wrap into [0, PALETTE_RANGE)
    pos = ((pos % PALETTE_RANGE) + PALETTE_RANGE) % PALETTE_RANGE;

    if (size == 1)
      return stops[0].color;

    // Find the two stops surrounding pos (with wrap-around)
    int hi = 0;
    while (hi < size && stops[hi].pos <= pos)
      ++hi;

    int lo;
    if (hi == 0) {
      lo = size - 1;
    } else if (hi >= size) {
      lo = size - 1;
      hi = 0;
    } else {
      lo = hi - 1;
    }

    // Distance between the two stops (accounting for wrap)
    int lo_pos = stops[lo].pos;
    int hi_pos = stops[hi].pos;
    int dist = hi_pos - lo_pos;
    if (dist <= 0)
      dist += PALETTE_RANGE;

    // How far pos is from lo (accounting for wrap)
    int offset = pos - lo_pos;
    if (offset < 0)
      offset += PALETTE_RANGE;

    int t = (offset * 255) / dist;

    int blend = stops[lo].blend;
    if (blend == 0)
      return stops[lo].color;
    if (blend < 255) {
      int threshold = 255 - blend;
      if (t <= threshold)
        return stops[lo].color;
      t = (t - threshold) * 255 / blend;
    }

    return lerp_color_hsv(stops[lo].color, stops[hi].color, t);
  }

  std::array<Stop, PALETTE_MAX_STOPS> stops{};
  int size = 0;
};

namespace palettes {

inline constexpr Palette rainbow = {{
    {0, {255, 0, 0}},
    {10922, {255, 255, 0}},
    {21845, {0, 255, 0}},
    {32768, {0, 255, 255}},
    {43690, {0, 0, 255}},
    {54613, {255, 0, 255}},
}};

} // namespace palettes
