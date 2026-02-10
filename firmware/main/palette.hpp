#pragma once

#include "utils.hpp"

#include <array>
#include <cstdint>

inline constexpr std::size_t PALETTE_MAX_STOPS = 8;
inline constexpr int PALETTE_RANGE = 65536;

class Palette {
public:
  struct Stop {
    std::uint16_t pos;
    Color color;
  };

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

    return lerp_color_hsv(stops[lo].color, stops[hi].color, t);
  }

  std::array<Stop, PALETTE_MAX_STOPS> stops{};
  int size = 0;
};

namespace palettes {

// Classic rainbow: red -> yellow -> green -> cyan -> blue -> magenta
inline constexpr Palette rainbow = {{
    {0, {255, 0, 0}},
    {10922, {255, 255, 0}},
    {21845, {0, 255, 0}},
    {32768, {0, 255, 255}},
    {43690, {0, 0, 255}},
    {54613, {255, 0, 255}},
}};

// Sunset: deep blue -> purple -> magenta -> orange -> yellow
inline constexpr Palette sunset = {{
    {0, {10, 10, 60}},
    {16384, {80, 20, 120}},
    {32768, {200, 30, 80}},
    {49152, {255, 120, 10}},
    {60000, {255, 220, 50}},
}};

// Ocean: dark blue -> teal -> cyan -> white foam
inline constexpr Palette ocean = {{
    {0, {0, 5, 40}},
    {21845, {0, 40, 120}},
    {43690, {0, 150, 180}},
    {58000, {180, 230, 255}},
}};

// Lava: black -> dark red -> orange -> bright yellow
inline constexpr Palette lava = {{
    {0, {0, 0, 0}},
    {21845, {120, 0, 0}},
    {43690, {255, 80, 0}},
    {58000, {255, 255, 40}},
}};

// Forest: dark green -> emerald -> lime -> golden
inline constexpr Palette forest = {{
    {0, {0, 30, 0}},
    {16384, {0, 100, 20}},
    {32768, {20, 180, 40}},
    {49152, {100, 220, 50}},
    {60000, {200, 180, 30}},
}};

// Aurora: deep purple -> teal -> green -> pink
inline constexpr Palette aurora = {{
    {0, {0, 0, 0}},
    {16384, {0, 80, 120}},
    {32768, {0, 200, 80}},
    {42152, {100, 255, 100}},
    {50000, {180, 50, 120}},
}};

} // namespace palettes
