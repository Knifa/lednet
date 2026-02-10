#pragma once

#include "palette.hpp"
#include "utils.hpp"

class Animation {
public:
  virtual ~Animation() = default;
  virtual void reset(const FrameTime &ft) {};
  virtual void update(const FrameTime &ft) = 0;
};

class SolidAnimation : public Animation {
public:
  Color color;

  void update(const FrameTime &ft) override;
};

class NotificationAnimation : public Animation {
private:
  std::int64_t finish = 0;

public:
  static constexpr int64_t DURATION = 500'000;
  static constexpr int64_t DURATION_RAMP = DURATION * 20 / 100;

  Color color;
  bool done = false;

  void reset(const FrameTime &ft) override;
  void update(const FrameTime &ft) override;
};

class PaletteAnimation : public Animation {
public:
  Palette palette = palettes::rainbow;
  int period_ms = 5000; // Time for one full scroll cycle
  int scale = 1;        // How many palette repeats across the strip
  bool reverse = false;

  void update(const FrameTime &ft) override;
};
