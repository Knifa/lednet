#pragma once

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
  static constexpr int64_t DURATION = 1'000'000;

  Color color;
  bool done = false;

  void reset(const FrameTime &ft) override;
  void update(const FrameTime &ft) override;
};

class WaveAnimation : public Animation {
public:
  Color color;
  float speed = 1.0f; // Waves per second
  bool reverse = false;

  void update(const FrameTime &ft) override;
};

class RainbowAnimation : public Animation {
public:
  int period_ms = 5000; // Time for one full rotation
  int saturation = 255;
  int value = 255;

  void update(const FrameTime &ft) override;
};
