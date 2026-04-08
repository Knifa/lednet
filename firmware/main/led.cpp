#include <algorithm>
#include <array>
#include <cstdint>
#include <mutex>
#include <optional>
#include <ranges>

#include <freertos/FreeRTOS.h>
#include <freertos/task.h>

#include <esp_err.h>
#include <esp_log.h>
#include <esp_timer.h>
#include <led_strip.h>

#include "animation.hpp"
#include "led.hpp"
#include "palette.hpp"
#include "settings.hpp"
#include "utils.hpp"

constexpr auto *TAG = "led";

constexpr auto LED_TICKRATE = pdMS_TO_TICKS(1000 / settings::LED_HZ);

constexpr std::uint8_t LED_GAMMA_LUT[256] = {
    0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
    0,   0,   1,   1,   1,   1,   1,   1,   1,   1,   2,   2,   2,   2,   2,   3,   3,   3,   3,
    3,   4,   4,   4,   4,   5,   5,   5,   5,   6,   6,   6,   7,   7,   7,   8,   8,   8,   9,
    9,   9,   10,  10,  10,  11,  11,  12,  12,  13,  13,  13,  14,  14,  15,  15,  16,  16,  17,
    17,  18,  18,  19,  19,  20,  21,  21,  22,  22,  23,  23,  24,  25,  25,  26,  27,  27,  28,
    29,  29,  30,  31,  31,  32,  33,  33,  34,  35,  36,  36,  37,  38,  39,  40,  40,  41,  42,
    43,  44,  45,  45,  46,  47,  48,  49,  50,  51,  52,  53,  54,  55,  55,  56,  57,  58,  59,
    60,  61,  62,  63,  65,  66,  67,  68,  69,  70,  71,  72,  73,  74,  75,  77,  78,  79,  80,
    81,  82,  84,  85,  86,  87,  88,  90,  91,  92,  93,  95,  96,  97,  99,  100, 101, 103, 104,
    105, 107, 108, 109, 111, 112, 114, 115, 117, 118, 119, 121, 122, 124, 125, 127, 128, 130, 131,
    133, 135, 136, 138, 139, 141, 142, 144, 146, 147, 149, 151, 152, 154, 156, 157, 159, 161, 162,
    164, 166, 168, 169, 171, 173, 175, 176, 178, 180, 182, 184, 186, 187, 189, 191, 193, 195, 197,
    199, 201, 203, 205, 207, 209, 211, 213, 215, 217, 219, 221, 223, 225, 227, 229, 231, 233, 235,
    237, 239, 241, 244, 246, 248, 250, 252, 255};

static std::array<std::uint8_t, 256> led_output_lut;

static void init_output_lut() {
  float max_current = led::LED_COUNT * settings::POWER_MA_PER_LED;
  float scale = std::min(1.0f, settings::POWER_PSU_MAX_MA / max_current);

  ESP_LOGI(TAG, "Current limit: max=%.0fmA, budget=%.0fmA, scale=%.2f", max_current,
           settings::POWER_PSU_MAX_MA, scale);

  for (int i = 0; i < 256; i++) {
    led_output_lut[i] = static_cast<std::uint8_t>(LED_GAMMA_LUT[i] * scale);
  }
}

static std::array<Color, led::LED_COUNT> pixels;

static led_strip_handle_t init_led_strip(void);

static PaletteAnimation animation_palette;
static NotificationAnimation animation_notification;
struct NotificationData {
  Color color;
  int repeat;
};

static std::optional<NotificationData> pending_notification;
static std::optional<led::PaletteConfig> pending_palette;
static std::mutex notification_mutex;

enum class LedState { ANIMATING, FADE_OUT, NOTIFYING, FADE_IN };

constexpr int64_t FADE_DURATION = 200'000; // 200ms
static int master_brightness = 255;

void led::task_main(void *) {
  ESP_LOGI(TAG, "Starting LED task");

  init_output_lut();
  auto strip = init_led_strip();
  auto last_wake = xTaskGetTickCount();

  FrameTime frame_time;
  auto tick_start = esp_timer_get_time();
  auto tick_last = tick_start;

  Animation &current_animation = animation_palette;
  current_animation.reset(frame_time);

  LedState state = LedState::ANIMATING;
  NotificationData current_notification;
  int64_t fade_start = 0;

  while (1) {
    auto tick_now = esp_timer_get_time();
    frame_time.t = tick_now - tick_start;
    frame_time.dt = tick_now - tick_last;
    tick_last = tick_now;

    switch (state) {
    case LedState::ANIMATING: {
      current_animation.update(frame_time);
      master_brightness = 255;

      std::lock_guard lock(notification_mutex);
      if (pending_palette) {
        animation_palette.palette = pending_palette->palette;
        animation_palette.period_ms = pending_palette->speed_ms;
        animation_palette.scale = pending_palette->scale;
        animation_palette.reverse = pending_palette->reverse;
        animation_palette.phase = pending_palette->phase;
        pending_palette.reset();
      }
      if (pending_notification) {
        current_notification = *pending_notification;
        pending_notification.reset();
        animation_notification.color = current_notification.color;
        state = LedState::FADE_OUT;
        fade_start = frame_time.t;
      }
      break;
    }

    case LedState::FADE_OUT: {
      current_animation.update(frame_time);
      int elapsed = frame_time.t - fade_start;
      if (elapsed >= FADE_DURATION) {
        master_brightness = 0;
        animation_notification.reset(frame_time);
        state = LedState::NOTIFYING;
      } else {
        master_brightness = 255 - elapsed * 255 / FADE_DURATION;
      }
      break;
    }

    case LedState::NOTIFYING: {
      master_brightness = 255;
      animation_notification.update(frame_time);
      if (animation_notification.done) {
        current_notification.repeat--;
        if (current_notification.repeat <= 0) {
          state = LedState::FADE_IN;
          fade_start = frame_time.t;
        } else {
          animation_notification.reset(frame_time);
        }
      }
      break;
    }

    case LedState::FADE_IN: {
      current_animation.update(frame_time);
      int elapsed = frame_time.t - fade_start;
      if (elapsed >= FADE_DURATION) {
        master_brightness = 255;
        state = LedState::ANIMATING;
      } else {
        master_brightness = elapsed * 255 / FADE_DURATION;
      }
      break;
    }
    }

    for (auto [i, p] : std::views::enumerate(pixels)) {
      auto r = led_output_lut[p.r * master_brightness / 255];
      auto g = led_output_lut[p.g * master_brightness / 255];
      auto b = led_output_lut[p.b * master_brightness / 255];
      ESP_ERROR_CHECK(led_strip_set_pixel(strip, i, r, g, b));
    }
    ESP_ERROR_CHECK(led_strip_refresh(strip));

    xTaskDelayUntil(&last_wake, LED_TICKRATE);
  }
}

static led_strip_handle_t init_led_strip(void) {
  led_strip_config_t strip_config = {.strip_gpio_num = settings::LED_PIN,
                                     .max_leds = led::LED_COUNT,
                                     .led_model = LED_MODEL_WS2812,
                                     .color_component_format = LED_STRIP_COLOR_COMPONENT_FMT_GRB,
                                     .flags = {
                                         .invert_out = false,
                                     }};

  led_strip_rmt_config_t rmt_config = {.clk_src = RMT_CLK_SRC_DEFAULT,
                                       .resolution_hz = 10 * 1000 * 1000,
                                       .mem_block_symbols = 0,
                                       .flags = {
                                           .with_dma = false,
                                       }};

  led_strip_handle_t strip = nullptr;
  ESP_ERROR_CHECK(led_strip_new_rmt_device(&strip_config, &rmt_config, &strip));
  ESP_ERROR_CHECK(led_strip_clear(strip));

  return strip;
}

void led::queue_notification(Color c, int repeat) {
  std::lock_guard lock(notification_mutex);
  pending_notification = {.color = c, .repeat = repeat};
}

void led::set_palette(const PaletteConfig &cfg) {
  std::lock_guard lock(notification_mutex);
  pending_palette = cfg;
}

led::PaletteConfig led::get_palette() {
  std::lock_guard lock(notification_mutex);
  return {
      .palette = animation_palette.palette,
      .speed_ms = animation_palette.period_ms,
      .scale = animation_palette.scale,
      .reverse = animation_palette.reverse,
      .phase = animation_palette.phase,
  };
}

void led::set_pixel(int i, int r, int g, int b) {
  if (i < 0 || i >= LED_COUNT)
    return;

  pixels[i] = {(uint8_t)r, (uint8_t)g, (uint8_t)b};
}

void led::set_pixel(int i, Color c) { led::set_pixel(i, c.r, c.g, c.b); }

void led::clear(int r, int g, int b) {
  for (size_t i = 0; i < pixels.size(); i++) {
    led::set_pixel(i, r, g, b);
  }
}

void led::clear(Color c) { led::clear(c.r, c.g, c.b); }

void led::clear() { led::clear(0, 0, 0); }
