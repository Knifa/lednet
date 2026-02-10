#pragma once

#include <soc/gpio_num.h>

#define WIFI_SSID "LEDnet"
#define WIFI_PASSWORD "lednet1234"

namespace settings {

constexpr auto LED_PIN = GPIO_NUM_3;
constexpr int LED_COUNT = 248;
constexpr int LED_HZ = 50;

// Brightness will be scaled to keep power usage under the PSU's maximum.
constexpr float POWER_MA_PER_LED = 20.0f;
constexpr float POWER_PSU_MAX_MA = 1000.0f;

constexpr auto MIC_I2S_SD_PIN = GPIO_NUM_10;
constexpr auto MIC_I2S_SCK_PIN = GPIO_NUM_7;
constexpr auto MIC_I2S_WS_PIN = GPIO_NUM_5;
constexpr auto MIC_GAIN = 10;

} // namespace settings
