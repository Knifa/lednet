#pragma once

#include <soc/gpio_num.h>

#define WIFI_SSID "Bean Systems (IoT)"
#define WIFI_PASSWORD "beansRusIoT"

namespace settings {

constexpr auto LED_PIN = GPIO_NUM_3;
constexpr int LED_COUNT = 242;
constexpr int LED_HZ = 30;

// Brightness will be scaled to keep power usage under the PSU's maximum.
constexpr float POWER_MA_PER_LED = 35.0f;
constexpr float POWER_PSU_MAX_MA = 2500.0f;

// I2S Microphone Configuration
constexpr auto MIC_I2S_SD_PIN = GPIO_NUM_10;
constexpr auto MIC_I2S_SCK_PIN = GPIO_NUM_5;
constexpr auto MIC_I2S_WS_PIN = GPIO_NUM_7;

} // namespace settings
