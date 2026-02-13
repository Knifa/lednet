#include <algorithm>
#include <array>
#include <cstdint>

#include <driver/i2s_std.h>
#include <esp_err.h>
#include <esp_log.h>
#include <freertos/FreeRTOS.h>

#include "mic.hpp"
#include "settings.hpp"

#ifdef ENABLE_MIC_STREAM
#include "mic_stream.hpp"
#endif

constexpr int32_t MAX_24BIT = (1 << 23) - 1;
constexpr int32_t MIN_24BIT = -(1 << 23);

constexpr auto SAMPLE_RATE = 8'000;
constexpr auto BUFFER_SIZE = 128; // I2S read size (samples)

static i2s_chan_handle_t mic_handle;
static std::array<int32_t, BUFFER_SIZE> mic_buffer;

static void init_mic();
static void read_mic();

void mic::task_main(void *) {
  init_mic();
#ifdef ENABLE_MIC_STREAM
  mic_stream::init();
#endif

  while (true) {
    read_mic();

#ifdef ENABLE_MIC_STREAM
    mic_stream::send(mic_buffer);
#endif
  }
}

static void read_mic() {
  ESP_ERROR_CHECK(
      i2s_channel_read(mic_handle, mic_buffer.data(), sizeof(mic_buffer),
                       nullptr, portMAX_DELAY));

  for (auto &s : mic_buffer) {
    s = std::clamp((s >> 8) * settings::MIC_GAIN, MIN_24BIT, MAX_24BIT);
  }
}

static void init_mic() {
  i2s_chan_config_t chan_cfg = I2S_CHANNEL_DEFAULT_CONFIG(I2S_NUM_0, I2S_ROLE_MASTER);
  i2s_new_channel(&chan_cfg, NULL, &mic_handle);

  i2s_std_slot_config_t slot_cfg =
      I2S_STD_PHILIPS_SLOT_DEFAULT_CONFIG(I2S_DATA_BIT_WIDTH_32BIT, I2S_SLOT_MODE_MONO);
  slot_cfg.slot_mask = I2S_STD_SLOT_LEFT;

  i2s_std_config_t std_cfg = {
      .clk_cfg = I2S_STD_CLK_DEFAULT_CONFIG(SAMPLE_RATE),
      .slot_cfg = slot_cfg,
      .gpio_cfg =
          {
              .mclk = I2S_GPIO_UNUSED,
              .bclk = settings::MIC_I2S_SCK_PIN,
              .ws = settings::MIC_I2S_WS_PIN,
              .dout = I2S_GPIO_UNUSED,
              .din = settings::MIC_I2S_SD_PIN,
              .invert_flags =
                  {
                      .mclk_inv = false,
                      .bclk_inv = false,
                      .ws_inv = false,
                  },
          },
  };
  i2s_channel_init_std_mode(mic_handle, &std_cfg);

  i2s_channel_enable(mic_handle);
}
