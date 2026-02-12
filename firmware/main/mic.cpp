#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <span>

#include <driver/i2s_std.h>
#include <esp_dsp.h>
#include <esp_err.h>
#include <esp_log.h>
#include <esp_timer.h>
#include <freertos/FreeRTOS.h>

#include "drone_model.hpp"
#include "led.hpp"
#include "mic.hpp"
#include "nn.hpp"
#include "settings.hpp"

#ifdef ENABLE_MIC_STREAM
#include "mic_stream.hpp"
#endif

constexpr auto *TAG = "mic";

constexpr int32_t MAX_24BIT = (1 << 23) - 1;
constexpr int32_t MIN_24BIT = -(1 << 23);

constexpr auto SAMPLE_RATE = 8'000;
constexpr auto BUFFER_SIZE = 128;      // I2S read size (samples)
constexpr auto FRAME_MS = 32;         // process audio every 32ms
constexpr auto FRAME_SAMPLES = SAMPLE_RATE * FRAME_MS / 1000; // 256

// Log-spaced band edges are in drone_model.hpp (DRONE_MODEL_BAND_EDGES)

static i2s_chan_handle_t mic_handle;
static std::array<int32_t, BUFFER_SIZE> mic_buffer;

static std::array<int32_t, FRAME_SAMPLES> frame_buf;
static int frame_sample_pos = 0;

// FFT working buffer: interleaved [re, im, re, im, ...]
static std::array<int16_t, FRAME_SAMPLES * 2> fft_data;

static void init_mic();
static void read_mic();
static void process_frame(std::span<const int32_t> samples);

void mic::task_main(void *) {
  init_mic();
  ESP_ERROR_CHECK(dsps_fft2r_init_sc16(nullptr, FRAME_SAMPLES));
  nn::init();
#ifdef ENABLE_MIC_STREAM
  mic_stream::init();
#endif

  while (true) {
    read_mic();

    std::copy(mic_buffer.begin(), mic_buffer.end(),
              frame_buf.begin() + frame_sample_pos);
    frame_sample_pos += BUFFER_SIZE;

    if (frame_sample_pos >= FRAME_SAMPLES) {
      process_frame(frame_buf);
      frame_sample_pos = 0;
    }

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

static void process_frame(std::span<const int32_t> samples) {
  static int64_t last_log = 0;

  // Prepare FFT input: 24-bit samples → int16, interleaved [re, im]
  for (int i = 0; i < FRAME_SAMPLES; i++) {
    fft_data[i * 2] = static_cast<int16_t>(samples[i] >> 8);
    fft_data[i * 2 + 1] = 0;
  }

  // Integer FFT (in-place)
  dsps_fft2r_sc16(fft_data.data(), FRAME_SAMPLES);
  dsps_bit_rev_sc16(fft_data.data(), FRAME_SAMPLES);

  // Compute log-spaced band energies from FFT magnitude bins
  std::array<float, nn::NUM_BANDS> bands{};
  for (int b = 0; b < nn::NUM_BANDS; b++) {
    int sum = 0;
    for (int bin = DRONE_MODEL_BAND_EDGES[b]; bin < DRONE_MODEL_BAND_EDGES[b + 1]; bin++) {
      int re = fft_data[bin * 2];
      int im = fft_data[bin * 2 + 1];
      sum += std::abs(re) + std::abs(im); // fast magnitude approx
    }
    bands[b] = log1pf(static_cast<float>(sum));
  }

  // NN inference
  float nn_prob = 0.0f;
  if (nn::infer(bands, &nn_prob)) {
    led::queue_notification({.r = 255, .g = 255, .b = 255}, 1);
    ESP_LOGI(TAG, "DRONE (NN) prob=%.2f", nn_prob);
  }

  // Periodic debug logging
  auto now = esp_timer_get_time();
  if (now - last_log >= 1'000'000) {
    ESP_LOGI(TAG, "nn=%.2f  bands: %.0f %.0f %.0f %.0f | %.0f %.0f %.0f %.0f | "
             "%.0f %.0f %.0f %.0f | %.0f %.0f %.0f %.0f | %.0f %.0f %.0f %.0f",
             nn_prob,
             bands[0], bands[1], bands[2], bands[3],
             bands[4], bands[5], bands[6], bands[7],
             bands[8], bands[9], bands[10], bands[11],
             bands[12], bands[13], bands[14], bands[15],
             bands[16], bands[17], bands[18], bands[19]);
    last_log = now;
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
