#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <numeric>

#include <driver/i2s_std.h>
#include <esp_dsp.h>
#include <esp_err.h>
#include <esp_timer.h>
#include <freertos/FreeRTOS.h>
#include <sys/types.h>

#include "mic.hpp"
#include "settings.hpp"

constexpr auto *TAG = "mic";

constexpr int32_t MAX_24BIT = (1 << 23) - 1;
constexpr int32_t MIN_24BIT = -(1 << 23);

constexpr auto SAMPLE_RATE = 8'000;
constexpr auto BUFFER_SIZE = 64;
constexpr auto FFT_SIZE = BUFFER_SIZE;
constexpr auto FFT_BINS = FFT_SIZE / 2;

constexpr auto HZ_PER_BIN = SAMPLE_RATE / FFT_SIZE;
constexpr auto US_PER_BUFFER = BUFFER_SIZE * 1'000'000 / SAMPLE_RATE;

constexpr auto GAIN = 50;

static i2s_chan_handle_t mic_handle;
static std::array<int32_t, BUFFER_SIZE> mic_buffer;

static std::array<int16_t, FFT_SIZE * 2> fft_data;
static std::array<int, FFT_SIZE / 2> fft_bins_smoothed;

static int mean_abs_smoothed = 0;

static void init_mic();
static void read_mic();

void mic::task_main(void *) {
  ESP_ERROR_CHECK(dsps_fft2r_init_sc16(nullptr, FFT_SIZE));
  init_mic();

  int frame_counter = 0;

  while (1) {
    read_mic();

    int mean_abs =
        std::accumulate(mic_buffer.begin(), mic_buffer.end(), 0LL,
                        [](long long acc, int32_t sample) { return acc + std::abs(sample); }) /
        mic_buffer.size();
    mean_abs_smoothed = (mean_abs_smoothed * 90 + mean_abs * 10) / 100;

    for (auto i = 0; i < FFT_BINS; i++) {
      int real = fft_data[i * 2];
      int imag = fft_data[i * 2 + 1];
      int magnitude_sq = real * real + imag * imag;
      int magnitude = sqrtf(magnitude_sq);
      fft_bins_smoothed[i] = (fft_bins_smoothed[i] * 90 + magnitude * 10) / 100;
    }

    // int fft_bins_max = *std::max_element(fft_bins_smoothed.begin() + 5, fft_bins_smoothed.end());
    int fft_bins_max = 1000;

    if (frame_counter++ % 5 == 0) {
      printf("\033[H");

      printf("mean abs: %8d\n", (int) (mean_abs_smoothed * 100 / MAX_24BIT));
      printf("bin max : %8d\n", fft_bins_max);

      const int height = 10;
      const int bins_to_show = FFT_BINS;

      // Draw spectrum from top to bottom (higher magnitude at top)
      for (int row = 0; row < height; row++) {
        int threshold = (fft_bins_max / height) * (height - row); // Auto-scale to max

        for (int bin = 4; bin < bins_to_show && bin < FFT_BINS; bin++) {
          int magnitude = fft_bins_smoothed[bin];

          if (magnitude > threshold) {
            printf("#");
          } else if (magnitude > threshold / 2) {
            printf(".");
          } else {
            printf(" ");
          }
        }
        printf("\n");
      }
    }
  }
}

static void read_mic() {
  ESP_ERROR_CHECK(
      i2s_channel_read(mic_handle, mic_buffer.data(), sizeof(mic_buffer), nullptr, portMAX_DELAY));

  for (int i = 0; i < mic_buffer.size(); i++) {
    mic_buffer[i] = mic_buffer[i] >> 8;
    mic_buffer[i] *= GAIN;
    mic_buffer[i] = std::clamp(mic_buffer[i], MIN_24BIT, MAX_24BIT);
  }

  for (int i = 0; i < FFT_SIZE; i++) {
    fft_data[i * 2] = static_cast<int16_t>(mic_buffer[i] >> 8);
    fft_data[i * 2 + 1] = 0;
  }

  dsps_fft2r_sc16(fft_data.data(), FFT_SIZE);
  dsps_bit_rev_sc16(fft_data.data(), FFT_SIZE);
  dsps_cplx2reC_sc16(fft_data.data(), FFT_SIZE);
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
