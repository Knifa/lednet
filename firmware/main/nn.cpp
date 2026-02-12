#include "nn.hpp"
#include "drone_model.hpp"

#include <algorithm>
#include <cstdint>

#include <esp_log.h>

#include <tensorflow/lite/micro/micro_interpreter.h>
#include <tensorflow/lite/micro/micro_mutable_op_resolver.h>
#include <tensorflow/lite/micro/system_setup.h>
#include <tensorflow/lite/schema/schema_generated.h>

constexpr auto *TAG = "nn";

static_assert(nn::NUM_BANDS == DRONE_MODEL_NUM_BANDS,
              "nn::NUM_BANDS must match the trained model");

constexpr int WINDOW = 64;
constexpr int TENSOR_ARENA_SIZE = 24 * 1024;
constexpr float THRESHOLD = 0.80f;
constexpr int COOLDOWN_FRAMES = 60;

static uint8_t tensor_arena[TENSOR_ARENA_SIZE];

static tflite::MicroInterpreter *interpreter;
static TfLiteTensor *input_tensor;
static TfLiteTensor *output_tensor;

// Sliding window ring buffer: WINDOW frames of NUM_BANDS floats each
static float band_buf[WINDOW][nn::NUM_BANDS];
static int window_pos = 0;
static bool window_full = false;

// Detection state
static bool prev_detected = false;
static int frames_since = 1000;

void nn::init() {
  const tflite::Model *model = tflite::GetModel(drone_model_data);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    ESP_LOGE(TAG, "model schema version mismatch: %lu vs %d",
             model->version(), TFLITE_SCHEMA_VERSION);
    return;
  }

  static tflite::MicroMutableOpResolver<8> resolver;
  resolver.AddConv2D();
  resolver.AddReshape();
  resolver.AddExpandDims();
  resolver.AddReduceMax();
  resolver.AddFullyConnected();
  resolver.AddLogistic();
  resolver.AddQuantize();
  resolver.AddDequantize();

  static tflite::MicroInterpreter static_interpreter(
      model, resolver, tensor_arena, TENSOR_ARENA_SIZE);
  interpreter = &static_interpreter;

  if (interpreter->AllocateTensors() != kTfLiteOk) {
    ESP_LOGE(TAG, "AllocateTensors failed");
    return;
  }

  input_tensor = interpreter->input(0);
  output_tensor = interpreter->output(0);

  ESP_LOGI(TAG, "model loaded, arena used=%zu/%d",
           interpreter->arena_used_bytes(), TENSOR_ARENA_SIZE);
}

bool nn::infer(const std::array<float, NUM_BANDS> &bands, float *prob_out) {
  if (!interpreter) return false;

  // Push frame into ring buffer
  std::copy(bands.begin(), bands.end(), band_buf[window_pos]);
  window_pos = (window_pos + 1) % WINDOW;
  if (!window_full && window_pos == 0) window_full = true;

  if (!window_full) return false;

  // Copy ring buffer to input tensor in chronological order
  for (int i = 0; i < WINDOW; i++) {
    int fi = (window_pos + i) % WINDOW;
    for (int b = 0; b < NUM_BANDS; b++) {
      input_tensor->data.f[i * NUM_BANDS + b] = band_buf[fi][b];
    }
  }

  // Run inference
  if (interpreter->Invoke() != kTfLiteOk) return false;

  // Output is float32 sigmoid probability [0, 1]
  float prob = output_tensor->data.f[0];
  if (prob_out) *prob_out = prob;

  frames_since++;

  // Detect on rising edge above threshold + cooldown
  bool detected = prob > THRESHOLD;
  bool trigger = detected && !prev_detected && frames_since >= COOLDOWN_FRAMES;
  if (trigger) {
    frames_since = 0;
  }
  prev_detected = detected;

  return trigger;
}
