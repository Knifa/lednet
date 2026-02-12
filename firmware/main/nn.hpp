#pragma once

#include <array>

namespace nn {

constexpr int NUM_BANDS = 20;

/// One-time setup: load model, allocate interpreter.
void init();

/// Feed one frame of FFT band energies. Returns true when a drone pass is detected.
/// If prob_out is non-null, stores the raw sigmoid probability [0, 1].
bool infer(const std::array<float, NUM_BANDS> &bands, float *prob_out = nullptr);

} // namespace nn
