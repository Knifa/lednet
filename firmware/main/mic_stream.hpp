#pragma once

#include <cstdint>
#include <span>

namespace mic_stream {

void init();
void send(std::span<const int32_t> samples);

} // namespace mic_stream
