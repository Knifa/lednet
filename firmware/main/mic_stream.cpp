#include <array>
#include <cstdint>
#include <optional>
#include <span>

#include <esp_log.h>
#include <lwip/sockets.h>

#include "mic_stream.hpp"

constexpr auto *TAG = "mic_stream";
constexpr uint16_t PORT = 7778;

// 1460 bytes is typical MTU payload for UDP over WiFi (1500 - 20 IP - 8 UDP - 12 WiFi overhead)
// Floor to whole number of int32_t samples
constexpr size_t MAX_PACKET_BYTES = 1460;
constexpr size_t MAX_PACKET_SAMPLES = MAX_PACKET_BYTES / sizeof(int32_t); // 365

static int sock = -1;
static std::optional<sockaddr_in> active_client;
static std::array<int32_t, MAX_PACKET_SAMPLES> send_buf;
static size_t send_buf_pos = 0;

void mic_stream::init() {
  sock = socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
  if (sock < 0) {
    ESP_LOGE(TAG, "failed to create socket");
    return;
  }

  // Non-blocking so we can poll for knocks without stalling the mic loop
  int flags = fcntl(sock, F_GETFL, 0);
  fcntl(sock, F_SETFL, flags | O_NONBLOCK);

  sockaddr_in bind_addr{};
  bind_addr.sin_family = AF_INET;
  bind_addr.sin_port = htons(PORT);
  bind_addr.sin_addr.s_addr = INADDR_ANY;

  if (bind(sock, reinterpret_cast<sockaddr *>(&bind_addr), sizeof(bind_addr)) < 0) {
    ESP_LOGE(TAG, "failed to bind socket");
    close(sock);
    sock = -1;
    return;
  }

  ESP_LOGI(TAG, "listening for knocks on port %d", PORT);
}

void mic_stream::send(std::span<const int32_t> samples) {
  if (sock < 0)
    return;

  // Check for incoming knock (non-blocking)
  sockaddr_in sender{};
  socklen_t sender_len = sizeof(sender);
  char buf[1];
  auto n = recvfrom(sock, buf, sizeof(buf), 0,
                    reinterpret_cast<sockaddr *>(&sender), &sender_len);
  if (n >= 0) {
    active_client = sender;
    ESP_LOGI(TAG, "client connected from %s:%d",
             inet_ntoa(sender.sin_addr), ntohs(sender.sin_port));
  }

  if (!active_client)
    return;

  // Buffer 24-bit samples as int32_t, send MTU-sized packets
  for (auto s : samples) {
    send_buf[send_buf_pos++] = s;
    if (send_buf_pos >= MAX_PACKET_SAMPLES) {
      sendto(sock, send_buf.data(), send_buf_pos * sizeof(int32_t), 0,
             reinterpret_cast<sockaddr *>(&*active_client), sizeof(*active_client));
      send_buf_pos = 0;
    }
  }
}
