#include <array>
#include <string>

#include <freertos/FreeRTOS.h>
#include <freertos/task.h>

#include <esp_log.h>
#include <esp_mac.h>
#include <esp_timer.h>
#include <esp_wifi.h>
#include <esp_wifi_types.h>
#include <esp_wifi_types_generic.h>
#include <nvs_flash.h>

#include <lwip/icmp.h>
#include <lwip/ip.h>
#include <lwip/raw.h>

#include "led.hpp"
#include "settings.hpp"
#include "web.hpp"

#ifdef ENABLE_MIC
#include "mic.hpp"
#endif

static void wifi_event_handler(void *arg, esp_event_base_t event_base, std::int32_t event_id,
                               void *event_data) {
  if (event_base == WIFI_EVENT) {
    switch (event_id) {
    case WIFI_EVENT_STA_DISCONNECTED:
      led::queue_notification({.r = 255, .g = 0, .b = 0}, 1);
      esp_wifi_connect();
      break;
    case WIFI_EVENT_STA_CONNECTED:
      led::queue_notification({.r = 255, .g = 255, .b = 0}, 1);
      break;
    }
  } else if (event_base == IP_EVENT) {
    if (event_id == IP_EVENT_STA_GOT_IP) {
      led::queue_notification({.r = 0, .g = 255, .b = 0}, 3);
    }
  }
}

extern "C" void app_main() {
  esp_err_t ret;

  ret = nvs_flash_init();
  if (ret == ESP_ERR_NVS_NO_FREE_PAGES || ret == ESP_ERR_NVS_NEW_VERSION_FOUND) {
    ESP_ERROR_CHECK(nvs_flash_erase());
    ESP_ERROR_CHECK(nvs_flash_init());
  }

  ESP_ERROR_CHECK(esp_netif_init());
  ESP_ERROR_CHECK(esp_event_loop_create_default());

  ESP_ERROR_CHECK(esp_event_handler_instance_register(WIFI_EVENT, ESP_EVENT_ANY_ID,
                                                      &wifi_event_handler, NULL, NULL));

  ESP_ERROR_CHECK(esp_event_handler_instance_register(IP_EVENT, IP_EVENT_STA_GOT_IP,
                                                      &wifi_event_handler, NULL, NULL));

  auto *sta_netif = esp_netif_create_default_wifi_sta();

  std::array<uint8_t, 6> mac{};
  esp_read_mac(mac.data(), ESP_MAC_WIFI_STA);
  constexpr auto hex = "0123456789abcdef";
  std::string hostname = "lednet-";
  for (auto b : mac) {
    hostname += hex[b >> 4];
    hostname += hex[b & 0xf];
  }
  esp_netif_set_hostname(sta_netif, hostname.c_str());

  wifi_init_config_t wifi_cfg = WIFI_INIT_CONFIG_DEFAULT();
  ESP_ERROR_CHECK(esp_wifi_init(&wifi_cfg));
  ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
  ESP_ERROR_CHECK(esp_wifi_start());
  ESP_ERROR_CHECK(esp_wifi_set_max_tx_power(56));
  ESP_ERROR_CHECK(esp_wifi_set_ps(WIFI_PS_NONE));

  wifi_config_t wifi_config = {.sta = {
                                   .ssid = WIFI_SSID,
                                   .password = WIFI_PASSWORD,
                               }};
  ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_STA, &wifi_config));
  ESP_ERROR_CHECK(esp_wifi_connect());

  // Listen for ICMP echo requests (ping) and flash a notification
  auto ping_pcb = raw_new(IP_PROTO_ICMP);
  raw_recv(
      ping_pcb,
      [](void *, struct raw_pcb *, struct pbuf *p, const ip_addr_t *) -> u8_t {
        auto *ip = (struct ip_hdr *)p->payload;
        auto *hdr = (struct icmp_echo_hdr *)((u8_t *)p->payload + IPH_HL_BYTES(ip));
        if (hdr->type == ICMP_ECHO) {
          led::queue_notification({.r = 0, .g = 0, .b = 255}, 1);
        }
        return 0; // don't consume
      },
      nullptr);
  raw_bind(ping_pcb, IP_ADDR_ANY);

  web::init();

  xTaskCreate(led::task_main, "led", 4096, nullptr, 5, nullptr);
#ifdef ENABLE_MIC
  xTaskCreate(mic::task_main, "mic", 8192, nullptr, 5, nullptr);
#endif

  vTaskDelete(nullptr);
}
