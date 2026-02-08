#include <freertos/FreeRTOS.h>
#include <freertos/task.h>

#include <esp_log.h>
#include <esp_timer.h>
#include <esp_wifi.h>
#include <esp_wifi_types.h>

#include <nvs_flash.h>

#include "led.hpp"
#include "mic.hpp"
#include "settings.hpp"

static void wifi_event_handler(void *arg, esp_event_base_t event_base, std::int32_t event_id,
                               void *event_data) {
  if (event_base == WIFI_EVENT) {
    switch (event_id) {
    case WIFI_EVENT_STA_DISCONNECTED:
      printf("Disconnected. Retrying...\n");
      led::queue_notification({.r = 255, .g = 0, .b = 0}, 1);
      esp_wifi_connect();
      break;
    }
  } else if (event_base == IP_EVENT) {
    if (event_id == IP_EVENT_STA_GOT_IP) {
      ip_event_got_ip_t *event = (ip_event_got_ip_t *)event_data;
      led::queue_notification({.r = 0, .g = 255, .b = 0}, 3);
      printf("Got IP: " IPSTR "\n", IP2STR(&event->ip_info.ip));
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

  esp_netif_create_default_wifi_sta();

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

  xTaskCreate(led::task_main, "led", 4096, nullptr, 0, nullptr);
  xTaskCreate(mic::task_main, "mic", 4096, nullptr, 0, nullptr);

  vTaskDelete(nullptr);
}
