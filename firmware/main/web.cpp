#include <algorithm>
#include <cstdint>
#include <string>

#include <cJSON.h>
#include <esp_http_server.h>
#include <esp_log.h>

#include "led.hpp"
#include "palette.hpp"
#include "web.hpp"

constexpr auto *TAG = "web";

struct JsonDoc {
  cJSON *root;
  JsonDoc(cJSON *j) : root(j) {}
  ~JsonDoc() { cJSON_Delete(root); }
  JsonDoc(const JsonDoc &) = delete;
  JsonDoc &operator=(const JsonDoc &) = delete;
  operator cJSON *() const { return root; }
};

// Read full request body into a string
static std::string read_body(httpd_req_t *req) {
  std::string buf(req->content_len, '\0');
  int received = 0;
  while (received < req->content_len) {
    int ret = httpd_req_recv(req, buf.data() + received, req->content_len - received);
    if (ret <= 0)
      return {};
    received += ret;
  }
  return buf;
}

// Send a JSON response
static esp_err_t send_json(httpd_req_t *req, cJSON *json, int status = 200) {
  char *str = cJSON_PrintUnformatted(json);
  httpd_resp_set_type(req, "application/json");
  httpd_resp_set_status(req, status == 200 ? "200 OK" : "400 Bad Request");
  httpd_resp_sendstr(req, str);
  cJSON_free(str);
  return ESP_OK;
}

static esp_err_t send_error(httpd_req_t *req, int status, const char *msg) {
  JsonDoc doc(cJSON_CreateObject());
  cJSON_AddStringToObject(doc, "error", msg);
  return send_json(req, doc, status);
}

// GET /healthcheck
static esp_err_t handle_healthcheck(httpd_req_t *req) {
  httpd_resp_sendstr(req, "OK");
  return ESP_OK;
}

// GET /palette
static esp_err_t handle_get_palette(httpd_req_t *req) {
  auto cfg = led::get_palette();

  JsonDoc doc(cJSON_CreateObject());
  auto *colors = cJSON_AddArrayToObject(doc, "palette");
  for (int i = 0; i < cfg.palette.size; i++) {
    auto &c = cfg.palette.stops[i].color;
    auto *rgb = cJSON_CreateArray();
    cJSON_AddItemToArray(rgb, cJSON_CreateNumber(c.r));
    cJSON_AddItemToArray(rgb, cJSON_CreateNumber(c.g));
    cJSON_AddItemToArray(rgb, cJSON_CreateNumber(c.b));
    cJSON_AddItemToArray(colors, rgb);
  }
  cJSON_AddNumberToObject(doc, "speed", cfg.speed_ms);
  cJSON_AddNumberToObject(doc, "scale", cfg.scale);
  cJSON_AddBoolToObject(doc, "reverse", cfg.reverse);

  return send_json(req, doc);
}

// Build a Palette from an array of RGB colors, evenly spaced
static Palette palette_from_colors(cJSON *arr) {
  int n = std::min(cJSON_GetArraySize(arr), (int)PALETTE_MAX_STOPS);
  Palette p;
  p.size = n;
  for (int i = 0; i < n; i++) {
    auto *rgb = cJSON_GetArrayItem(arr, i);
    p.stops[i] = {
        .pos = static_cast<uint16_t>(i * PALETTE_RANGE / n),
        .color =
            {
                .r = (uint8_t)std::clamp(cJSON_GetArrayItem(rgb, 0)->valueint, 0, 255),
                .g = (uint8_t)std::clamp(cJSON_GetArrayItem(rgb, 1)->valueint, 0, 255),
                .b = (uint8_t)std::clamp(cJSON_GetArrayItem(rgb, 2)->valueint, 0, 255),
            },
    };
  }
  return p;
}

// POST /palette
static esp_err_t handle_set_palette(httpd_req_t *req) {
  auto body = read_body(req);
  if (body.empty())
    return send_error(req, 400, "empty body");

  JsonDoc doc(cJSON_Parse(body.c_str()));
  if (!doc)
    return send_error(req, 400, "invalid JSON");

  // Start from current config so omitted fields are preserved
  auto cfg = led::get_palette();

  auto *colors = cJSON_GetObjectItem(doc, "palette");
  if (colors && cJSON_IsArray(colors)) {
    int n = cJSON_GetArraySize(colors);
    if (n < 1 || n > (int)PALETTE_MAX_STOPS)
      return send_error(req, 400, "palette must have 1-16 colors");
    for (int i = 0; i < n; i++) {
      auto *rgb = cJSON_GetArrayItem(colors, i);
      if (!cJSON_IsArray(rgb) || cJSON_GetArraySize(rgb) != 3)
        return send_error(req, 400, "each color must be [r, g, b]");
    }
    cfg.palette = palette_from_colors(colors);
  }

  auto *speed = cJSON_GetObjectItem(doc, "speed");
  if (speed && cJSON_IsNumber(speed))
    cfg.speed_ms = std::clamp(speed->valueint, 100, 60000);

  auto *scale = cJSON_GetObjectItem(doc, "scale");
  if (scale && cJSON_IsNumber(scale))
    cfg.scale = std::clamp(scale->valueint, 1, 10);

  auto *reverse = cJSON_GetObjectItem(doc, "reverse");
  if (reverse && cJSON_IsBool(reverse))
    cfg.reverse = cJSON_IsTrue(reverse);

  led::set_palette(cfg);

  httpd_resp_sendstr(req, "OK");
  return ESP_OK;
}

// POST /ping
static esp_err_t handle_ping(httpd_req_t *req) {
  led::queue_notification({.r = 255, .g = 255, .b = 255}, 1);
  httpd_resp_sendstr(req, "OK");
  return ESP_OK;
}

void web::init() {
  httpd_config_t config = HTTPD_DEFAULT_CONFIG();
  httpd_handle_t server = nullptr;

  if (httpd_start(&server, &config) != ESP_OK) {
    ESP_LOGE(TAG, "Failed to start HTTP server");
    return;
  }

  constexpr httpd_uri_t routes[] = {
      {.uri = "/api/healthcheck", .method = HTTP_GET, .handler = handle_healthcheck},
      {.uri = "/api/palette", .method = HTTP_GET, .handler = handle_get_palette},
      {.uri = "/api/palette", .method = HTTP_POST, .handler = handle_set_palette},
      {.uri = "/api/ping", .method = HTTP_POST, .handler = handle_ping},
  };

  for (auto &route : routes) {
    httpd_register_uri_handler(server, &route);
  }

  ESP_LOGI(TAG, "HTTP server started on port %d", config.server_port);
}
