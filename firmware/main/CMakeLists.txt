idf_component_register(
  SRCS
    animation.cpp
    mic_stream.cpp
    led.cpp
    main.cpp
    mic.cpp
    utils.cpp
    web.cpp
  PRIV_REQUIRES
    esp_driver_i2s
    esp_http_server
    esp_timer
    json
    esp_wifi
    nvs_flash
)

# target_compile_definitions(${COMPONENT_LIB} PRIVATE ENABLE_MIC)
# target_compile_definitions(${COMPONENT_LIB} PRIVATE ENABLE_MIC_STREAM)
