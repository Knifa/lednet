idf_component_register(
  SRCS
    animation.cpp
    mic_stream.cpp
    led.cpp
    main.cpp
    mic.cpp
    nn.cpp
    utils.cpp
  PRIV_REQUIRES
    esp_driver_i2s
    esp_timer
    esp_wifi
    esp-dsp
    nvs_flash
)

target_compile_definitions(${COMPONENT_LIB} PRIVATE ENABLE_MIC)
target_compile_definitions(${COMPONENT_LIB} PRIVATE ENABLE_MIC_STREAM)
