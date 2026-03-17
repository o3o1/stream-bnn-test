cmake_minimum_required(VERSION 3.16)

project(stream_bnn_test C)

set(CMAKE_C_STANDARD 99)
set(CMAKE_C_STANDARD_REQUIRED ON)

set(SOURCES
    c/src/decision.c
    c/src/main.c
    c/src/model.c
)

if (EXISTS "${CMAKE_CURRENT_LIST_DIR}/c/generated/model_weights.c")
    list(APPEND SOURCES c/generated/model_weights.c)
endif()

add_executable(bnn ${SOURCES})
target_include_directories(
    bnn
    PRIVATE
    ${CMAKE_CURRENT_LIST_DIR}/c/include
)
target_compile_options(bnn PRIVATE -O2)
