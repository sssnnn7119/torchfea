cmake_minimum_required(VERSION 3.20)
project(TorchFEAConsumer LANGUAGES CXX)

# Consume only the installed wheel, without the source tree or another system SDK.
find_package(TorchFEA CONFIG REQUIRED PATHS "${SDK_PREFIX}" NO_DEFAULT_PATH)
add_executable(consumer test_api.cpp)
target_link_libraries(consumer PRIVATE TorchFEA::cpp)
