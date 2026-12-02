# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.20.0)
find_package(Zephyr REQUIRED HINTS $ENV{ZEPHYR_BASE})
project(blinky)

# TFLite Micro uses local static initialization. Zephyr does not support the
# C++ ABI for thread-safe initialization of local statics, and the constructors
# do not require thread safety, so it is disabled for the C++ compiler.
set(NO_THREADSAFE_STATICS $<TARGET_PROPERTY:compiler-cpp,no_threadsafe_statics>)
zephyr_compile_options($<$<COMPILE_LANGUAGE:CXX>:${NO_THREADSAFE_STATICS}>)

target_sources(app PRIVATE src/main.cpp src/model_data.cpp)
target_sources_ifdef(CONFIG_SEMG_TD_BENCH app PRIVATE src/td_bench.cpp)
