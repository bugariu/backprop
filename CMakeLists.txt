# SPDX-FileCopyrightText: Doru Julian Bugariu <julian@bugariu.eu>
#
# SPDX-License-Identifier: GPL-2.0-or-later

cmake_minimum_required(VERSION 3.28)

project(
  backprop
  VERSION 0.1.0
  DESCRIPTION "Feed-forward neural network with backpropagation"
  LANGUAGES CXX)

find_package(Qt6 REQUIRED COMPONENTS Core)

add_executable(backprop main.cpp network.h)

target_compile_features(backprop PRIVATE cxx_std_23)
set_target_properties(backprop PROPERTIES CXX_EXTENSIONS OFF)
target_compile_options(backprop PRIVATE -Wall -Wextra -pedantic -Werror)
target_link_libraries(backprop PRIVATE Qt6::Core)
