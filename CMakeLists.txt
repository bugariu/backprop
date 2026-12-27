# SPDX-FileCopyrightText: Doru Julian Bugariu <julian@bugariu.eu>
#
# SPDX-License-Identifier: GPL-2.0-or-later

cmake_minimum_required(VERSION 3.28)

project(
  backprop
  VERSION 0.3.0
  DESCRIPTION "Feed-forward neural network with backpropagation"
  LANGUAGES CXX)

add_executable(backprop main.cpp network.h)
add_executable(network-test network-test.cpp network.h)

foreach(target backprop network-test)
  target_compile_features(${target} PRIVATE cxx_std_23)
  set_target_properties(${target} PROPERTIES CXX_EXTENSIONS OFF)
  target_compile_options(${target} PRIVATE -Wall -Wextra -pedantic -Werror)
endforeach()

enable_testing()
set(tests gradient learning seed copy sizes)
# network-test.cpp does not compile if it has more or fewer tests than this list
list(LENGTH tests testCount)
# _GLIBCXX_ASSERTIONS: GCC's standard library stops the test at an access behind the end of a vector
target_compile_definitions(network-test PRIVATE TEST_COUNT=${testCount} _GLIBCXX_ASSERTIONS)
foreach(test ${tests})
  add_test(NAME ${test} COMMAND network-test ${test})
endforeach()
