cmake_minimum_required(VERSION 3.14)
project(mars_rover_planner CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

include_directories(include)

add_executable(planner
    src/grid_map.cpp
    src/astar.cpp
    src/path_smoother.cpp
    src/dwa.cpp
    src/main.cpp
)
