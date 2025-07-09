cmake_minimum_required(VERSION 3.13)

project(testing)

# Options
set(CMAKE_CXX_STANDARD 14)
set(LIBRARY_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../Libs CACHE PATH "Path to lib folder")
set(Eigen3_DIR ${LIBRARY_DIR}/eigen-3.4.0/cmake CACHE PATH "Path to installed Eigen")
set(glog_DIR ${LIBRARY_DIR}/glog-0.6.0/build CACHE PATH "Path to installed glog")
set(Ceres_DIR ${LIBRARY_DIR}/ceres-solver-2.2.0/Build CACHE PATH "Path to installed Ceres")
set(OpenCV_DIR ${LIBRARY_DIR}/opencv-4.8.0/build CACHE PATH "Path to installed OpenCV")
set(HDF5_DIR ${LIBRARY_DIR}/hdf5-1.14.3 CACHE PATH "Path to installed HDF5")

# Add dlib from source
add_subdirectory(${LIBRARY_DIR}/dlib-19.24 dlib_build)

find_package(Eigen3 REQUIRED)
find_package(glog REQUIRED)
find_package(Ceres REQUIRED)
find_package(HDF5 REQUIRED)
find_package(OpenCV REQUIRED)

add_definitions("-D_DISABLE_EXTENDED_ALIGNED_STORAGE")
add_definitions("-DDLIB_NO_GUI_SUPPORT")


# Configure GLFW options
set(GLFW_BUILD_DOCS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_WAYLAND OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_X11 OFF CACHE BOOL "" FORCE)

# Add GLFW from source
add_subdirectory(${LIBRARY_DIR}/glfw-3.4 glfw_build)

# Include directories
include_directories(${EIGEN3_INCLUDE_DIRS})
include_directories(${OpenCV_INCLUDE_DIRS})
include_directories(${HDF5_INCLUDE_DIRS})

# Create executables
add_executable(landmark_detection landmark_detection.cpp)
target_link_libraries(landmark_detection dlib::dlib ${OpenCV_LIBS})

add_executable(webcam webcam.cpp)
target_link_libraries(webcam dlib::dlib ${OpenCV_LIBS})

add_executable(helper helper.cpp)

