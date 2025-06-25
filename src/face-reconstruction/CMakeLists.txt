cmake_minimum_required(VERSION 3.13)

project(face-reconstruction)

# Options
set(CMAKE_CXX_STANDARD 14)
set(LIBRARY_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../Libs CACHE PATH "Path to lib folder")
set(Eigen3_DIR ${LIBRARY_DIR}/Eigen/share/eigen3/cmake CACHE PATH "Path to installed Eigen")
set(glog_DIR ${LIBRARY_DIR}/Glog/lib/cmake/glog CACHE PATH "Path to installed glog")
set(Ceres_DIR ${LIBRARY_DIR}/Ceres/CMake CACHE PATH "Path to installed Ceres")
set(OpenCV_DIR ${LIBRARY_DIR}/opencv/lib/cmake/opencv4 CACHE PATH "Path to installed OpenCV")
set(glfw3_DIR ${LIBRARY_DIR}/glfw-3.4/install/lib/cmake/glfw3 CACHE PATH "Path to installed GLFW3")
set(dlib_DIR ${LIBRARY_DIR}/dlib-20.0/install/lib/cmake/dlib CACHE PATH "Path to installed dlib")
set(HDF5_DIR ${LIBRARY_DIR}/hdf5-develop/Build/share/cmake/hdf5 CACHE PATH "Path to installed HDF5")

find_package(Eigen3 REQUIRED)
find_package(glog REQUIRED)
find_package(Ceres REQUIRED)
find_package(dlib REQUIRED)
find_package(HDF5 REQUIRED)

add_definitions("-D_DISABLE_EXTENDED_ALIGNED_STORAGE")
add_definitions("-DDLIB_NO_GUI_SUPPORT")

# Find OpenCV for camera and image processing
find_package(OpenCV REQUIRED)

# Find OpenGL for rendering
find_package(glfw3 REQUIRED)

# Include directories
include_directories(${EIGEN3_INCLUDE_DIRS})
include_directories(${OpenCV_INCLUDE_DIRS})
include_directories(${HDF5_INCLUDE_DIRS})

# Source files
set(SOURCES
    main.cpp
    basel_face_model.cpp
    camera_model.cpp
    energy_functions.cpp
    optimization.cpp
)

# Header files
set(HEADERS
    basel_face_model.h
    camera_model.h
    energy_functions.h
    optimization.h
)

# Create executable
add_executable(face-reconstruction ${SOURCES} ${HEADERS})

# Link libraries
target_link_libraries(face-reconstruction
      ${CERES_LIBRARIES}
      glog::glog
      Eigen3::Eigen
      ${OpenCV_LIBS}
      glfw
      dlib::dlib
      ${HDF5_LIBRARIES}
)


# Set compiler flags
target_compile_options(face-reconstruction PRIVATE
    $<$<CXX_COMPILER_ID:GNU>:-Wall -Wextra -O2>
    $<$<CXX_COMPILER_ID:Clang>:-Wall -Wextra -O2>
    $<$<CXX_COMPILER_ID:MSVC>:/W4 /O2>
)

