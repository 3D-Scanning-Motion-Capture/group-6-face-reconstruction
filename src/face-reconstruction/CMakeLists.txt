cmake_minimum_required(VERSION 3.13)

project(face-reconstruction)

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

add_definitions("-D_DISABLE_EXTENDED_ALIGNED_STORAGE")
add_definitions("-DDLIB_NO_GUI_SUPPORT")

# For image and pointcloud processing
find_package(OpenCV REQUIRED)
find_package(PCL REQUIRED) # if this fails, install pcl with "sudo apt install libpcl-dev"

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
include_directories(${PCL_INCLUDE_DIRS})

# link_directories(${PCL_LIBRARY_DIRS})
# add_definitions(${PCL_DEFINITIONS})

# set(DLIB_NO_GUI_SUPPORT OFF CACHE BOOL "Enable DLIB GUI support")


# Source files
set(SOURCES
    main.cpp
    basel_face_model.cpp
    camera_model.cpp
    energy_functions.cpp
    optimization.cpp
    procrustes.cpp
    ../image_handler/ImageHandler.cpp
    ../image_handler/cnpy.cpp
)

# Header files
set(HEADERS
    basel_face_model.h
    camera_model.h
    energy_functions.h
    optimization.h
    procrustes.h
    Eigen.h
    ../image_handler/ImageHandler.h
    ../image_handler/cnpy.h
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
      ${PCL_LIBRARIES}

)


# Set compiler flags
target_compile_options(face-reconstruction PRIVATE
    $<$<CXX_COMPILER_ID:GNU>:-Wall -Wextra -O2>
    $<$<CXX_COMPILER_ID:Clang>:-Wall -Wextra -O2>
    $<$<CXX_COMPILER_ID:MSVC>:/W4 /O2>
)

