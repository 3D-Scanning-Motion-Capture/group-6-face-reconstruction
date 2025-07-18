cmake_minimum_required(VERSION 3.13)

project(image_handler)

# Options
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)


# set(LIBRARY_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../Libs CACHE PATH "Path to lib folder")
# set(Eigen3_DIR ${LIBRARY_DIR}/Eigen/share/eigen3/cmake CACHE PATH "Path to installed Eigen")
# set(OpenCV_DIR ${LIBRARY_DIR}/opencv/lib/cmake/opencv4 CACHE PATH "Path to installed OpenCV")
# set(dlib_DIR ${LIBRARY_DIR}/dlib-20.0/install/lib/cmake/dlib CACHE PATH "Path to installed dlib")

include(FetchContent)
FetchContent_Declare(dlib
    GIT_REPOSITORY https://github.com/davisking/dlib.git
    GIT_TAG        v19.24
)


set(DLIB_NO_GUI_SUPPORT OFF CACHE BOOL "Enable DLIB GUI support")

FetchContent_MakeAvailable(dlib)

# find_package(Eigen3 REQUIRED)
# find_package(dlib REQUIRED)


# add_definitions("-D_DISABLE_EXTENDED_ALIGNED_STORAGE")
# add_definitions("-DDLIB_NO_GUI_SUPPORT")

# Find OpenCV for camera and image processing
find_package(OpenCV REQUIRED)

# Find PCL
find_package(PCL REQUIRED)

find_package(ZLIB REQUIRED)

# Include directories
include_directories(${EIGEN3_INCLUDE_DIRS})
include_directories(${OpenCV_INCLUDE_DIRS})
include_directories(${HDF5_INCLUDE_DIRS})
include_directories(${PCL_INCLUDE_DIRS})
include_directories(${CMAKE_CURRENT_SOURCE_DIR})
link_directories(${PCL_LIBRARY_DIRS})
add_definitions(${PCL_DEFINITIONS})


# Source files
set(SOURCES
    main.cpp
    ImageHandler.cpp
    cnpy.cpp
)

# Header files
set(HEADERS
    ImageHandler.h
    cnpy.h
)

# Create executable
add_executable(${PROJECT_NAME} ${SOURCES} ${HEADERS})

# Link libraries
target_link_libraries(${PROJECT_NAME}
    #   Eigen3::Eigen
      ${OpenCV_LIBS}
      dlib::dlib
      ${PCL_LIBRARIES}
      ZLIB::ZLIB
)



# Set compiler flags
target_compile_options(${PROJECT_NAME} PRIVATE
    $<$<CXX_COMPILER_ID:GNU>:-Wall -Wextra -O2>
    $<$<CXX_COMPILER_ID:Clang>:-Wall -Wextra -O2>
    $<$<CXX_COMPILER_ID:MSVC>:/W4 /O2>
)