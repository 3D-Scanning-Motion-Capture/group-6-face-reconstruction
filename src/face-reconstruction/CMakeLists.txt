cmake_minimum_required(VERSION 3.13)

project(face-reconstruction)

# Options
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Set library directory
set(LIBRARY_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../Libs)

# Add dlib from source
add_subdirectory(${LIBRARY_DIR}/dlib-19.24 dlib_build)

include(FetchContent)
FetchContent_Declare(
    libigl
    GIT_REPOSITORY https://github.com/libigl/libigl.git
    GIT_TAG v2.5.0
)
FetchContent_MakeAvailable(libigl)


find_package(Eigen3 REQUIRED)
find_package(glog REQUIRED)
find_package(Ceres REQUIRED)
find_package(HDF5 REQUIRED COMPONENTS C CXX)

find_package(nlohmann_json REQUIRED)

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
        ../image_handler/ImageHandler.cpp
        ../optimization/Residuals.cpp
        ../optimization/gauss_newton.cpp
        ../optimization/energy_functions.cpp
        ../image_handler/cnpy.cpp
        procrustes.cpp
        H5Handler.cpp
)
        
# Header files
set(HEADERS
        basel_face_model.h
        ../image_handler/ImageHandler.h
        ../optimization/Residuals.h
        ../optimization/gauss_newton.h
        ../optimization/energy_functions.h
        procrustes.h
        Eigen.h
        # h5_landmark_extractor.h
        H5Handler.h
)

# Create executable
add_executable(face-reconstruction ${SOURCES} ${HEADERS})



# Link libraries
target_link_libraries(face-reconstruction
        ${CERES_LIBRARIES}
        glog::glog
        Eigen3::Eigen
        ${OpenCV_LIBS}
        dlib::dlib
        ${HDF5_LIBRARIES}
        ${PCL_LIBRARIES}
        igl::core
)

# add_executable(landmark_extractor h5_landmark_extractor.cpp)

# target_link_libraries(landmark_extractor
#         ${HDF5_LIBRARIES}
#         Eigen3::Eigen
#         nlohmann_json::nlohmann_json
# )

# Set compiler flags
target_compile_options(face-reconstruction PRIVATE
        $<$<CXX_COMPILER_ID:GNU>:-Wall -Wextra -O2>
        $<$<CXX_COMPILER_ID:Clang>:-Wall -Wextra -O2>
        $<$<CXX_COMPILER_ID:MSVC>:/W4 /O2>
)

