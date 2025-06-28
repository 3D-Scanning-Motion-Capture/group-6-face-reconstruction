cmake_minimum_required(VERSION 3.10)
project(face_recon)

# Set C++ standard
set(CMAKE_CXX_STANDARD 17)

# Find required packages
find_package(OpenCV REQUIRED)
find_package(Eigen3 REQUIRED)

# Fetch dlib
include(FetchContent)
FetchContent_Declare(dlib
        GIT_REPOSITORY https://github.com/davisking/dlib.git
        GIT_TAG        v19.24
)
FetchContent_MakeAvailable(dlib)




include_directories( ${OpenCV_INCLUDE_DIRS} )
include_directories( ${EIGEN3_INCLUDE_DIR} )

# Keep original main for testing
add_executable(${PROJECT_NAME} src/main.cpp)
target_link_libraries( ${PROJECT_NAME} ${OpenCV_LIBS} )


add_executable(webcam src/webcam.cpp)
target_link_libraries(webcam ${OpenCV_LIBS} dlib::dlib)


add_executable(helper src/helper.cpp)  # if you want to test helper.cpp as a standalone
target_link_libraries(helper ${OpenCV_LIBS} )

add_executable(landmark_detection src/landmark_detection.cpp)
target_link_libraries(landmark_detection dlib::dlib )


add_custom_target(my_clean
        COMMAND ${CMAKE_COMMAND} -E remove -rf ${CMAKE_BINARY_DIR}/CMakeFiles
        COMMAND ${CMAKE_COMMAND} -E remove -f ${CMAKE_BINARY_DIR}/CMakeCache.txt
        COMMAND ${CMAKE_COMMAND} -E remove -f ${CMAKE_BINARY_DIR}/Makefile
        COMMAND ${CMAKE_COMMAND} -E remove -f ${CMAKE_BINARY_DIR}/cmake_install.cmake
        COMMAND ${CMAKE_COMMAND} -E remove -f ${CMAKE_BINARY_DIR}/*.o
        COMMAND ${CMAKE_COMMAND} -E remove -f ${CMAKE_BINARY_DIR}/*.a
        COMMAND ${CMAKE_COMMAND} -E remove -f ${CMAKE_BINARY_DIR}/*.so
        COMMAND ${CMAKE_COMMAND} -E remove -f ${CMAKE_BINARY_DIR}/*.out
        COMMAND ${CMAKE_COMMAND} -E remove -f ${CMAKE_BINARY_DIR}/*.exe
        COMMENT "Cleaning up build files..."
)
