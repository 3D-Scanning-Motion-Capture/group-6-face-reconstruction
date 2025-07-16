#!/bin/bash

# Robust build script that handles partial builds properly
set -e

# install dependencies using package manager (should be installed through dockerfile already, but just in case)


apt-get update && apt-get install -y \
    libx11-dev \
    libxrandr-dev \
    libxinerama-dev \
    libxcursor-dev \
    libxi-dev \
    cmake \
    libgflags-dev \
    libatlas-base-dev \
    libeigen3-dev \
    libsuitesparse-dev \
    build-essential \
    g++ \
    gdb \
    python3-dev \
    autotools-dev \
    libicu-dev \
    libbz2-dev \
    libboost-all-dev \
    libflann-dev \
    libfreeimage3 \
    libfreeimage-dev \
    lz4 \
    libpng-dev \
    libpcl-dev


LIBS_DIR="Libs"
mkdir -p "$LIBS_DIR"
cd "$LIBS_DIR"

LIBS_PATH=$(pwd)

echo "Libraries will be built in: $LIBS_PATH"

# BUILD_INSIDE_DOCKER=false
# if [ "$BUILD_INSIDE_DOCKER" = true ]; then
#     echo "This script will build internally inside the docker container and copy back the results."
#     rm -rf /tmp_build
#     mkdir -p /tmp_build/Libs
#     cd /tmp_build/Libs
#     echo "Temporary build directory: $(pwd)"
# fi


echo "Building libraries in $(pwd)"
echo "Available CPU cores: $(nproc)"
echo "Available memory: $(free -h | grep Mem | awk '{print $2}')"

# Function to check if library is fully built
check_and_skip() {
    if [ -d "$1" ] && [ "$(ls -A $1)" ]; then
        echo "Directory $1 already exists and is not empty. Skipping..."
        return 0
    else
        return 1
    fi
}

# Function to clean partial builds before starting
clean_before_build() {
    local lib_name=$1
    local src_patterns=("${@:2}")

    echo "Cleaning any partial builds for $lib_name..."
    for pattern in "${src_patterns[@]}"; do
        rm -rf $pattern
    done
}

# Adjust parallel jobs based on memory
get_job_count() {
    available_mem=$(free -m | grep Mem | awk '{print $2}')
    job_count=$((available_mem / 2048))
    [ $job_count -lt 1 ] && job_count=1
    [ $job_count -gt 4 ] && job_count=4
    echo $job_count
}

# set JOBS to desired number of threads you want to use
# or use get_job_count()
# JOBS=$(get_job_count)
JOBS=$(nproc)
echo "Using $JOBS parallel jobs for compilation"
echo ""

# 1. Eigen3
echo "=== Building Eigen3 ==="
if ! check_and_skip "eigen-3.4.0"; then
    clean_before_build "Eigen" "Eigen-src" "eigen-*.tar.gz"
    curl -L https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz -o eigen-3.4.0.tar.gz
    tar -xzf eigen-3.4.0.tar.gz
    rm -rf eigen-3.4.0.tar.gz
fi

# 2. Glog
echo "=== Building Glog ==="
if ! check_and_skip "glog-0.6.0"; then
    clean_before_build "Glog" "glog-src" "glog-*" "v0.6.0.tar.gz"
    curl -L https://github.com/google/glog/archive/refs/tags/v0.6.0.tar.gz -o v0.6.0.tar.gz
    tar -xzf v0.6.0.tar.gz
    pushd .
    cd glog-0.6.0
    mkdir build
    cd build
    cmake ..
    sudo make -j$JOBS install
    popd
fi

# 3. Ceres Solver
echo "=== Building Ceres ==="
if ! check_and_skip "ceres-solver-2.2.0"; then
    curl -L https://github.com/ceres-solver/ceres-solver/archive/refs/tags/2.2.0.tar.gz -o 2.2.0.tar.gz
    tar -xzf 2.2.0.tar.gz
    pushd .
    cd ceres-solver-2.2.0
    echo "$PWD"
    mkdir ceres-bin
    cd ceres-bin
    cmake ..
    sudo make -j$JOBS install
    popd
fi

# 4. OpenCV - with minimal modules for face reconstruction
echo "=== Building OpenCV ==="
if ! check_and_skip "opencv-4.8.0"; then

    echo "Downloading OpenCV..."
    curl -L https://github.com/opencv/opencv/archive/4.8.0.tar.gz -o 4.8.0.tar.gz

    echo "Extracting OpenCV..."
    tar -xzf 4.8.0.tar.gz
    pushd .
    cd opencv-4.8.0
    mkdir build
    cd build
    cmake ..
    sudo make -j$JOBS install
    popd
fi

# 5. GLFW3
echo "=== Building GLFW3 ==="
if ! check_and_skip "glfw-3.4"; then
    curl -L https://github.com/glfw/glfw/archive/3.4.tar.gz -o 3.4.tar.gz
    tar -xzf 3.4.tar.gz
    pushd .
    cd glfw-3.4
    mkdir build
    cd build
    cmake -DGLFW_BUILD_WAYLAND=OFF -DGLFW_BUILD_X11=ON ..
    sudo make -j$JOBS install
    popd
fi

# 6. dlib
echo "=== Building dlib ==="
if ! check_and_skip "dlib-19.24"; then
    curl -L https://github.com/davisking/dlib/archive/v19.24.tar.gz -o v19.24.tar.gz
    tar -xzf v19.24.tar.gz
    mkdir -p dlib-19.24/build
    pushd .
    cd dlib-19.24/build
    cmake ..
    sudo make -j$JOBS install
    popd
fi

# 7. HDF5
echo "=== Building HDF5 ==="
if ! check_and_skip "hdf5-1.14.3"; then
    curl -L -o hdf5-1.14.3.tar.gz "https://support.hdfgroup.org/ftp/HDF5/releases/hdf5-1.14/hdf5-1.14.3/src/hdf5-1.14.3.tar.gz"
    tar -xzf hdf5-1.14.3.tar.gz
    pushd .
    cd hdf5-1.14.3
    mkdir build
    cd build
    cmake .. \
    -DCMAKE_INSTALL_PREFIX=/your/install/path \
    -DHDF5_BUILD_CPP_LIB=ON \
    -DHDF5_BUILD_HL_LIB=ON \
    -DHDF5_ENABLE_Z_LIB_SUPPORT=ON \
    -DHDF5_ENABLE_THREADSAFE=OFF \
    -DBUILD_TESTING=OFF
    sudo make -j$JOBS install
    popd
fi

# 8. Cereal (header-only library)
echo "=== Building Cereal ==="
if ! check_and_skip "cereal"; then
    git clone https://github.com/USCiLab/cereal.git
    pushd .
    cd cereal
    mkdir build
    cd build
    cmake ..
    make
    popd
fi

# 8. nlohmann/json
echo "=== Building nlohmann/json ==="
if ! check_and_skip "json"; then
    git clone https://github.com/nlohmann/json.git
    pushd .
    cd json
    mkdir build
    cd build
    cmake ..
    sudo make -j$JOBS install
    popd
fi

# 8. nlohmann/json
echo "=== Getting libigl (header-only library) ==="
if ! check_and_skip "libigl"; then
    git clone https://github.com/libigl/libigl.git
    # pushd .
    # cd libigl
    # mkdir build
    # cd build
    # cmake .. \
    # -DCMAKE_BUILD_TYPE=Release \
    # -DLIBIGL_USE_STATIC_LIBRARY=ON 
    # # -DCMAKE_INSTALL_PREFIX=/path/to/custom/installation
    # sudo make -j$JOBS install
    # popd
fi


# if [ "$BUILD_INSIDE_DOCKER" = true ]; then
#     cd ..
#     echo "=== Copying libraries to final destination ==="
#     cp -r Libs/* ${LIBS_PATH}
#     echo "=== Cleaning up temporary build directory ==="
#     rm -rf /tmp_build/Libs
#     cd ${LIBS_PATH}
# fi

echo ""
echo "=== All libraries built successfully! ==="
echo "Libraries installed in: ${LIBS_PATH}"
echo ""
echo "------------------------------------"
echo "------------------------------------"
echo "Summary:"
ls -la | grep -E "^d" | grep -v "\.$"
# cd ../..
# ls -l
echo "------------------------------------"
# cd ../..
# ls -l
echo "------------------------------------"
echo "Removing unwanted .gz files"
rm -rf Libs/*.gz
cd ..


