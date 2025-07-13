FROM linuxserver/code-server:latest

RUN apt-get -y update && apt-get install -y

# Install required dependencies
# <-
RUN apt-get -y install cmake libgflags-dev libatlas-base-dev libeigen3-dev libsuitesparse-dev build-essential g++ gdb python3-dev autotools-dev libicu-dev libbz2-dev libboost-all-dev libflann-dev libfreeimage3 libfreeimage-dev lz4
# ->

RUN apt-get update && apt-get install -y \
    libx11-dev \
    libxrandr-dev \
    libxinerama-dev \
    libxcursor-dev \
    libxi-dev

RUN apt-get -y install libpcl-dev

# Configure GCC 9
# <-
RUN apt-get -y install gcc-9 g++-9
RUN update-alternatives --install /usr/bin/gcc gcc /usr/bin/gcc-9 60 --slave /usr/bin/g++ g++ /usr/bin/g++-9
# ->

WORKDIR /
RUN mkdir build_image
WORKDIR /build_image

# Install Glog from source (Ceres)
# (Don't do this anymore)
# <-
# RUN git clone https://github.com/google/glog.git
# WORKDIR /build_image/glog
# RUN cmake -S . -B build -G "Unix Makefiles"
# RUN cmake --build build
# RUN cmake --build build --target install
# ->

# Install Glog from package manager
# (Do this instead)
# <-
RUN apt-get -y install libgoogle-glog-dev
# ->

RUN apt-get update && apt-get -y install --fix-missing libceres-dev libopencv-dev libpcl-dev

WORKDIR /config/workspace/

# Build with: docker build . -t 3dsmc
