# Face Reconstruction Project

A C++ face reconstruction project using computer vision libraries including OpenCV, Eigen, Ceres Solver, dlib, and HDF5.

## Development Environment Setup

1. **Build and run the Docker container:**
   ```bash
   # Build the Docker image
   docker build . -t 3dsmc

   # Start the development environment
   docker-compose up -d

2. **Build required libraries inside the container:**
   ```bash
   # Navigate to the source directory
   cd /config/workspace/src

   # Make the build script executable
   chmod +x build_libraries.sh

   # Build all required libraries
   ./build_libraries.sh
   ```

## Library Dependencies

The project automatically builds the following libraries:
- **Eigen 3.4.0** - Linear algebra library
- **Glog 0.6.0** - Google's logging library  
- **Ceres Solver 2.2.0** - Non-linear optimization library
- **OpenCV 4.8.0** - Computer vision library (minimal build)
- **GLFW 3.4** - OpenGL framework
- **dlib 19.24** - Machine learning library
- **HDF5 1.14.3** - Data storage library


