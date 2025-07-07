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
- **Cereal** - Header-only C++ serialization library

## Components

### BFM Generate Average Model (`bfm_generate_avg_model`)

A 3D morphable face model generator that creates random samples from Basel Face Model data and outputs them as OBJ files with corresponding renderings.

#### Building the BFM Generator

```bash
# Navigate to the BFM generator directory
cd src/face-reconstruction/bfm_generate_avg_model

# Create build directory
mkdir build
cd build

# Configure with CMake
cmake ..

# Build the executable
make
```

#### Running the BFM Generator

```bash
# Basic usage - requires a model file
./generate-obj --model ../../sfm_shape_3448.bin

# Specify output file
./generate-obj --model /path/to/model.bin --output my_face.obj

# With custom shape coefficients
./generate-obj --model /path/to/model.bin --shape-coeffs 0.5 -0.3 1.2

# With custom color coefficients  
./generate-obj --model /path/to/model.bin --color-coeffs 0.2 0.8 -0.5

# Show help
./generate-obj --help
```

#### Output Files

The generator produces:
- **OBJ file**: 3D mesh geometry (vertices, faces, texture coordinates)
- **PNG file**: Frontal rendering of the generated face model

#### Model File Requirements

The tool expects EOS-format binary model files (`.bin`) containing:
- Mean face shape and color data
- Principal component analysis (PCA) basis vectors
- Eigenvalues for shape and color variations
- Triangle topology information


