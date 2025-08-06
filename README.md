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

## Data

**Dataset Structure**
Your dataset should be structured like this:

```bash
data/
└── video_01/                     # Each subdirectory = frames of a single video
    ├── camera/                   # Camera intrinsic parameters
    │   └── 00_color_intrinsic.txt
    ├── color/                    # RGB frames of the scene
    │   ├── 00000.png
    │   ├── 00001.png
    │   └── ...
    ├── PIPnet_landmarks/         # Facial/keypoint landmarks per frame
    │   ├── 00000.npy
    │   ├── 00001.npy
    │   └── ...
    └── depth/                    # Depth maps per frame
        ├── 00000.png
        ├── 00001.png
        └── ...
```

**Explanation**
- data/ – Root folder for all videos.
- video_01/ – Each subdirectory contains the full data for one video.
- camera/ – Contains camera intrinsic file (e.g., 00_color_intrinsic.txt).
- color/ – Stores the RGB frames (00000.png, 00001.png, …).
- PIPnet_landmarks/ – Stores landmark keypoints as .npy for each frame.
- depth/ – Stores the depth maps aligned with the RGB frames.

Each frame index (00000, 00001, …) is consistent across color, landmarks, and depth.


## Face Reconstruction Usage Guide

The face reconstruction application supports two main operation modes: **reconstruction** and **transfer**.

### Reconstruction Mode (`--recon`)

Performs 3D face reconstruction from a single dataset and outputs the reconstructed mesh and visualization.

```bash
./face-reconstruction --recon --data-dir ./data/video_1 --model-path ./model/model2019_face12.h5 --output-dir output --frame-number 25 --shape-coeffs 50 --expr-coeffs 30 --max-steps 100 --enable-logging
```

#### Output Files:
- `recon-video_1-25.ply.ply` - The reconstructed 3D face mesh
- `recon-video_1-25.ply.png` - 2D projection of the reconstructed face
- `colored-cloud-video_1-25.ply` - Colored point cloud of the target face

### Transfer Mode (`--transfer`)

Performs face reconstruction on two datasets and transfers facial expression from the first to the second dataset.

```bash
./face-reconstruction --transfer --data-dir ./data/video_1 --model-path ./model/model2019_face12.h5 --output-dir output --frame-number 25 --shape-coeffs 50 --expr-coeffs 30 --max-steps 100 --frame-number-2 14 --data-dir-2 ./data/video_2 --enable-logging
```

#### Additional Output Files (beyond recon mode):
- `recon-video_2-14.ply.ply` - Reconstructed mesh from second dataset
- `recon-video_2-14.ply.png` - 2D projection from second dataset
- `colored-cloud-video_2-14.ply` - Colored point cloud from second dataset
- `transfer-video_1-25-to-video_2-14.ply` - **Expression transfer result** (second face with first face's expression)
- `transfer-video_1-25-to-video_2-14.png` - 2D projection of expression transfer

### Parameter Reference

#### Required Parameters

| Parameter | Description | Example |
|-----------|-------------|---------|
| `--data-dir` | Path to input data directory containing face images/data | `./data/aria_talebizadeh_smile` |
| `--model-path` | Path to Basel Face Model file (.h5) | `./model/model2019_face12.h5` |
| `--output-dir` | Directory where results will be saved | `results` |
| `--frame-number` | Specific frame number to process from the dataset | 33 |

#### Optional Parameters (with defaults)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--shape-coeffs` | 60 | Number of shape coefficients to optimize (controls face geometry) |
| `--expr-coeffs` | 30 | Number of expression coefficients to optimize (controls facial expressions) |
| `--max-steps` | 100 | Maximum number of optimization iterations |
| `--enable-logging` | disabled | Enable detailed logging during processing (flag, no value needed) |

#### Transfer Mode Additional Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--data-dir-2` | `./data/aria_talebizadeh_eyeblink` | Path to second dataset for expression transfer |
| `--frame-number-2` | 14 | Frame number to process from the second dataset |

### Understanding the Parameters

- **Shape Coefficients**: Control the overall geometry and identity of the face (bone structure, face shape)
- **Expression Coefficients**: Control facial expressions (smile, frown, eye closure, etc.)
- **Frame Number**: Selects which frame/image from the dataset to process
- **Max Steps**: Higher values may improve accuracy but increase processing time
- **Expression Transfer**: Takes the expression from the first dataset and applies it to the face shape from the second dataset


# Model File Requirements

The tool expects EOS-format binary model files (`.bin`) containing:
- Mean face shape and color data
- Principal component analysis (PCA) basis vectors
- Eigenvalues for shape and color variations
- Triangle topology information


