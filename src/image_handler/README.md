# Imagehandler usage

## Set up

### Set up directories
Landmarks don't have to be set if Landmarks are located in default folder `<aria_talebizadeh_xx>/color/PIPnet_landmarks` 
```cpp 
#include "ImageHandler.h"

ImageHandler ih;
std::string rootDir = "../../../";
ih.setDirectory(rootDir + "data/aria_talebizadeh_smile");
```

If your landmarks are stored in a different folder, you can specify them explicitly:

```cpp 
#include "ImageHandler.h"

ImageHandler ih;
std::string rootDir = "../../../";
ih.setDirectory(rootDir + "data/aria_talebizadeh_smile", rootDir + "data/aria_talebizadeh_smile/color/PIPnet_landmarks");
```

**🔔 Note:** It is essential that the names of the colour, depth and landmark correspond to each other.

**🔔 Note:** Currently, landmarks must be saved as an n×2 array in the .npy format.

### Load camera intrinsics

```cpp 
ih.loadIntrinsics(rootDir + "data/aria_talebizadeh_smile/camera/c00_color_intrinsic.txt");
```


## Retrieve data
Get the Cameraspace lifted color data.
```cpp 
pcl::PointCloud<pcl::PointXYZRGB>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZRGB>());
ih.getColoredPointCloud(cloud);
```

Get the Cameraspace lifted landmarks.
```cpp 
pcl::PointCloud<pcl::PointXYZ>::Ptr landmarkCloud(new pcl::PointCloud<pcl::PointXYZ>());
ih.getLandmarkPointCloud(landmarkCloud);
```

## Visualize data

Combine the Color data and landmarks. Function returns combined pointcloud and saves the combined pointcloud as .ply.

```cpp 
pcl::PointCloud<pcl::PointXYZRGB>::Ptr combined(new pcl::PointCloud<pcl::PointXYZRGB>);
ih.saveCombinedPointCloud(combined, true, 50, "combined_cloud.ply");
```


## Continue with next frame

To proceed and retrieve the data for the next frame, call:
```cpp 
ih.nextFrame()
```
