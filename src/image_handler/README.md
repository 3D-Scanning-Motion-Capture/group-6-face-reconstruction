# Imagehandler usage

## Set up

1. **Set up directories**
Landmarks don't have to be set if Landmarks are located in default folder `<aria_talebizadeh_xx>/color/PIPnet_landmarks` 
<pre> ```cpp 
#include "ImageHandler.h"

ImageHandler ih;
std::string rootDir = "../../../";
ih.setDirectory(rootDir + "data/aria_talebizadeh_smile");
``` </pre>

If your landmarks are stored in a different folder, you can specify them explicitly:

<pre> ```cpp 
#include "ImageHandler.h"

ImageHandler ih;
std::string rootDir = "../../../";
ih.setDirectory(rootDir + "data/aria_talebizadeh_smile", rootDir + "data/aria_talebizadeh_smile/color/PIPnet_landmarks");
``` </pre>

**🔔 Note:** It is essential that the names of the colour, depth and landmark correspond to each other.
**🔔 Note:** Currently, landmarks must be saved as an n×2 array in the .npy format.

2. **Load camera intrinsics**

<pre> ```cpp 
ih.loadIntrinsics(rootDir + "data/aria_talebizadeh_smile/camera/c00_color_intrinsic.txt");
``` </pre>


## Retrieve data
Get the Cameraspace lifted color data.
<pre> ```cpp 
pcl::PointCloud<pcl::PointXYZRGB>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZRGB>());
ih.getColoredPointCloud(cloud);
``` </pre>

Get the Cameraspace lifted landmarks.
<pre> ```cpp 
pcl::PointCloud<pcl::PointXYZ>::Ptr landmarkCloud(new pcl::PointCloud<pcl::PointXYZ>());
ih.getLandmarkPointCloud(landmarkCloud);
``` </pre>

## Visualize data

Combine the Color data and landmarks. Function returns combined pointcloud and saves the combined pointcloud as .ply.

<pre> ```cpp 
pcl::PointCloud<pcl::PointXYZRGB>::Ptr combined(new pcl::PointCloud<pcl::PointXYZRGB>);
ih.saveCombinedPointCloud(combined, true, 50, "combined_cloud.ply");
``` </pre>


## Continue with next frame

To proceed and retrieve the data for the next frame, call:
<pre> ```cpp 
ih.nextFrame()
``` </pre>
