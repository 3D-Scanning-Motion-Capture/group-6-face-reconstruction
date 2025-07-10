#include <iostream>
#include <chrono>
#include <fstream>
#include <sstream>
#include <vector>
#include <filesystem>
#include <boost/algorithm/string.hpp>

// OpenCV
#include <opencv2/opencv.hpp>

// PCL for point cloude
#include <pcl/io/ply_io.h>
#include <pcl/point_types.h>
#include <pcl/visualization/cloud_viewer.h>

// dlib
// #include <dlib/image_processing.h>
// #include <dlib/image_io.h>
// #include <dlib/image_processing/frontal_face_detector.h>
// #include <dlib/image_processing/render_face_detections.h>
// #include <dlib/image_io.h>
// #include <dlib/opencv/cv_image.h>
// #include <dlib/gui_widgets.h>

// face_recon
#include "ImageHandler.h"

namespace fs = std::filesystem;

void viewPointcloud(pcl::PointCloud<pcl::PointXYZRGB>::Ptr cloud)
{
    pcl::visualization::CloudViewer viewer("Simple Cloud Viewer");
    viewer.showCloud(cloud);
    while (!viewer.wasStopped()) {}
}

int main()
{
    ImageHandler ih;
    std::string rootDir = "../../../";
    ih.setDirectory(rootDir + "data/aria_talebizadeh_smile");

    if (ih.loadIntrinsics(rootDir + "data/aria_talebizadeh_smile/camera/c00_color_intrinsic.txt"))
    {
        std::cout << "Loaded camera intrinsics:" << std::endl;
        std::cout << "camera matrix:\n"
                  << ih.getCameraMatrix() << std::endl;
    }
    

    // generate Pointcloude and save as sample_pc.ply
    pcl::PointCloud<pcl::PointXYZRGB>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZRGB>());
    ih.getColoredPointCloud(cloud);


    pcl::PointCloud<pcl::PointXYZ>::Ptr landmarkCloud(new pcl::PointCloud<pcl::PointXYZ>());
    ih.getLandmarkPointCloud(landmarkCloud);



    std::cout << "#Landmarks" << ih.getCurrentLandmarks().size() << std::endl;
    
    std::cout << "Number of points: " << landmarkCloud->size() << std::endl;
    return 1;



    if (pcl::io::savePLYFileBinary("sample_pc.ply", *landmarkCloud) == 0) {
        std::cout << "sample_pc.ply" << std::endl;
    } else {
        std::cerr << "Failed to save colored point cloud!" << std::endl;
    }

    pcl::PointCloud<pcl::PointXYZRGB>::Ptr combined(new pcl::PointCloud<pcl::PointXYZRGB>);
    ih.saveCombinedPointCloud(combined, true, 50, "combined_cloud.ply");


    //cv::imwrite("../output/distorted.png", distorted);
    //cv::imwrite("../output/undistorted.png", undistorted);
}


