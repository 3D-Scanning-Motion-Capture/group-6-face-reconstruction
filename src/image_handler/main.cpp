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
    ih.setDirectory(rootDir + "data/aria_talebizadeh_eyeblink");

    // while(ih.nextFrame())
    // {
    //     cv::imshow("img", ih.getCurrentColorFrame());
    //     cv::waitKey(1);
    // }

    if (ih.loadIntrinsics(rootDir + "data/aria_talebizadeh_eyeblink/camera/c00_color_intrinsic.txt"))
    {
        std::cout << "Loaded camera intrinsics:" << std::endl;
        std::cout << "camera matrix:\n"
                  << ih.getCameraMatrix() << std::endl;
        std::cout << ih.getDistCoeffs().size() << " distortion coefficients:\n"
                  << ih.getDistCoeffs() << std::endl;
    }

    cv::Mat distorted = ih.getCurrentColorFrame();
    cv::Mat undistorted;
    ih.undistortImage(distorted, undistorted);

    // cv::imshow("Distorted", distorted);
    // cv::imshow("Undistorted", undistorted);
    // cv::waitKey(0);

    // generate Pointcloude and save as sample_pc.ply

    pcl::PointCloud<pcl::PointXYZRGB>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZRGB>());

    ih.getColoredPointCloud(cloud);

    if (pcl::io::savePLYFileBinary("sample_pc.ply", *cloud) == 0)
    {
        std::cout << "sample_pc.ply" << std::endl;
    }
    else
    {
        std::cerr << "Failed to save colored point cloud!" << std::endl;
    }

    // viewPointcloud(cloud);

    // cv::imwrite("../output/distorted.png", distorted);
    // cv::imwrite("../output/undistorted.png", undistorted);
}