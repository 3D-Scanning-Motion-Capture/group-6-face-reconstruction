#include "ImageHandler.h"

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

namespace fs = std::filesystem;

void viewPointcloud(pcl::PointCloud<pcl::PointXYZRGB>::Ptr cloud)
{
    pcl::visualization::CloudViewer viewer("Simple Cloud Viewer");
    viewer.showCloud(cloud);
    while (!viewer.wasStopped())
    {
    }
}

int main()
{
    ImageHandler ih;
    std::string rootDir = "../../../";
    std::string outputDir = rootDir + "output/";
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

    cv::Mat color = ih.getCurrentColorFrame().clone();
    cv::Mat textOverlay = ih.getCurrentColorFrame().clone();

    auto landmarks = ih.getCurrentLandmarks();
    for (int i = 0; i < landmarks.size(); ++i)
    {
        if (landmarks[i].size() < 2)
            continue; // skip invalid landmarks
        int u = static_cast<int>(landmarks[i][0]);
        int v = static_cast<int>(landmarks[i][1]);

        if (u >= 0 && v >= 0 && u < color.cols && v < color.rows)
        {
            cv::circle(color, cv::Point(u, v), 3, cv::Scalar(0, 0, 255), -1);
            cv::putText(color, std::to_string(i), cv::Point(u + 5, v + 5), cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 255, 0), 1);
            cv::putText(textOverlay, std::to_string(i), cv::Point(u + 5, v + 5), cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 255, 0), 1);
        }
    }

        std::cout << "Number of current landmarks: " << ih.getCurrentLandmarks().size() << std::endl;

        cv::imwrite(outputDir + "current_color_frame_with_landmarks.png", color);
        cv::imwrite(outputDir + "current_color_frame_with_landmarks_text.png", textOverlay);

        if (pcl::io::savePLYFileBinary(outputDir + "landmark_pointcloud.ply", *landmarkCloud) == 0)
        {
            std::cout << "landmark_pointcloud.ply" << std::endl;
        }
        else
        {
            std::cerr << "Failed to save colored point cloud!" << std::endl;
        }

        pcl::PointCloud<pcl::PointXYZRGB>::Ptr combined(new pcl::PointCloud<pcl::PointXYZRGB>);
        ih.saveCombinedPointCloud(combined, true, 50, outputDir + "point_cloud_with_landmarks.ply");


        pcl::PointCloud<pcl::PointXYZ>::Ptr manual_basel_landmark_cloud(new pcl::PointCloud<pcl::PointXYZ>());
        std::vector<Eigen::Vector3f> manual_landmarks = {
            {-41.648071, 32.799416, 88.017273},
            {-20.824818, 32.926373, 92.424164},
            {41.648071, 32.799416, 88.017281},
            {20.926489, 32.744114, 92.450417},
            {1.334116, 35.098789, 109.779655},
            {0.874343, 23.844509, 117.468620},
            {0.000000, 13.501712, 124.858978},
            {0.000000, 1.394950, 131.140274},
            {-17.997478, -38.589493, 100.440208},
            {17.997478, -38.589493, 100.440208},
            {0.000000, -9.937497, 117.977272},
            {-16.425879, -7.753315, 105.519272},
            {16.650314, -9.092429, 105.094551}
        };
        ImageHandler::pointcloudFromVector(manual_landmarks, manual_basel_landmark_cloud);
        pcl::io::savePLYFileBinary(outputDir + "manual_basel_landmark_cloud.ply", *manual_basel_landmark_cloud);
    }
