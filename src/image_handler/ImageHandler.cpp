#include "ImageHandler.h"

#include <iostream>
#include <chrono>
#include <fstream>
#include <sstream>
#include <vector>
#include <filesystem>
#include <boost/algorithm/string.hpp>
#include <boost/filesystem.hpp>


namespace fs = std::filesystem;

// OpenCV
#include <opencv2/opencv.hpp>

// dlib
#include <dlib/image_processing.h>
#include <dlib/image_io.h>
#include <dlib/image_processing/frontal_face_detector.h>
#include <dlib/image_processing/render_face_detections.h>

#include <dlib/image_io.h>
#include <dlib/opencv/cv_image.h>
#include <dlib/gui_widgets.h>

//Point cloud
#include <pcl/io/ply_io.h>
#include <pcl/point_types.h>

/** TODO: Does not properly load in intrinsics yet :/ */
bool ImageHandler::loadIntrinsics(std::string path)
{
    // Load parameters from file
    std::ifstream file(path);
    std::string line;
    std::getline(file, line);

    std::vector<std::string> vals;
    boost::split(vals, line, boost::is_any_of(" "));
    std::vector<float> params;
    for(std::string s : vals)
    {
        params.push_back(std::stod(s));
    }


    std::cout << "Number of params in intrinsics file: " << params.size() << std::endl;

    if (params.size() < 4)
    {
        std::cerr << "Invalid parameters in file.\n";
        return false;
    }

    float cx = params[0], cy = params[1];
    float fx = params[2], fy = params[3];

    cameraMatrix = (cv::Mat_<float>(3, 3) << 
                    fx, 0, cx,
                    0, fy, cy,
                    0, 0, 1);

    // std::vector<double> distCoeffsVec(params.begin() + 4, params.begin() + 9);
    std::vector<float> coeffs(params.begin() + 4, params.begin() + 12);
    distCoeffs = cv::Mat(coeffs);

    return true;
}

bool getImageList(std::string path, std::vector<std::string>& imagePaths)
{

    // Validate folder
    if (!fs::is_directory(path))
    {
        std::cerr << "Error: " << path << " is not a valid directory." << std::endl;
        return false;
    }

    // List and sort image files
    std::vector<std::string> images;
    for (const auto &entry : fs::directory_iterator(path))
    {
        std::string ext = entry.path().extension().string();
        std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
        if (ext == ".jpg" || ext == ".jpeg" || ext == ".png")
        {
            images.push_back(entry.path().string());
        }
    }
    
    if (images.empty())
    {
        std::cerr << "No image frames found in the specified directory." << std::endl;
        return false;
    }

    std::sort(images.begin(), images.end());

    imagePaths = images;

    return true;
}


bool ImageHandler::setDirectory(std::string path) 
{
    std::string colorPath = path + "/color";
    std::string depthPath = path + "/depth";

    // Validate folders
    if (!fs::is_directory(colorPath))
    {
        std::cerr << "Error: " << colorPath << " is not a valid directory." << std::endl;
        return false;
    }
    
    if (!fs::is_directory(depthPath))
    {
        std::cerr << "Error: " << depthPath << " is not a valid directory." << std::endl;
        return false;
    }

    auto colorIterator = fs::directory_iterator(colorPath);
    auto depthIterator = fs::directory_iterator(depthPath);

    std::vector<std::string> colImgs, depthImgs;
    std::unordered_map<std::string, std::string> cs;

    // collect color filenames
    for (const auto& entry : fs::directory_iterator(colorPath)) {
        if (entry.is_regular_file()) {
            std::string filename = entry.path().filename().string();
            cs[filename] = entry.path();
        }
    }

    // check if matching depth filename exists
    for (const auto& entry : fs::directory_iterator(depthPath)) {
        if (entry.is_regular_file()) {
            std::string filename = entry.path().filename().string();
            auto it = cs.find(filename);
            if (it != cs.end()) {
                // insert every matching pair
                colImgs.push_back(it->second);
                depthImgs.push_back(entry.path());
            }
        }
    }
    
    // sort images lexicographically
    std::sort(colImgs.begin(), colImgs.end());
    std::sort(depthImgs.begin(), depthImgs.end());

    if (colImgs.empty() || depthImgs.empty())
    {
        std::cerr << "No image pairs found."  << std::endl;
        return false;
    }

    // update values in class
    colorDirectory = colorPath;
    depthDirectory = depthPath;
    colorImages = colImgs;
    depthImages = depthImgs;

    std::cout << colorImages.size() << std::endl;
    
    currentColorImage = cv::imread(colorImages[0]);
    currentDepthImage = cv::imread(depthImages[0]);

    currentIndex = -1;
    nextFrame();
    return true;
}


bool ImageHandler::nextFrame()
{
    if (static_cast<size_t>(currentIndex + 1) >= colorImages.size())
    {
        return false;
    }
    ++currentIndex;
    currentColorImage = cv::imread(colorImages[currentIndex]);
    currentDepthImage = cv::imread(depthImages[currentIndex], cv::IMREAD_UNCHANGED);
    return true;
}


cv::Vec3f ImageHandler::projectToCameraSpace(int u, int v, float z)
{
    if (z <= 0.0f || std::isnan(z)) {
        return cv::Vec3f(std::numeric_limits<float>::quiet_NaN(),
                         std::numeric_limits<float>::quiet_NaN(),
                         std::numeric_limits<float>::quiet_NaN());
    }

    static cv::Mat Kinv = cameraMatrix.inv(); // Cached for performance
    cv::Mat pixelCoord = (cv::Mat_<float>(3, 1) << u, v, 1.0f);
    cv::Mat camMat = Kinv * pixelCoord * z;
    return cv::Vec3f(camMat.at<float>(0), camMat.at<float>(1), camMat.at<float>(2));
}


bool ImageHandler::getColoredPointCloud(pcl::PointCloud<pcl::PointXYZRGB>::Ptr& cloud, float maxDepth)
{
    cv::Mat depthmap = getCurrentDepthFrame();
    cv::Mat color = getCurrentColorFrame();

    if (depthmap.empty() || color.empty()) {
        std::cerr << "Failed to load depth or color map!" << std::endl;
        return false;
    }

    if (depthmap.type() == CV_16U) {
        depthmap.convertTo(depthmap, CV_32F, 0.001); // mm to meters
    }

    if (color.size() != depthmap.size()) {
        std::cerr << "Color and depth map size mismatch!" << std::endl;
        return false;
    }

    for (int v = 0; v < depthmap.rows; ++v) {
        for (int u = 0; u < depthmap.cols; ++u) {
            float z = depthmap.at<float>(v, u);
            if (z > maxDepth) continue;

            cv::Vec3f camCoord = projectToCameraSpace(u, v, z);
            if (std::isnan(camCoord[0])) continue; // skip invalid projection

            pcl::PointXYZRGB pt;
            pt.x = camCoord[0];
            pt.y = camCoord[1];
            pt.z = camCoord[2];

            cv::Vec3b bgr = color.at<cv::Vec3b>(v, u);
            pt.b = bgr[0];
            pt.g = bgr[1];
            pt.r = bgr[2];

            cloud->points.push_back(pt);
        }
    }

    cloud->width = static_cast<uint32_t>(cloud->points.size());
    cloud->height = 1;
    cloud->is_dense = false;

    return true;
}
