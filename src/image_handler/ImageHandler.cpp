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

/** TODO: Does not properly load in intrinsics yet :/ */
bool ImageHandler::loadIntrinsics(std::string path)
{
    // Load parameters from file
    std::ifstream file(path);
    std::string line;
    std::getline(file, line);

    std::vector<std::string> vals;
    boost::split(vals, line, boost::is_any_of(" "));
    std::vector<double> params;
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

    double cx = params[0], cy = params[1];
    double fx = params[2], fy = params[3];

    cameraMatrix = (cv::Mat_<double>(3, 3) << 
                    fx, 0, cx,
                    0, fy, cy,
                    0, 0, 1);

    // std::vector<double> distCoeffsVec(params.begin() + 4, params.begin() + 9);
    std::vector<double> coeffs(params.begin() + 4, params.begin() + 12);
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
    if(currentIndex + 1 >= colorImages.size()) 
    {
        return false;
    }
    ++currentIndex;
    currentColorImage = cv::imread(colorImages[currentIndex]);
    currentDepthImage = cv::imread(depthImages[currentIndex]);
    return true;
}

bool ImageHandler::undistortImage(cv::Mat src, cv::Mat& dst)
{
    cv::undistort(src, dst, cameraMatrix, distCoeffs);
    return true;
}