#include <iostream>
#include <chrono>
#include <fstream>
#include <sstream>
#include <vector>
#include <filesystem>
#include <boost/algorithm/string.hpp>
#include <pcl/io/ply_io.h>
#include <pcl/point_types.h>

namespace fs = std::filesystem;

// OpenCV
#include <opencv2/opencv.hpp>

// dlib
// #include <dlib/image_processing.h>
// #include <dlib/image_io.h>
// #include <dlib/image_processing/frontal_face_detector.h>
// #include <dlib/image_processing/render_face_detections.h>

// #include <dlib/image_io.h>
// #include <dlib/opencv/cv_image.h>
// #include <dlib/gui_widgets.h>

class ImageHandler 
{
    public:

        bool nextFrame();
        bool loadIntrinsics(std::string path);
        bool loadExtrinsics(std::string path);
        
        bool setDirectory(std::string);
        void setColorDirectory(std::string path) { colorDirectory = path; }
        void setDepthDirectory(std::string path) { depthDirectory = path; }
        std::string getColorDirectory() { return colorDirectory; }
        std::string getDepthDirectory() { return depthDirectory; }
        cv::Mat getCameraMatrix() { return cameraMatrix; }
        cv::Mat getDistCoeffs() { return distCoeffs; }
        cv::Mat getExtrinsics() { return extrinsics; }
        cv::Mat getCurrentColorFrame() { return currentColorImage; }
        cv::Mat getCurrentDepthFrame() { return currentDepthImage; }
        bool getColoredPointCloud(pcl::PointCloud<pcl::PointXYZRGB>::Ptr& cloud, float maxDepth = 0.6);
        cv::Vec3f projectToCameraSpace(int u, int v, float z);

    private:
        std::string colorDirectory, depthDirectory;
        cv::Mat cameraMatrix, distCoeffs, extrinsics;
        cv::Mat currentColorImage, currentDepthImage;
        std::vector<std::string> colorImages, depthImages;

        bool validState = true;
        int currentIndex = -1;

};