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
        bool setDirectory(std::string path, std::string landmarkPath); 
        void setColorDirectory(std::string path) { colorDirectory = path; }
        void setDepthDirectory(std::string path) { depthDirectory = path; }
        std::string getColorDirectory() { return colorDirectory; }
        std::string getDepthDirectory() { return depthDirectory; }
        cv::Mat getCameraMatrix() { return cameraMatrix; }
        cv::Mat getDistCoeffs() { return distCoeffs; }
        cv::Mat getExtrinsics() { return extrinsics; }
        cv::Mat getCurrentColorFrame() { return currentColorImage; }
        cv::Mat getCurrentDepthFrame() { return currentDepthImage; }
        std::vector<std::vector<int64_t>> getCurrentLandmarks() { return currentLandmarks; }
        bool getColoredPointCloud(pcl::PointCloud<pcl::PointXYZRGB>::Ptr& cloud, float maxDepth = 0.6);
        bool getLandmarkPointCloud(pcl::PointCloud<pcl::PointXYZ>::Ptr& landmarkCloud);
        cv::Vec3f projectToCameraSpace(int u, int v, float z);
        std::vector<std::vector<int64_t>> loadNpy(std::string path);
        bool saveCombinedPointCloud(pcl::PointCloud<pcl::PointXYZRGB>::Ptr& combinedCloud,bool includeLandmarks,int landmarkSize, const std::string& outputFilename);

    private:
        std::string colorDirectory, depthDirectory, landmarkDirectory;
        cv::Mat cameraMatrix, distCoeffs, extrinsics;
        cv::Mat currentColorImage, currentDepthImage;
        std::vector<std::vector<int64_t>> currentLandmarks;
        std::vector<std::string> colorImages, depthImages, landmarkFiles;

        bool validState = true;
        int currentIndex = -1;

};