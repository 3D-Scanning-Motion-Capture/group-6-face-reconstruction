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

class ImageHandler 
{
    public:

        static bool getImageList(std::string path, std::vector<std::string>& imagePaths);
        static bool pointcloudFromVector(const std::vector<Eigen::Vector3f>& points, pcl::PointCloud<pcl::PointXYZ>::Ptr& cloud);

        bool nextFrame();
        bool loadIntrinsics(std::string path);

        bool setDirectory(std::string);
        bool setDirectory(std::string path, std::string landmarkPath); 
        void setColorDirectory(std::string path) { colorDirectory = path; }
        void setDepthDirectory(std::string path) { depthDirectory = path; }
        const std::string getColorDirectory() { return colorDirectory; }
        const std::string getDepthDirectory() { return depthDirectory; }
        std::vector<std::string> getColorPaths() { return colorImages; }
        std::vector<std::string> getDepthPaths() { return depthImages; }
        const cv::Mat getCameraMatrix() { return cameraMatrix; }
        const cv::Mat getCurrentColorFrame() { return currentColorImage; }
        const cv::Mat getCurrentDepthFrame() { return currentDepthImage; }
        
        // Camera intrinsic parameters
        float fx, fy, cx, cy;
        
        int getCurrentIndex() { return currentIndex; }
        std::vector<std::vector<int64_t>> getCurrentLandmarks() { return currentLandmarks; }
        bool getColoredPointCloud(pcl::PointCloud<pcl::PointXYZRGB>::Ptr& cloud, float maxDepth = 0.6);
        bool getLandmarkPointCloud(pcl::PointCloud<pcl::PointXYZ>::Ptr& landmarkCloud);
        bool getLandmarksAsEigenVectors(std::vector<Eigen::Vector3f>* outputPoints);
        cv::Vec3f projectToCameraSpace(int u, int v, float z);
        cv::Point2f projectToImageSpace(const cv::Vec3f& camCoord);
        std::vector<std::vector<int64_t>> loadNpy(std::string path);
        std::vector<std::vector<int64_t>> extract_68_from_98_rows(const std::vector<std::vector<int64_t>>& landmarks_98_vec);
        bool saveCombinedPointCloud(pcl::PointCloud<pcl::PointXYZRGB>::Ptr& combinedCloud,bool includeLandmarks,int landmarkSize, const std::string& outputFilename);
        void resetDirectory();
        bool loadLandmarks(Eigen::MatrixXf &landmark_matrix);

        bool renderMeshToImage(const pcl::PolygonMesh& mesh, cv::Mat& outputImage, const cv::Mat& sourceImage);


        std::vector<size_t> dataset_indices= {
            33, 34, 41, 35, 40, 36, 39, 37, 38, 60, 61, 67, 62, 66, 63, 65, 64, 96, 
            46, 45, 47, 44, 48, 43, 49, 42, 50, 72, 71, 73, 70, 74, 69, 75, 68, 97, 
            51, 52, 53, 54, 57, 55, 56, 59, 58, 76, 88, 82, 92, 77, 89, 95, 87, 86, 
            85, 94, 84, 81, 91, 93, 83, 78, 79, 80, 90
        };

    private:
        std::string colorDirectory, depthDirectory, landmarkDirectory;
        cv::Mat cameraMatrix, distCoeffs, extrinsics;
        cv::Mat currentColorImage, currentDepthImage;
        std::vector<std::vector<int64_t>> currentLandmarks;
        std::vector<std::string> colorImages, depthImages, landmarkFiles;

        bool validState = true;
        int currentIndex = -1;

};