#include "ImageHandler.h"
#include "cnpy.h"

#include <iostream>
#include <chrono>
#include <fstream>
#include <sstream>
#include <vector>
#include <filesystem>
#include <boost/algorithm/string.hpp>
#include <boost/filesystem.hpp>
#include <cstdint>

namespace fs = std::filesystem;

// OpenCV
#include <opencv2/opencv.hpp>

// Point cloud
#include <pcl/io/ply_io.h>
#include <pcl/point_types.h>
#include <pcl/features/normal_3d.h>
#include <pcl/search/kdtree.h>


namespace fs = std::filesystem;

void ImageHandler::resetDirectory()
{
    currentIndex = -1;
    currentColorImage = cv::Mat();
    currentDepthImage = cv::Mat();
}

bool ImageHandler::loadIntrinsics(std::string path)
{
    // Load parameters from file
    std::ifstream file(path);
    std::string line;
    std::getline(file, line);

    std::vector<std::string> vals;
    boost::split(vals, line, boost::is_any_of(" "));
    std::vector<float> params;
    for (std::string s : vals)
    {
        if (s.empty())
            continue; // Skip empty strings
        params.push_back(std::stod(s));
    }

    if (params.size() < 4)
    {
        std::cerr << "Invalid parameters in file.\n";
        return false;
    }

    cx = params[0];
    cy = params[1];
    fx = params[2];
    fy = params[3];

    cameraMatrix = (cv::Mat_<float>(3, 3) << fx, 0, cx,
                    0, fy, cy,
                    0, 0, 1);

    std::vector<float> coeffs(params.begin() + 4, params.begin() + 12);
    distCoeffs = cv::Mat(coeffs);

    return true;
}

// constexpr int NUM_LANDMARKS_68 = 68;

// std::vector<std::vector<int64_t>> ImageHandler::extract_68_from_98_rows(const std::vector<std::vector<int64_t>>& landmarks_98_vec) {

//     const int mapping[NUM_LANDMARKS_68] = {
//         0, 2, 4, 5, 7, 9, 12, 14, 16, 18,
//         20, 22, 24, 26, 28, 30, 32, 33, 41, 35,
//         36, 38, 50, 43, 44, 47, 46, 51, 52, 53,
//         54, 55, 56, 57, 58, 59, 60, 67, 96, 64,
//         65, 66, 68, 97, 71, 72, 73, 74, 76, 77,
//         79, 80, 81, 92, 25, 83, 84, 85, 86, 87,
//         88, 78, 90, 91, 82, 93, 94, 95
//     };

//     std::vector<std::vector<int64_t>> extracted;

//     for (int i = 0; i < NUM_LANDMARKS_68; ++i) {
//         int idx = mapping[i];
//         if (idx >= 0 && idx < static_cast<int>(landmarks_98_vec.size())) {
//             extracted.push_back(landmarks_98_vec[idx]);
//         } else {
//             // Fallback in case of out-of-bounds index
//             extracted.push_back({-1, -1});
//         }
//     }

//     return extracted;
// }

std::vector<std::vector<int64_t>> ImageHandler::loadNpy(std::string path)
{
    cnpy::NpyArray arr = cnpy::npy_load(path);
    int64_t *data = arr.data<int64_t>();

    size_t rows = arr.shape[0];
    size_t cols = arr.shape[1];

    std::vector<std::vector<int64_t>> landmarks(rows, std::vector<int64_t>(cols));

    for (size_t i = 0; i < rows; ++i)
    {
        for (size_t j = 0; j < cols; ++j)
        {
            landmarks[i][j] = data[i * cols + j];
        }
    }
    return landmarks;
}

bool getImageList(std::string path, std::vector<std::string> &imagePaths)
{
    if (!fs::is_directory(path))
    {
        std::cerr << "Error: " << path << " is not a valid directory." << std::endl;
        return false;
    }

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
    std::sort(images.begin(), images.end());

    if (images.empty())
    {
        std::cerr << "No image frames found in the specified directory." << std::endl;
        return false;
    }
    

    imagePaths = images;

    return true;
}


bool ImageHandler::setDirectory(std::string path)
{
    return setDirectory(path, path + "/color/PIPnet_landmarks");
}



const Eigen::Matrix3f& ImageHandler::getCameraMatrixEigen() 
{
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            eigenCameraMatrix(r, c) = cameraMatrix.at<float>(r, c);
        }
    }
    return eigenCameraMatrix;
}

bool ImageHandler::setDirectory(std::string path, std::string landmarkPath)
{
    std::string colorPath = path + "/color";
    std::string depthPath = path + "/depth";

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

    if (!fs::is_directory(landmarkPath))
    {
        std::cerr << "Error: " << landmarkPath << " is not a valid directory." << std::endl;
        return false;
    }

    std::vector<std::string> colImgs, depthImgs, landmarkFls;
    std::unordered_map<std::string, std::string> cs;

    for (const auto &entry : fs::directory_iterator(colorPath))
    {
        if (entry.is_regular_file())
        {
            std::string filename = entry.path().filename().string();
            cs[filename] = entry.path();
        }
    }

    // check if matching depth filename exists
    for (const auto &entry : fs::directory_iterator(depthPath))
    {
        if (entry.is_regular_file())
        {
            std::string filename = entry.path().filename().string();
            auto it = cs.find(filename);
            if (it != cs.end())
            {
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
        std::cerr << "No image pairs found." << std::endl;
        return false;
    }

    // --------- Match landmarks by stem ---------
    std::unordered_map<std::string, std::string> landmarkMap;
    for (const auto &entry : fs::directory_iterator(landmarkPath))
    {
        if (entry.is_regular_file())
        {
            std::string stem = entry.path().stem().string(); // base filename
            landmarkMap[stem] = entry.path().string();       // map: stem -> full path
        }
    }

    // Match landmark files to color-depth pairs
    landmarkFls.clear(); // ensure empty before filling
    for (const auto &colorImg : colImgs)
    {
        std::string stem = fs::path(colorImg).stem().string();
        if (landmarkMap.find(stem) != landmarkMap.end())
        {
            landmarkFls.push_back(landmarkMap[stem]);
        }
        else
        {
            landmarkFls.push_back(""); // or handle missing landmark file
            std::cerr << "Warning: No landmark file found for " << stem << std::endl;
        }
    }

    if (colImgs.size() != landmarkFls.size())
    {
        std::cerr << "Warning: Mismatch in color-depth and landmark files." << std::endl;
    }

    colorDirectory = colorPath;
    depthDirectory = depthPath;
    colorImages = colImgs;
    depthImages = depthImgs;
    landmarkFiles = landmarkFls;
    landmarkDirectory = landmarkPath;

    return loadFrame(0);
}

bool ImageHandler::loadFrame(size_t index)
{
    if (index >= colorImages.size() || index >= depthImages.size() || index >= landmarkFiles.size())
    {
        std::cerr << "Error: Index out of bounds." << std::endl;
        validState = false;
        return false;
    }

    currentColorImage = cv::imread(colorImages[index]);
    currentDepthImage = cv::imread(depthImages[index], cv::IMREAD_UNCHANGED);
    currentLandmarks = loadNpy(landmarkFiles[index]);
    currentIndex = static_cast<int>(index);

    return !currentColorImage.empty() && !currentDepthImage.empty() && !currentLandmarks.empty();
}

bool ImageHandler::nextFrame()
{
    return loadFrame(static_cast<size_t>(++currentIndex));
}

cv::Vec3f ImageHandler::projectToCameraSpace(int u, int v, float z)
{
    if (z <= 0.0f || std::isnan(z))
    {
        return cv::Vec3f(std::numeric_limits<float>::quiet_NaN(),
                         std::numeric_limits<float>::quiet_NaN(),
                         std::numeric_limits<float>::quiet_NaN());
    }

    static cv::Mat Kinv = cameraMatrix.inv(); // Cached for performance
    cv::Mat pixelCoord = (cv::Mat_<float>(3, 1) << u, v, 1.0f);
    cv::Mat camMat = Kinv * pixelCoord * z;
    return cv::Vec3f(camMat.at<float>(0), camMat.at<float>(1), camMat.at<float>(2));
}

cv::Point2f ImageHandler::projectToImageSpace(const cv::Vec3f &camCoord)
{
    if (std::isnan(camCoord[0]) || std::isnan(camCoord[1]) || std::isnan(camCoord[2]) || camCoord[2] <= 0)
    {
        std::cerr << "Invalid point in camera space: " << camCoord << std::endl;
        return cv::Point2f(-1, -1); // Invalid point
    }

    float u = fx * camCoord[0] / camCoord[2] + cx;
    float v = fy * camCoord[1] / camCoord[2] + cy;

    return cv::Point2f(u, v);
}

bool ImageHandler::getColoredPointCloud(pcl::PointCloud<pcl::PointXYZRGB>::Ptr &cloud, float maxDepth)
{
    cv::Mat depthmap = getCurrentDepthFrame();
    cv::Mat color = getCurrentColorFrame();

    if (depthmap.empty() || color.empty())
    {
        std::cerr << "Failed to load depth or color map!" << std::endl;
        return false;
    }

    if (depthmap.type() == CV_16U)
    {
        depthmap.convertTo(depthmap, CV_32F /*, 0.001*/); // mm to meters
    }

    if (color.size() != depthmap.size())
    {
        std::cerr << "Color and depth map size mismatch!" << std::endl;
        return false;
    }

    for (int v = 0; v < depthmap.rows; ++v)
    {
        for (int u = 0; u < depthmap.cols; ++u)
        {
            float z = depthmap.at<float>(v, u);
            if (z > maxDepth)
                continue;

            cv::Vec3f camCoord = projectToCameraSpace(u, v, z);
            if (std::isnan(camCoord[0]))
                continue; // skip invalid projection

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


bool ImageHandler::getUncoloredPointCloudAsEigen(std::vector<Eigen::Vector3f>& points, float maxDepth)
{
    pcl::PointCloud<pcl::PointXYZRGB>::Ptr coloredCloud(new pcl::PointCloud<pcl::PointXYZRGB>());

    if (!getColoredPointCloud(coloredCloud, maxDepth))
    {
        std::cerr << "Failed to get colored point cloud." << std::endl;
        return false;
    }

    points.clear();
    points.reserve(coloredCloud->points.size());

    for (const auto& pt : coloredCloud->points)
    {
        points.emplace_back(pt.x, pt.y, pt.z);
    }

    return true;
}


bool ImageHandler::computeNormalsFromColoredPointCloud(pcl::PointCloud<pcl::Normal>::Ptr& normalsOut, float maxDepth)
{
    // Step 1: Get RGB cloud
    pcl::PointCloud<pcl::PointXYZRGB>::Ptr rgbCloud(new pcl::PointCloud<pcl::PointXYZRGB>());
    if (!getColoredPointCloud(rgbCloud, maxDepth)) {
        std::cerr << "Failed to get colored point cloud." << std::endl;
        return false;
    }

    if (rgbCloud->empty()) {
        std::cerr << "RGB point cloud is empty." << std::endl;
        return false;
    }

    // Step 2: Convert to PointXYZ
    pcl::PointCloud<pcl::PointXYZ>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZ>());
    cloud->reserve(rgbCloud->size());

    for (const auto& pt : rgbCloud->points) {
        cloud->points.emplace_back(pt.x, pt.y, pt.z);
    }

    cloud->width = static_cast<uint32_t>(cloud->points.size());
    cloud->height = 1;
    cloud->is_dense = false;

    std::cout << "Loaded point cloud with " << cloud->size() << " points." << std::endl;

    // Step 3: Estimate normals
    normalsOut.reset(new pcl::PointCloud<pcl::Normal>);
    pcl::NormalEstimation<pcl::PointXYZ, pcl::Normal> ne;
    ne.setInputCloud(cloud);

    pcl::search::KdTree<pcl::PointXYZ>::Ptr tree(new pcl::search::KdTree<pcl::PointXYZ>);
    ne.setSearchMethod(tree);
    ne.setRadiusSearch(6.0); // adjustable parameter

    ne.compute(*normalsOut);

    // Step 4: Count valid normals
    int validNormals = 0;
    for (const auto& n : normalsOut->points) {
        if (pcl::isFinite(n)) validNormals++;
    }

    std::cout << "Computed normals: " << validNormals << " / " << normalsOut->size() << std::endl;

    return validNormals > 0;
}

bool ImageHandler::getNormalsAsEigenVectors(std::vector<Eigen::Vector3f>* normalsOut, float maxDepth)
{
    if (!normalsOut) {
        std::cerr << "[getNormalsAsEigenVectors] Output pointer is null." << std::endl;
        return false;
    }

    pcl::PointCloud<pcl::Normal>::Ptr pclNormals(new pcl::PointCloud<pcl::Normal>());
    if (!computeNormalsFromColoredPointCloud(pclNormals, maxDepth)) {
        std::cerr << "[getNormalsAsEigenVectors] Failed to compute PCL normals." << std::endl;
        return false;
    }

    normalsOut->clear();
    normalsOut->reserve(pclNormals->size());

    for (const auto& n : pclNormals->points) {
        if (pcl::isFinite(n)) {
            normalsOut->emplace_back(n.normal_x, n.normal_y, n.normal_z);
        } else {
            normalsOut->emplace_back(Eigen::Vector3f::Constant(std::numeric_limits<float>::quiet_NaN()));
        }
    }

    return true;
}



bool ImageHandler::getLandmarkPointCloud(pcl::PointCloud<pcl::PointXYZ>::Ptr &landmarkCloud)
{
    cv::Mat depthmap = getCurrentDepthFrame();
    if (depthmap.empty())
    {
        std::cerr << "Depth map is empty!" << std::endl;
        return false;
    }

    if (depthmap.type() == CV_16U)
    {
        depthmap.convertTo(depthmap, CV_32F);
    }

    landmarkCloud->clear(); // make sure it's empty

    float globalDepthSum = 0.0f;
    int globalValidDepthCount = 0;

    for (const auto &lm : getCurrentLandmarks())
    {
        int u = static_cast<int>(lm[0]);
        int v = static_cast<int>(lm[1]);

        pcl::PointXYZ pt;

        if (u >= 0 && v >= 0 && u < depthmap.cols && v < depthmap.rows)
        {
            float z = depthmap.at<float>(v, u);
            cv::Vec3f camCoord = projectToCameraSpace(u, v, z);

            if (!std::isnan(camCoord[0]))
            {
                // Valid depth and projection
                pt.x = camCoord[0];
                pt.y = camCoord[1];
                pt.z = camCoord[2];
                landmarkCloud->points.push_back(pt);

                globalDepthSum += z;
                ++globalValidDepthCount;
                continue;
            }
        }

        // Depth is invalid → use local neighborhood mean depth as fallback
        float fallbackZ = 0.0f;
        int count = 0;
        int radius = 2; // 5x5 neighborhood

        for (int dy = -radius; dy <= radius; ++dy)
        {
            for (int dx = -radius; dx <= radius; ++dx)
            {
                int uu = u + dx;
                int vv = v + dy;
                if (uu >= 0 && vv >= 0 && uu < depthmap.cols && vv < depthmap.rows)
                {
                    float neighborZ = depthmap.at<float>(vv, uu);
                    if (!std::isnan(neighborZ) && neighborZ > 0.0f)
                    {
                        fallbackZ += neighborZ;
                        ++count;
                    }
                }
            }
        }

        if (count > 0)
        {
            fallbackZ /= count;
        }
        else
        {
            fallbackZ = (globalValidDepthCount > 0)
                            ? (globalDepthSum / globalValidDepthCount)
                            : 1.0f; // default fallback
        }

        // Project fallbackZ
        cv::Vec3f fallbackCoord = projectToCameraSpace(u, v, fallbackZ);
        pt.x = fallbackCoord[0];
        pt.y = fallbackCoord[1];
        pt.z = fallbackCoord[2];

        landmarkCloud->points.push_back(pt);
    }

    landmarkCloud->width = landmarkCloud->points.size();
    landmarkCloud->height = 1;
    landmarkCloud->is_dense = false;

    return !landmarkCloud->empty();
}





bool ImageHandler::getLandmarksAsEigenVectors(std::vector<Eigen::Vector3f>& outputPoints)
{
    pcl::PointCloud<pcl::PointXYZ>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZ>);

    if (!getLandmarkPointCloud(cloud))
    {
        return false;
    }

    outputPoints.clear();
    outputPoints.reserve(cloud->size());

    for (const auto &pt : cloud->points)
    {
        outputPoints.emplace_back(pt.x, pt.y, pt.z);
    }

    return true;
}

bool ImageHandler::pointcloudFromVector(const std::vector<Eigen::Vector3f> &points, pcl::PointCloud<pcl::PointXYZ>::Ptr &cloud)
{
    if (points.empty())
    {
        std::cerr << "Error: No points provided for point cloud." << std::endl;
        return false;
    }

    cloud->clear();
    cloud->reserve(points.size());

    for (const auto &pt : points)
    {
        pcl::PointXYZ p;
        p.x = pt(0);
        p.y = pt(1);
        p.z = pt(2);
        cloud->points.push_back(p);
    }

    cloud->width = static_cast<uint32_t>(cloud->points.size());
    cloud->height = 1;
    cloud->is_dense = false;

    return true;
}

bool ImageHandler::saveCombinedPointCloud(pcl::PointCloud<pcl::PointXYZRGB>::Ptr &combinedCloud,
                                          bool includeLandmarks,
                                          int landmarkSize,
                                          const std::string &outputFilename)
{
    combinedCloud->clear();

    // 1. Add landmarks first (so they are not hidden by scene)
    if (includeLandmarks)
    {
        pcl::PointCloud<pcl::PointXYZ>::Ptr landmarkCloud(new pcl::PointCloud<pcl::PointXYZ>);
        if (!getLandmarkPointCloud(landmarkCloud))
        {
            std::cerr << "Warning: No valid landmark points found.\n";
        }
        else
        {
            cv::Scalar landmarkColor(0, 255, 0); // green in RGB

            for (const auto &pt : landmarkCloud->points)
            {
                for (int i = 0; i < landmarkSize; ++i)
                {
                    pcl::PointXYZRGB p;
                    p.x = pt.x;
                    p.y = pt.y;
                    p.z = pt.z;
                    p.r = static_cast<uint8_t>(landmarkColor[2]);
                    p.g = static_cast<uint8_t>(landmarkColor[1]);
                    p.b = static_cast<uint8_t>(landmarkColor[0]);
                    combinedCloud->points.push_back(p);
                }
            }
        }
    }

    // 2. Then add the full colored scene
    pcl::PointCloud<pcl::PointXYZRGB>::Ptr baseCloud(new pcl::PointCloud<pcl::PointXYZRGB>);
    if (!getColoredPointCloud(baseCloud))
    {
        std::cerr << "Failed to get base colored point cloud.\n";
        return false;
    }

    *combinedCloud += *baseCloud; // append base scene

    combinedCloud->width = combinedCloud->points.size();
    combinedCloud->height = 1;
    combinedCloud->is_dense = false;

    if (pcl::io::savePLYFileBinary(outputFilename, *combinedCloud) == 0)
    {
        std::cout << "Saved combined point cloud to " << outputFilename << std::endl;
        return true;
    }
    else
    {
        std::cerr << "Failed to save point cloud to " << outputFilename << std::endl;
        return false;
    }
}

bool ImageHandler::loadLandmarks(Eigen::MatrixXf &landmark_matrix)
{

    landmark_matrix = Eigen::MatrixXf::Zero(dataset_indices.size(), 3);

    pcl::PointCloud<pcl::PointXYZ>::Ptr landmark_pointcloud(new pcl::PointCloud<pcl::PointXYZ>);
    if (!getLandmarkPointCloud(landmark_pointcloud))
    {
        std::cerr << "Error: Could not get landmark point cloud." << std::endl;
        return false;
    }

    for (size_t i = 0; i < dataset_indices.size(); ++i)
    {
        if (i >= dataset_indices.size())
        {
            std::cerr << "Error: Index out of bounds for dataset_indices." << std::endl;
            return false;
        }
        landmark_matrix(i, 0) = landmark_pointcloud->points[dataset_indices[i]].x;
        landmark_matrix(i, 1) = landmark_pointcloud->points[dataset_indices[i]].y;
        landmark_matrix(i, 2) = landmark_pointcloud->points[dataset_indices[i]].z;
    }

    return true;
}


