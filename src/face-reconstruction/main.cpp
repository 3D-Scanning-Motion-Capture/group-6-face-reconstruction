#include <iostream>
#include <opencv2/opencv.hpp>
#include "basel_face_model.h"
#include "procrustes.h"
#include "Eigen.h"
#include "../image_handler/ImageHandler.h"

// Camera intrinsics structure
struct CameraIntrinsics {
    double fx, fy, cx, cy;
    CameraIntrinsics(double fx, double fy, double cx, double cy) 
        : fx(fx), fy(fy), cx(cx), cy(cy) {}
};

int main(int, char *[])
{
    std::cout << "3D Face Reconstruction using Basel Face Model" << std::endl;
    std::cout << "=============================================" << std::endl;

    try
    {
        std::cout << "=============================================" << std::endl;
        std::cout << "--------------setting up dataset-------------" << std::endl;
        ImageHandler ih;
        std::string dataDir = "../../../data/aria_talebizadeh_smile";
        if (ih.setDirectory(dataDir))
        {
            std::cout << "Loaded dataset at " << dataDir << std::endl;
            std::cout << "Found " << ih.getColorPaths().size() << " color images." << std::endl;
            std::cout << "Found " << ih.getDepthPaths().size() << " depth images." << std::endl;
        }
        if (ih.loadIntrinsics(dataDir + "/camera/c00_color_intrinsic.txt"))
        {
            std::cout << "Loaded camera intrinsics:" << std::endl;
            std::cout << ih.getCameraMatrix() << std::endl;
            std::cout << "fx: " << ih.fx << ", fy: " << ih.fy << ", cx: " << ih.cx << ", cy: " << ih.cy << std::endl;
        }
        std::cout << "---------------------------------------------" << std::endl;

        // ### EXAMPLE LOOP FOR HOW TO USE IMAGE HANDLER ###
        
        // int count = 0;
        // // example loop over all dataset images
        // while (ih.nextFrame())
        // {
        //     auto col = ih.getCurrentColorFrame();
        //     auto dep = ih.getCurrentDepthFrame();
        //     pcl::PointCloud<pcl::PointXYZRGB>::Ptr pc(new pcl::PointCloud<pcl::PointXYZRGB>());
        //     ih.getColoredPointCloud(pc);
        //     // DO SOMETHING
        //     count++;
        // }
        // std::cout << "\nLooped over " << count << " frames." << std::endl;
        // ih.resetDirectory();

        // Initialize Basel Face Model
        std::cout << "1. Initializing Basel Face Model..." << std::endl;
        BaselFaceModel face_model;
        if (!face_model.loadModel("../../../data"))
        {
            std::cerr << "Error: Could not load Basel Face Model from ../data" << std::endl;
            return -1;
        }

        // TODO: Load the Basel Face Model Landmarks from data/bfm_landmark_3d.txt
        std::cout << "2. Loading Basel Face Model Landmarks in 3D..." << std::endl;
        std::cout << "Loaded Landmarks are under data/landmarks_68_points.ply" << std::endl;

        // Use current frame from Aria dataset
        std::cout << "3. Using current Aria frame..." << std::endl;
        cv::Mat target_image = ih.getCurrentColorFrame();

        if (target_image.empty())
        {
            std::cerr << "Error: Could not load current color frame from Aria dataset" << std::endl;
            return -1;
        }
        
        std::cout << "Image size: " << target_image.cols << "x" << target_image.rows << std::endl;

        // Load real landmarks from Aria dataset
        std::cout << "4. Loading facial landmarks from Aria dataset..." << std::endl;
        std::vector<cv::Point2f> landmarks_2d;
        std::vector<int> landmark_indices;
        
        auto current_landmarks = ih.getCurrentLandmarks();
        if (current_landmarks.empty())
        {
            std::cerr << "Error: No landmarks found in current frame" << std::endl;
            return -1;
        }
        
        std::cout << "Found " << current_landmarks.size() << " landmarks" << std::endl;
        
        // Convert landmarks to cv::Point2f and create indices
        for (size_t i = 0; i < current_landmarks.size(); ++i)
        {
            if (current_landmarks[i].size() >= 2)
            {
                landmarks_2d.push_back(cv::Point2f(
                    static_cast<float>(current_landmarks[i][0]),
                    static_cast<float>(current_landmarks[i][1])
                ));
                landmark_indices.push_back(static_cast<int>(i));
            }
        }

        // Get 3D landmarks from depth data for better alignment
        std::cout << " 5. Computing 3D landmark positions from depth data..." << std::endl;
        pcl::PointCloud<pcl::PointXYZ>::Ptr landmark_3d_cloud(new pcl::PointCloud<pcl::PointXYZ>());
        if (ih.getLandmarkPointCloud(landmark_3d_cloud))
        {
            std::cout << "Successfully computed " << landmark_3d_cloud->size() << " 3D landmark points" << std::endl;
        }
        else
        {
            std::cout << "Warning: Could not compute 3D landmarks from depth, using 2D only" << std::endl;
        }

        // Initialize camera intrinsics
        std::cout << "6. Setting up camera intrinsics..." << std::endl;
        CameraIntrinsics cam_intrinsics(ih.fx, ih.fy, ih.cx, ih.cy);
        std::cout << "Camera intrinsics: fx=" << cam_intrinsics.fx << ", fy=" << cam_intrinsics.fy 
                  << ", cx=" << cam_intrinsics.cx << ", cy=" << cam_intrinsics.cy << std::endl;

        // Initialize optimization parameters
        std::cout << "7. Initializing optimization parameters..." << std::endl;
        //OptimizationParameters opt_params(99, 99);

        std::cout << "8. Setting up energy functions in progress" << std::endl;

        // Configure optimization
        // std::cout << "8. Starting optimization in progress" << std::endl;

        // std::cout << "\n9. Optimization Results in progress" << std::endl;

    }
    catch (const std::exception &e)
    {
        std::cerr << "Error: " << e.what() << std::endl;
        return -1;
    }

    return 0;
}