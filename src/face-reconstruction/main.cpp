#include <iostream>
#include <opencv2/opencv.hpp>
#include "basel_face_model.h"
#include "camera_model.h"
#include "energy_functions.h"
#include "optimization.h"
#include "procrustes.h"
#include "Eigen.h"
#include "../image_handler/ImageHandler.h"

int main(int argc, char *argv[])
{
    std::cout << "3D Face Reconstruction using Basel Face Model" << std::endl;
    std::cout << "=============================================" << std::endl;

    try
    {
        std::cout << "=============================================" << std::endl;
        std::cout << "--------------setting up dataset-------------" << std::endl;
        ImageHandler ih;
        std::string rootDir = "../../../";
        std::string dataDir = rootDir + "data/aria_talebizadeh_eyeblink";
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
        if (!face_model.loadModel("../data/basel_face_model.h5"))
        {
            std::cout << "Warning: Using dummy BFM data. For real reconstruction, "
                      << "download the Basel Face Model." << std::endl;
        }

        // Load target image
        std::string image_path = (argc > 1) ? argv[1] : "../data/arnold.png";
        std::cout << "2. Loading target image: " << image_path << std::endl;
        cv::Mat target_image = cv::imread(image_path);

        if (target_image.empty())
        {
            std::cerr << "Error: Could not load image " << image_path << std::endl;
            return -1;
        }

        // Initialize camera parameters
        // TODO: Adapt fully to ImageHandler
        std::cout << "3. Setting up camera model..." << std::endl;
        CameraParameters cam_params;
        cam_params.fx = ih.fx;
        cam_params.fy = ih.fy;
        cam_params.cx = ih.cx;
        cam_params.cy = ih.cy;

        // Initialize optimization parameters
        std::cout << "4. Initializing optimization parameters..." << std::endl;
        OptimizationParameters opt_params(199, 199); // BFM shape and color components
        opt_params.camera_params = cam_params;

        // Create dummy landmarks (in real application, use facial landmark detector)
        std::vector<cv::Point2f> landmarks_2d;
        std::vector<int> landmark_indices;

        // Add some dummy landmarks for demonstration
        for (int i = 0; i < 10; ++i)
        {

            landmarks_2d.push_back(cv::Point2f(
                target_image.cols * 0.3 + (i % 3) * 50,
                target_image.rows * 0.4 + (i / 3) * 30));
            landmark_indices.push_back(i * 1000); // Dummy indices
        }

        // Rigid alignment
        std::vector<Vector3f> modelLandmarks; // We want to find the transform to align the face model to the landmarks of our input data
        std::vector<Vector3f> dataLandmarks;  // -> modelLandmarks = sourcePoints, dataLandmarks = targetLandmarks
        // Eigen::Affine3f modelToDataTransform = Procrustes::getTransformation(modelLandmarks, dataLandmarks);
        // Procrustes::transformPoints()            // TODO: transform whole face model, not just landmarks
        // backproject onto image (?)

        std::cout << "5. Setting up energy functions..." << std::endl;
        EnergyFunctions energy_func(face_model, target_image);

        // Configure optimization
        std::cout << "6. Starting optimization..." << std::endl;
        OptimizationSettings opt_settings;
        opt_settings.max_iterations = 50;
        opt_settings.verbose = true;
        opt_settings.w_sparse = 10.0;
        opt_settings.w_reg = 0.01;

        GaussNewtonOptimizer optimizer(opt_settings);

        // Run optimization
        bool success = optimizer.optimize(opt_params, energy_func,
                                          landmarks_2d, landmark_indices);

        // Display results
        std::cout << "\n7. Optimization Results:" << std::endl;
        auto stats = optimizer.getStats();
        std::cout << "   Iterations: " << stats.iterations << std::endl;
        std::cout << "   Converged: " << (stats.converged ? "Yes" : "No") << std::endl;
        std::cout << "   Initial Energy: " << stats.initial_energy << std::endl;
        std::cout << "   Final Energy: " << stats.final_energy << std::endl;
        std::cout << "   Energy Reduction: "
                  << (stats.initial_energy - stats.final_energy) << std::endl;

        // Generate final 3D face
        std::cout << "\n8. Generating final 3D face model..." << std::endl;
        Eigen::MatrixXd final_face = face_model.generateFace(
            opt_params.shape_params, opt_params.color_params);

        std::cout << "Face reconstruction completed!" << std::endl;
        std::cout << "Shape parameters (first 10): ";
        for (int i = 0; i < std::min(10, (int)opt_params.shape_params.size()); ++i)
        {
            std::cout << opt_params.shape_params[i] << " ";
        }
        std::cout << std::endl;

        // Display target image with landmarks
        cv::Mat display_image = target_image.clone();
        for (const auto &pt : landmarks_2d)
        {
            cv::circle(display_image, pt, 3, cv::Scalar(0, 255, 0), -1);
        }
        if (cv::imwrite("original_landmarks.png", display_image))
        {
            std::cout << "Wrote landmark visualization to 'original_landmarks.png'";
        }
    }
    catch (const std::exception &e)
    {
        std::cerr << "Error: " << e.what() << std::endl;
        return -1;
    }

    return 0;
}