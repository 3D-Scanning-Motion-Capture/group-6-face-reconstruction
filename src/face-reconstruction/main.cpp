#include <iostream>
#include <opencv2/opencv.hpp>
#include <filesystem>

#include "basel_face_model.h"
#include "procrustes.h"
#include "Eigen.h"
#include "../image_handler/ImageHandler.h"
// #include "h5_landmark_extractor.h"
#include "H5Handler.h"
#include <igl/procrustes.h>

#include <pcl/common/transforms.h>

namespace fs = std::filesystem;

// Camera intrinsics structure
struct CameraIntrinsics
{
    double fx, fy, cx, cy;
    CameraIntrinsics(double fx, double fy, double cx, double cy)
        : fx(fx), fy(fy), cx(cx), cy(cy) {}
};

int main(int, char *[])
{
    std::cout << "3D Face Reconstruction using Basel Face Model" << std::endl;
    std::cout << "=============================================" << std::endl;

    std::cout << fs::current_path() << std::endl;

    try
    {
        std::cout << "=============================================" << std::endl;
        std::cout << "--------------setting up dataset-------------" << std::endl;
        ImageHandler ih;
        std::string rootDir = "../../../";
        std::string dataDir = rootDir + "/data/";
        std::string outputDir = rootDir + "/output/";
        std::string datasetDir = dataDir + "/aria_talebizadeh_smile";
        if (ih.setDirectory(datasetDir))
        {
            std::cout << "Loaded dataset at " << datasetDir << std::endl;
            std::cout << "Found " << ih.getColorPaths().size() << " color images." << std::endl;
            std::cout << "Found " << ih.getDepthPaths().size() << " depth images." << std::endl;
        }
        if (ih.loadIntrinsics(datasetDir + "/camera/c00_color_intrinsic.txt"))
        if (ih.loadIntrinsics(datasetDir + "/camera/c00_color_intrinsic.txt"))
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
        std::cout << "=== 1. Initializing Basel Face Model ===" << std::endl;

        BaselFaceModel face_model;
        std::string modelPath = dataDir + "model2019_fullHead_lvl1.ply";
        if (!face_model.loadMesh(modelPath))
        {
            std::cerr << "Error: Could not load Basel Face Model from " << modelPath << std::endl;
            return -1;
        }

        std::cout << "Loaded Mesh has " << face_model.getNumVertices() << " vertices and "
                  << face_model.getNumTriangles() << " triangles." << std::endl;


        // Render Basel Face Model to image
        // cv::Mat meshImage = cv::Mat::zeros(1080, 1920, CV_8UC3);
        // ih.renderMeshToImage(face_model.getMesh(), meshImage, cv::Mat::zeros(1080, 1920, CV_8UC3));

        // cv::imwrite(outputDir + "basel_face_model_rendered.png", meshImage);

        // TODO: Load the Basel Face Model Landmarks from data/bfm_landmark_3d.txt
        std::cout << " === 2. Loading Basel Face Model Landmarks in 3D ===" << std::endl;
        std::cout << "Loaded Landmarks are under data/landmarks_68_points.ply" << std::endl;

        // Use current frame from Aria dataset
        std::cout << "=== 3. Using current Aria frame ===" << std::endl;
        cv::Mat target_image = ih.getCurrentColorFrame();

        if (target_image.empty())
        {
            std::cerr << "Error: Could not load current color frame from Aria dataset" << std::endl;
            return -1;
        }

        std::cout << "Image size: " << target_image.cols << "x" << target_image.rows << std::endl;

        // Load real landmarks from Aria dataset
        std::cout << "=== 4. Loading facial landmarks from Aria dataset ===" << std::endl;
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
                    static_cast<float>(current_landmarks[i][1])));
                landmark_indices.push_back(static_cast<int>(i));
            }
        }

        // Get 3D landmarks from depth data for better alignment
        std::cout << " 5. Computing 3D landmark positions from depth data..." << std::endl;

        std::vector<Eigen::Vector3f> rawDatasetLandmarks;
        if (!ih.getLandmarksAsEigenVectors(&rawDatasetLandmarks))
        {
            std::cerr << "Error: Could not convert 3D landmarks to Eigen vectors" << std::endl;
            return -1;
        }
        std::cout << "Found " << rawDatasetLandmarks.size() << " 3D landmarks" << std::endl;

        std::cout << "6. Performing rigid alignment..." << std::endl;
        Procrustes procrustes;

        std::cout << "rawDatasetLandmarks size: " << rawDatasetLandmarks.size() << std::endl;
        
        std::string h5file = dataDir + "/model2019_face12.h5";
        std::string mapFile = outputDir + "/landmark_map_export.txt";
        std::string outFile = outputDir + "/landmarks.txt";
        
        H5Handler h5Handler;
        if (!h5Handler.initModel(h5file))
        {
            std::cerr << "Error: Could not initialize H5 model" << std::endl;
            return -1;
        }
        std::cout << "Initialized H5 model successfully." << std::endl;

        Eigen::MatrixXf basel_matrix;
        if (!h5Handler.loadLandmarks(basel_matrix))
        {
            std::cerr << "Error: Could not load Basel landmarks" << std::endl;
            return -1;
        }

        Eigen::MatrixXf dataset_matrix;
        if (!ih.loadLandmarks(dataset_matrix))
        {
            std::cerr << "Error: Could not load dataset landmarks" << std::endl;
            return -1;
        }



        std::cout << "Basel landmark matrix size: " << basel_matrix.rows() << "x" << basel_matrix.cols() << std::endl;
        std::cout << "Dataset landmark matrix size: " << dataset_matrix.rows() << "x" << dataset_matrix.cols() << std::endl;

        std::cout << "Basel matrix: " << std::endl;
        for(size_t i = 0; i < basel_matrix.rows(); ++i)
        {
            Eigen::RowVector3f row = basel_matrix.row(i);
            std::cout << "Basel landmark " << i << ": " << row << std::endl;
        }

        std::cout << "Dataset matrix: " << std::endl;
        for(size_t i = 0; i < dataset_matrix.rows(); ++i)
        {
            Eigen::RowVector3f row = dataset_matrix.row(i);
            std::cout << "Dataset landmark " << i << ": " << row << std::endl;
        }



        Eigen::Affine3f transformation;
        // if (!procrustes.procrustesIgl(basel_matrix, dataset_matrix, true, false, transformation))
        if (!procrustes.getTransformationFromMat(basel_matrix, dataset_matrix,  transformation))
        {
            std::cerr << "Error: Could not compute Procrustes transformation" << std::endl;
            return -1;
        }

        std::cout << "Computed Procrustes transformation: \n"
                  << transformation.matrix() << std::endl;


        pcl::PointCloud<pcl::PointXYZ>::Ptr basel_pointcloud(new pcl::PointCloud<pcl::PointXYZ>());        
        for(size_t i = 0; i < basel_matrix.rows(); ++i)
        {
            Eigen::RowVector3f row = basel_matrix.row(i);
            pcl::PointXYZ point;
            point.x = row(0);
            point.y = row(1);
            point.z = row(2);
            basel_pointcloud->push_back(point);
        }
        pcl::io::savePLYFileBinary(outputDir + "/basel_pointcloud.ply", *basel_pointcloud);


        Eigen::MatrixXf basel_matrix_transformed = Eigen::MatrixXf(basel_matrix.rows(), basel_matrix.cols());

        for (size_t i = 0; i < basel_matrix.rows(); ++i)
        {
            Eigen::RowVector3f row = basel_matrix.row(i);
            Eigen::RowVector3f transformed_row = transformation * row.transpose();
            basel_matrix_transformed.row(i) = transformed_row.transpose();
        }

        std::cout << "Transformed Basel matrix: " << std::endl;
        for(size_t i = 0; i < basel_matrix_transformed.rows(); ++i)
        {
            Eigen::RowVector3f row = basel_matrix_transformed.row(i);
            std::cout << "Transformed Basel landmark " << i << ": " << row << std::endl;
        }

        pcl::PointCloud<pcl::PointXYZ>::Ptr basel_pointcloud_transformed(new pcl::PointCloud<pcl::PointXYZ>());        
        for(size_t i = 0; i < basel_matrix_transformed.rows(); ++i)
        {
            Eigen::RowVector3f row = basel_matrix_transformed.row(i);
            pcl::PointXYZ point;
            point.x = row(0);
            point.y = row(1);
            point.z = row(2);
            basel_pointcloud_transformed->push_back(point);
        }
        pcl::io::savePLYFileBinary(outputDir + "/basel_pointcloud_transformed.ply", *basel_pointcloud_transformed);


        pcl::PointCloud<pcl::PointXYZ>::Ptr dataset_pointcloud(new pcl::PointCloud<pcl::PointXYZ>());        
        for(size_t i = 0; i < dataset_matrix.rows(); ++i)
        {
            Eigen::RowVector3f row = dataset_matrix.row(i);
            pcl::PointXYZ point;
            point.x = row(0);
            point.y = row(1);
            point.z = row(2);
            dataset_pointcloud->push_back(point);
        }
        pcl::io::savePLYFileBinary(outputDir + "/dataset_pointcloud.ply", *dataset_pointcloud);

        
        pcl::io::savePLYFileBinary(outputDir + "/h5_2019_face_points.ply", *h5Handler.getPoints());
        pcl::PointCloud<pcl::PointXYZ>::Ptr transformedBaselFacePointcloud(new pcl::PointCloud<pcl::PointXYZ>());
        pcl::transformPointCloud(*h5Handler.getPoints(), *transformedBaselFacePointcloud, transformation);
        pcl::io::savePLYFileBinary(outputDir + "/h5_2019_face_points_transformed.ply", *transformedBaselFacePointcloud);


        cv::Mat outputImageBoth = ih.getCurrentColorFrame().clone();
        cv::Mat outputImageOnlyDataset = ih.getCurrentColorFrame().clone();
        cv::Mat outputImageOnlyBasel = ih.getCurrentColorFrame().clone();
        for(size_t i = 0; i < basel_matrix_transformed.rows(); ++i)
        {
            Eigen::RowVector3f row = basel_matrix_transformed.row(i);
            auto [u, v] = ih.projectToImageSpace(cv::Vec3f(row(0), row(1), row(2)));
            cv::circle(outputImageBoth, cv::Point(u, v), 3, cv::Scalar(0, 255, 0), -1);
            cv::circle(outputImageOnlyBasel, cv::Point(u, v), 3, cv::Scalar(0, 255, 0), -1);
        }
        for(size_t i = 0; i < dataset_matrix.rows(); ++i)
        {
            Eigen::RowVector3f row = dataset_matrix.row(i);
            auto [u, v] = ih.projectToImageSpace(cv::Vec3f(row(0), row(1), row(2)));
            cv::circle(outputImageBoth, cv::Point(u, v), 3, cv::Scalar(0, 0, 255), -1);
            cv::circle(outputImageOnlyDataset, cv::Point(u, v), 3, cv::Scalar(0, 0, 255), -1);
        }

        cv::imwrite(outputDir + "/landmarks_both.png", outputImageBoth);
        cv::imwrite(outputDir + "/landmarks_dataset.png", outputImageOnlyDataset);
        cv::imwrite(outputDir + "/landmarks_basel_transformed.png", outputImageOnlyBasel);

        // Initialize optimization parameters
        std::cout << "=== 6. Initializing optimization parameters ===" << std::endl;
        // OptimizationParameters opt_params(99, 99);

        std::cout << "=== 7. Setting up energy functions in progress ===" << std::endl;

        // Configure optimization
        // std::cout << "=== 8. Starting optimization in progress ===" << std::endl;

        // std::cout << "\n=== 9. Optimization Results in progress ===" << std::endl;
    }
    catch (const std::exception &e)
    {
        std::cerr << "Error: " << e.what() << std::endl;
        return -1;
    }

    return 0;
}