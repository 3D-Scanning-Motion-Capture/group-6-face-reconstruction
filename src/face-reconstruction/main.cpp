#include <iostream>
#include <opencv2/opencv.hpp>
#include <filesystem>

#include "basel_face_model.h"
#include "procrustes.h"
#include "Eigen.h"
#include "../image_handler/ImageHandler.h"
#include "../optimization/Residuals.h"
// #include "h5_landmark_extractor.h"
#include "H5Handler.h"
#include <igl/procrustes.h>

#include <pcl/common/transforms.h>

namespace fs = std::filesystem;

#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/features/normal_3d.h>
#include <pcl/kdtree/kdtree_flann.h>
#include <pcl/io/ply_io.h>


#include <pcl/point_types.h>
#include <pcl/io/ply_io.h>
#include <pcl/common/io.h>
#include <pcl/point_cloud.h>

int main(int, char *[])
{
    std::cout << "3D Face Reconstruction using Basel Face Model" << std::endl;
    std::cout << "=============================================" << std::endl;

    auto currentDir = fs::current_path();
    auto rootDir = fs::path(currentDir / "../../../").lexically_normal();
    auto dataDir = rootDir / "data";
    auto outputDir = rootDir / "output";
    auto datasetDir = dataDir / "aria_talebizadeh_smile";
    std::cout << "Current directory: " << currentDir << std::endl;
    std::cout << "Root directory: " << rootDir << std::endl;
    std::cout << "Data directory: " << dataDir << std::endl;
    std::cout << "Output directory: " << outputDir << std::endl;
    std::cout << "Dataset directory: " << datasetDir << std::endl;


    try
    {
        std::cout << "=============================================" << std::endl;
        std::cout << "=== 0. Setting up Dataset ===" << std::endl;
        ImageHandler ih;
        if (ih.setDirectory(datasetDir))
        {
            std::cout << "Loaded dataset at " << datasetDir << std::endl;
            std::cout << "Found " << ih.getColorPaths().size() << " color images." << std::endl;
            std::cout << "Found " << ih.getDepthPaths().size() << " depth images." << std::endl;
        }
        if (ih.loadIntrinsics(datasetDir / "camera/c00_color_intrinsic.txt"))
        {
            std::cout << "Loaded camera intrinsics:" << std::endl;
            std::cout << "fx: " << ih.fx << ", fy: " << ih.fy << ", cx: " << ih.cx << ", cy: " << ih.cy << std::endl;
        }
        std::cout << "---------------------------------------------" << std::endl;

        std::cout << "=== 1. Initializing Basel Face Model ===" << std::endl;

        BaselFaceModel face_model;
        std::filesystem::path modelPath = dataDir / "model2019_fullHead_lvl1.ply";
        if (!face_model.loadMesh(modelPath))
        {
            std::cerr << "Error: Could not load Basel Face Model from " << modelPath << std::endl;
            return -1;
        }
        std::cout << "Loaded Mesh has " << face_model.getNumVertices() << " vertices and "
                  << face_model.getNumTriangles() << " triangles." << std::endl;


        std::cout << " === 2. Loading Basel Face Model Landmarks in 3D ===" << std::endl;

        std::cout << "=== 4. Loading facial landmarks from Aria dataset ===" << std::endl;


        std::cout << "=== 5. Computing 3D landmark positions from depth data ===" << std::endl;

        std::filesystem::path h5file = dataDir / "model2019_face12.h5";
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

        Eigen::Affine3f transformation;
        if (!Procrustes::getTransformationFromMat(basel_matrix, dataset_matrix,  transformation))
        {
            std::cerr << "Error: Could not compute Procrustes transformation" << std::endl;
            return -1;
        }

        std::cout << "Computed Procrustes transformation: \n"
                  << transformation.matrix() << std::endl;

        pcl::PointCloud<pcl::PointXYZ>::Ptr basel_pointcloud(new pcl::PointCloud<pcl::PointXYZ>());        
        for(int i = 0; i < basel_matrix.rows(); ++i)
        {
            Eigen::RowVector3f row = basel_matrix.row(i);
            pcl::PointXYZ point;
            point.x = row(0);
            point.y = row(1);
            point.z = row(2);
            basel_pointcloud->push_back(point);
        }
        pcl::io::savePLYFileBinary(outputDir / "basel_pointcloud.ply", *basel_pointcloud);


        Eigen::MatrixXf basel_matrix_transformed = Eigen::MatrixXf(basel_matrix.rows(), basel_matrix.cols());
        for (int i = 0; i < basel_matrix.rows(); ++i)
        {
            Eigen::RowVector3f row = basel_matrix.row(i);
            Eigen::RowVector3f transformed_row = transformation * row.transpose();
            basel_matrix_transformed.row(i) = transformed_row.transpose();
        }

        pcl::PointCloud<pcl::PointXYZ>::Ptr basel_pointcloud_transformed(new pcl::PointCloud<pcl::PointXYZ>());        
        for(int i = 0; i < basel_matrix_transformed.rows(); ++i)
        {
            Eigen::RowVector3f row = basel_matrix_transformed.row(i);
            pcl::PointXYZ point;
            point.x = row(0);
            point.y = row(1);
            point.z = row(2);
            basel_pointcloud_transformed->push_back(point);
        }
        pcl::io::savePLYFileBinary(outputDir / "basel_pointcloud_transformed.ply", *basel_pointcloud_transformed);


        pcl::PointCloud<pcl::PointXYZ>::Ptr dataset_pointcloud(new pcl::PointCloud<pcl::PointXYZ>());        
        for(int i = 0; i < dataset_matrix.rows(); ++i)
        {
            Eigen::RowVector3f row = dataset_matrix.row(i);
            pcl::PointXYZ point;
            point.x = row(0);
            point.y = row(1);
            point.z = row(2);
            dataset_pointcloud->push_back(point);
        }
        pcl::io::savePLYFileBinary(outputDir / "dataset_pointcloud.ply", *dataset_pointcloud);

        
        pcl::PointCloud<pcl::PointXYZ>::Ptr transformedBaselFacePointcloud(new pcl::PointCloud<pcl::PointXYZ>());
        pcl::transformPointCloud(*h5Handler.getPoints(), *transformedBaselFacePointcloud, transformation);
        pcl::io::savePLYFileBinary(outputDir / "h5_2019_face_points.ply", *h5Handler.getPoints());
        pcl::io::savePLYFileBinary(outputDir / "h5_2019_face_points_transformed.ply", *transformedBaselFacePointcloud);


        cv::Mat outputImageBoth = ih.getCurrentColorFrame().clone();
        cv::Mat outputImageOnlyDataset = ih.getCurrentColorFrame().clone();
        cv::Mat outputImageOnlyBasel = ih.getCurrentColorFrame().clone();
        for(int i = 0; i < basel_matrix_transformed.rows(); ++i)
        {
            Eigen::RowVector3f row = basel_matrix_transformed.row(i);
            auto [u, v] = ih.projectToImageSpace(cv::Vec3f(row(0), row(1), row(2)));
            cv::circle(outputImageBoth, cv::Point(u, v), 3, cv::Scalar(0, 255, 0), -1);
            cv::circle(outputImageOnlyBasel, cv::Point(u, v), 3, cv::Scalar(0, 255, 0), -1);
        }
        for(int i = 0; i < dataset_matrix.rows(); ++i)
        {
            Eigen::RowVector3f row = dataset_matrix.row(i);
            auto [u, v] = ih.projectToImageSpace(cv::Vec3f(row(0), row(1), row(2)));
            cv::circle(outputImageBoth, cv::Point(u, v), 3, cv::Scalar(0, 0, 255), -1);
            cv::circle(outputImageOnlyDataset, cv::Point(u, v), 3, cv::Scalar(0, 0, 255), -1);
        }

        cv::imwrite(outputDir / "landmarks_both.png", outputImageBoth);
        cv::imwrite(outputDir / "landmarks_dataset.png", outputImageOnlyDataset);
        cv::imwrite(outputDir / "landmarks_basel_transformed.png", outputImageOnlyBasel);

        std::cout << "=== 6. Initializing optimization parameters ===" << std::endl;

        // --- shape params ---
        Eigen::VectorXd& mean_shape = h5Handler.getMeanShape();
        Eigen::MatrixXd& basis_shape = h5Handler.getBasisShape();
        Eigen::VectorXd& var_shape = h5Handler.getVarShape();

        // --- expression params ---
        Eigen::VectorXd& mean_expr = h5Handler.getMeanExpression();
        Eigen::MatrixXd& basis_expr = h5Handler.getBasisExpression();
        Eigen::VectorXd& var_expr = h5Handler.getVarExpression();

        // Compute standard deviations
        Eigen::VectorXd stddev_shape = var_shape.array().sqrt();
        Eigen::VectorXd stddev_expr = var_expr.array().sqrt();

        std::cout << "=== 7. Setting up energy functions in progress ===" << std::endl;


        //Input of optimization process: landmark source (BFM), vertices source (BFM), landmark target (dataset), vertices target (dataset)
        // ... 
        // for point to plane the normals of target is needed

        //Target points and normals
        std::vector<Eigen::Vector3f> normals;
        ih.getNormalsAsEigenVectors(&normals);
        std::vector<Eigen::Vector3f> cloud;
        ih.getUncoloredPointCloudAsEigen(cloud);


        //Implementation of the expression and shape residuals
        /*for (int i = 0; i < num_shape_params; ++i) {
            problem.AddResidualBlock(
                ResidualPriorIdentity::create(shape_sigmas[i]),
                nullptr, // squared loss
                &shape_params[i]);
        }

        // Add expression residuals
        for (int i = 0; i < num_expr_params; ++i) {
            problem.AddResidualBlock(
                ResidualPriorExpression::create(expr_sigmas[i]),
                nullptr, // squared loss
                &expression_params[i]);
        }*/
                

    }
    catch (const std::exception &e)
    {
        std::cerr << "Error: " << e.what() << std::endl;
        return -1;
    }

    return 0;
}