#include <iostream>
#include <opencv2/opencv.hpp>
#include <filesystem>

#include "basel_face_model.h"
#include "procrustes.h"
#include "Eigen.h"
#include <opencv2/core.hpp>
#include <opencv2/core/eigen.hpp>      
#include "../image_handler/ImageHandler.h"
#include "../optimization/energy_functions.h"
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

//#include "../optimization/FaceOptimizer.cpp"
#include "../optimization/FaceReconstructionOptimizer.cpp"

bool saveAsPLY(const std::string& filename, const std::vector<Eigen::Vector3f>& points) {
    std::ofstream file(filename);
    if (!file.is_open()) {
        std::cerr << "Error: Could not open file for writing: " << filename << std::endl;
        return false;
    }

    // Write PLY header
    file << "ply\n";
    file << "format ascii 1.0\n";
    file << "element vertex " << points.size() << "\n";
    file << "property float x\n";
    file << "property float y\n";
    file << "property float z\n";
    file << "end_header\n";

    // Write point data
    for (const auto& p : points) {
        file << p.x() << " " << p.y() << " " << p.z() << "\n";
    }

    file.close();
    return true;
}

// Function definition from before
void transformVector3fInverse(
    const Eigen::Affine3f& transform,
    std::vector<Eigen::Vector3f>& landmarks)
{
    Eigen::Affine3f inv_transform = transform.inverse();
    for (auto& point : landmarks) {
        point = inv_transform * point;
    }
}

void transformNormalsInverse(
    const Eigen::Affine3f& transform,
    std::vector<Eigen::Vector3f>& normals)
{
    // Inverse transpose of the rotation part
    Eigen::Matrix3f normal_transform = transform.linear().inverse().transpose();

    for (auto& normal : normals) {
        normal = normal_transform * normal;
        normal.normalize(); // Keep unit length
    }
}

void loadLandmarkIndices(const fs::path& rootDir, std::vector<int>& indices) {
    fs::path dataDir = rootDir / "data" / "mapping_index.txt";
    std::ifstream infile(dataDir);

    if (!infile.is_open()) {
        throw std::runtime_error("Could not open index file: " + dataDir.string());
    }

    indices.clear();
    std::string line;
    while (std::getline(infile, line)) {
        if (line.empty()) continue;
        int index = std::stoi(line);
        indices.push_back(index);
    }

    std::cout << "Loaded " << indices.size() << " landmark indices from index file.\n";
}


void loadLandmarksFromIndexFile(
    const fs::path& rootDir,
    const std::vector<Eigen::Vector3f>& model_cloud,
    std::vector<Eigen::Vector3f>& model_landmarks)
{
    fs::path dataDir = rootDir / "data" / "mapping_index.txt";
    std::ifstream infile(dataDir);

    if (!infile.is_open()) {
        throw std::runtime_error("Could not open index file: " + dataDir.string());
    }

    model_landmarks.clear();
    std::string line;
    while (std::getline(infile, line)) {
        if (line.empty()) continue;

        int index = std::stoi(line);
        if (index < 0 || index >= static_cast<int>(model_cloud.size())) {
            throw std::out_of_range("Index out of bounds: " + std::to_string(index));
        }

        model_landmarks.push_back(model_cloud[index]);
    }

    std::cout << "Loaded " << model_landmarks.size() << " landmarks from index file.\n";
}

std::vector<Eigen::Vector3f> extractPointsOfShape(const Eigen::VectorXd& shape) {
    if (shape.size() % 3 != 0) {
        throw std::runtime_error("mean_shape size is not divisible by 3");
    }

    int n_vertices = shape.size() / 3;
    std::vector<Eigen::Vector3f> model_cloud;
    model_cloud.reserve(n_vertices);

    for (int i = 0; i < n_vertices; ++i) {
        float x = static_cast<float>(shape[3 * i + 0]);
        float y = static_cast<float>(shape[3 * i + 1]);
        float z = static_cast<float>(shape[3 * i + 2]);
        model_cloud.emplace_back(x, y, z);
    }

    return model_cloud;
}

// Helper function to draw mesh using adjacent vertex connections
void drawMeshConnections(cv::Mat& image, const std::vector<cv::Point2f>& projected_vertices, 
                        int image_width, int image_height) {
    
    // Draw connections between adjacent vertices in the mesh
    // This assumes the vertices in optimized_shape are ordered in a meaningful way
    // (e.g., row by row for a face mesh, or following the mesh topology)
    
    int num_vertices = projected_vertices.size();
    
    // Method 1: Connect each vertex to its spatial neighbors
    // This works well if vertices are arranged in a grid-like pattern
    int approx_width = static_cast<int>(std::sqrt(num_vertices));
    
    for (int i = 0; i < num_vertices; ++i) {
        cv::Point2f current = projected_vertices[i];
        
        // Skip invalid points
        if (current.x < 0 || current.y < 0 || 
            current.x >= image_width || current.y >= image_height) continue;
        
        // Connect to next vertex in sequence (if valid)
        if (i + 1 < num_vertices) {
            cv::Point2f next = projected_vertices[i + 1];
            if (next.x >= 0 && next.y >= 0 && 
                next.x < image_width && next.y < image_height) {
                
                // Only draw line if vertices are reasonably close (avoid long diagonal lines)
                float dist = cv::norm(current - next);
                if (dist < 50.0f) { // Adjust threshold as needed
                    cv::line(image, current, next, cv::Scalar(0, 255, 0), 1);
                }
            }
        }
        
        // Connect to vertex in next "row" (grid-like connectivity)
        if (i + approx_width < num_vertices) {
            cv::Point2f next_row = projected_vertices[i + approx_width];
            if (next_row.x >= 0 && next_row.y >= 0 && 
                next_row.x < image_width && next_row.y < image_height) {
                
                float dist = cv::norm(current - next_row);
                if (dist < 50.0f) { // Adjust threshold as needed
                    cv::line(image, current, next_row, cv::Scalar(0, 255, 0), 1);
                }
            }
        }
    }
}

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

        Eigen::VectorXd shape_coeffs = Eigen::VectorXd::Ones(stddev_shape.size());
        std::cout << "Initialized shape parameter coefficients with one" << std::endl;

        std::cout << "=== 7. Setting up energy functions in progress ===" << std::endl;


        //Input of optimization process: landmark source (BFM), vertices source (BFM), landmark target (dataset), vertices target (dataset)
        // ... 
        // for point to plane the normals of target is needed

        //Target points and normals
        std::vector<Eigen::Vector3f> target_normals;
        ih.getNormalsAsEigenVectors(&target_normals);
        transformNormalsInverse(transformation, target_normals);
        std::vector<Eigen::Vector3f> target_cloud;
        ih.getUncoloredPointCloudAsEigen(target_cloud);
        transformVector3fInverse(transformation, target_cloud);
        std::vector<Eigen::Vector3f> target_landmarks;
        target_landmarks.reserve(dataset_matrix.rows());
        for (int i = 0; i < dataset_matrix.rows(); ++i) {
            Eigen::Vector3f point = dataset_matrix.row(i).transpose();  // or: Eigen::Vector3f(basel_matrix(i, 0), ...)
            target_landmarks.push_back(point);
        }
        transformVector3fInverse(transformation, target_landmarks);

        //Source points
        std::vector<Eigen::Vector3f> model_landmarks;


        // Source Landmarks
        std::vector<Eigen::Vector3f> model_cloud = extractPointsOfShape(mean_shape);
        loadLandmarksFromIndexFile(rootDir, model_cloud, model_landmarks);

        //saveAsPLY("model_landmarks.ply", model_landmarks);
        //saveAsPLY("target_cloud.ply", target_cloud);
        //saveAsPLY("target_landmarks.ply", target_landmarks);
        //saveAsPLY("model_cloud.ply", model_cloud);

        


        std::vector<int> landmark_indices;
        loadLandmarkIndices(rootDir, landmark_indices);

        cv::Mat intrinsics = ih.getCameraMatrix();

        Eigen::Matrix3f intrinsics_eigen;
        intrinsics_eigen << intrinsics.at<float>(0,0), intrinsics.at<float>(0,1), intrinsics.at<float>(0,2),
        intrinsics.at<float>(1,0), intrinsics.at<float>(1,1), intrinsics.at<float>(1,2),
        intrinsics.at<float>(2,0), intrinsics.at<float>(2,1), intrinsics.at<float>(2,2);


        FaceReconstructionOptimizer optimizer(
            mean_shape, basis_shape, var_shape,
            target_cloud, target_normals, target_landmarks,
            intrinsics_eigen, landmark_indices
        );


        Eigen::VectorXd shape_coefficients = Eigen::VectorXd::Zero(basis_shape.cols());
    
        bool success = optimizer.optimize(shape_coefficients, 100);
        
        cv::Mat image =  ih.getCurrentColorFrame();
        
        if (success) {
            // Get final deformed shape
            Eigen::VectorXd optimized_shape = optimizer.getDeformedShape(shape_coefficients);
            std::vector<Eigen::Vector3f> final_model_cloud = optimizer.extractPointsOfShape(optimized_shape);
            
            std::cout << "Optimization successful!" << std::endl;
            
            // Save the optimized face model
            std::string output_filename = outputDir / "optimized_face_model.ply";
            if (optimizer.saveDeformedModelAsPLY(shape_coefficients, output_filename)) {
                std::cout << "Successfully saved optimized face model!" << std::endl;
            } else {
                std::cerr << "Failed to save face model." << std::endl;
            }
            
            // Transform optimized model back to target space
            std::cout << "\n--- Transforming model back to target space ---" << std::endl;
            
            std::vector<Eigen::Vector3f> final_model_cloud_target_space = final_model_cloud;
            for (auto& point : final_model_cloud_target_space) {
                point = transformation * point;  // Apply forward transform to go back to target space
            }
            
            // Save transformed model in target space
            std::string target_space_filename = outputDir / "optimized_face_model_target_space.ply";
            std::ofstream target_ply_file(target_space_filename);
            if (target_ply_file.is_open()) {
                target_ply_file << "ply\n";
                target_ply_file << "format ascii 1.0\n";
                target_ply_file << "element vertex " << final_model_cloud_target_space.size() << "\n";
                target_ply_file << "property float x\n";
                target_ply_file << "property float y\n";
                target_ply_file << "property float z\n";
                target_ply_file << "end_header\n";
                
                for (const auto& vertex : final_model_cloud_target_space) {
                    target_ply_file << vertex.x() << " " << vertex.y() << " " << vertex.z() << "\n";
                }
                target_ply_file.close();
                std::cout << "Saved model in target space to: " << target_space_filename << std::endl;
            }
            
            // Project deformed mesh to 2D and render mesh structure
            std::cout << "\n--- Projecting deformed mesh to 2D image space ---" << std::endl;
            
            // Use the optimized_shape directly - it already contains the mesh vertices
            std::vector<cv::Point2f> projected_vertices;
            int num_vertices = optimized_shape.size() / 3;
            projected_vertices.reserve(num_vertices);
            
            // Transform vertices back to target space and project to 2D
            for (int i = 0; i < num_vertices; ++i) {
                // Extract vertex from optimized_shape
                Eigen::Vector3f vertex_model_space(
                    optimized_shape(i * 3 + 0),
                    optimized_shape(i * 3 + 1), 
                    optimized_shape(i * 3 + 2)
                );
                
                // Transform to target space
                Eigen::Vector3f vertex_target_space = transformation * vertex_model_space;
                
                // Project to 2D if vertex is in front of camera
                if (vertex_target_space.z() > 0.0f) {
                    float u = intrinsics_eigen(0, 0) * vertex_target_space.x() / vertex_target_space.z() + intrinsics_eigen(0, 2);
                    float v = intrinsics_eigen(1, 1) * vertex_target_space.y() / vertex_target_space.z() + intrinsics_eigen(1, 2);
                    projected_vertices.push_back(cv::Point2f(u, v));
                } else {
                    projected_vertices.push_back(cv::Point2f(-1, -1)); // Invalid point marker
                }
            }
            
            // Create visualization image with target image as background
            cv::Mat visualization_image = image.clone();
            
            std::cout << "Image dimensions: " << image.cols << "x" << image.rows << std::endl;
            std::cout << "Projecting deformed mesh with " << num_vertices << " vertices..." << std::endl;
            
            // Draw mesh using vertex connectivity from the deformed shape
            drawMeshConnections(visualization_image, projected_vertices, image.cols, image.rows);
            
            // Count valid projections for reporting
            int valid_projections = 0;
            for (const auto& point : projected_vertices) {
                if (point.x >= 0 && point.y >= 0 && 
                    point.x < visualization_image.cols && point.y < visualization_image.rows) {
                    valid_projections++;
                }
            }
            
            // Save the mesh visualization
            std::string visualization_filename = outputDir / "mesh_projection_overlay.png";
            cv::imwrite(visualization_filename, visualization_image);
            
            std::cout << "Successfully projected " << valid_projections << "/" << num_vertices << " vertices" << std::endl;
            std::cout << "Saved mesh projection overlay to: " << visualization_filename << std::endl;
            
            // Save the final optimized mesh in target space as PLY
            std::cout << "\n--- Saving final optimized mesh ---" << std::endl;
            
            std::string final_mesh_filename = outputDir / "final_optimized_mesh_target_space.ply";
            std::ofstream final_ply_file(final_mesh_filename);
            if (final_ply_file.is_open()) {
                final_ply_file << "ply\n";
                final_ply_file << "format ascii 1.0\n";
                final_ply_file << "element vertex " << num_vertices << "\n";
                final_ply_file << "property float x\n";
                final_ply_file << "property float y\n";
                final_ply_file << "property float z\n";
                final_ply_file << "end_header\n";
                
                // Write vertices in target space
                for (int i = 0; i < num_vertices; ++i) {
                    // Extract vertex from optimized_shape
                    Eigen::Vector3f vertex_model_space(
                        optimized_shape(i * 3 + 0),
                        optimized_shape(i * 3 + 1), 
                        optimized_shape(i * 3 + 2)
                    );
                    
                    // Transform to target space
                    Eigen::Vector3f vertex_target_space = transformation * vertex_model_space;
                    
                    final_ply_file << vertex_target_space.x() << " " 
                                << vertex_target_space.y() << " " 
                                << vertex_target_space.z() << "\n";
                }
                final_ply_file.close();
                std::cout << "Saved final optimized mesh to: " << final_mesh_filename << std::endl;
            } else {
                std::cerr << "Failed to save final optimized mesh." << std::endl;
            }
            
            std::cout << "\nProcessing complete!" << std::endl;
            std::cout << "Files saved:" << std::endl;
            std::cout << "- Model in model space: " << output_filename << std::endl;
            std::cout << "- Model in target space: " << target_space_filename << std::endl;
            std::cout << "- Final optimized mesh (target space): " << final_mesh_filename << std::endl;
            std::cout << "- 2D mesh projection overlay: " << visualization_filename << std::endl;
        }

        // Build optimizer
        //FaceOptimizer optimizer(mean_shape, basis_shape, var_shape, intrinsics);
        //optimizer.setTarget(target_cloud, target_normals, target_landmarks);
        //std::vector<int> landmark_indices;
        //loadLandmarkIndices(rootDir, landmark_indices);
        //optimizer.setModelLandmarkIndices(landmark_indices);


        // Run optimization
        //optimizer.optimize(5);

        // Save result
        //Eigen::VectorXd deformed_shape = optimizer.getReconstructedShape();
        //std::vector<Eigen::Vector3f> deformed_cloud = optimizer.extractVertices(deformed_shape);
        //writePLY("deformed_face.ply", deformed_cloud);

        
        //EnergyFunctions energy(target_cloud, target_normals, target_landmarks, stddev_shape, ih.getCameraMatrixEigen());

        //compute total
        //double total_loss = energy.computeTotalEnergy(model_landmarks, model_landmarks, shape_coeffs, 1, 0.5, 1);//!!!!use model_cloud as first parameter here model_landmarks is just a placeholder

        //std::cout << "Total loss: " << total_loss << std::endl;     
    }
    catch (const std::exception &e)
    {
        std::cerr << "Error: " << e.what() << std::endl;
        return -1;
    }

    return 0;
}