#pragma once

#include <iostream>
#include <opencv2/opencv.hpp>
#include <filesystem>
#include <memory>

#include "basel_face_model.h"
#include "procrustes.h"
#include "Eigen.h"
#include <opencv2/core.hpp>
#include <opencv2/core/eigen.hpp>      
#include "../image_handler/ImageHandler.h"
#include "../optimization/energy_functions.h"
#include "H5Handler.h"
#include <igl/procrustes.h>

#include <pcl/common/transforms.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/features/normal_3d.h>
#include <pcl/kdtree/kdtree_flann.h>
#include <pcl/io/ply_io.h>
#include <pcl/common/io.h>

#include "../optimization/FaceReconstructionOptimizer.cpp"

namespace fs = std::filesystem;

class FaceReconstructionPipeline {
public:
    struct Config {
        fs::path current_dir;
        fs::path root_dir;
        fs::path data_dir;
        fs::path output_dir;
        fs::path dataset_dir;
        fs::path h5_file;
        fs::path mapping_index_file;
        int frame_number = 29;
        int num_shape_coeffs_to_optimize = 80;
        int num_expr_coeffs_to_optimize = 40;
        int max_optimization_steps = 100;
        bool enable_logging = true;
    };

    // Constructor
    FaceReconstructionPipeline(const Config& config);
    
    // Destructor
    ~FaceReconstructionPipeline() = default;

    // Main methods
    bool optimizeCoefficients(Eigen::VectorXd* shape_coefficients, 
                             Eigen::VectorXd* expr_coefficients);
    
    bool saveDeformedMesh(const Eigen::VectorXd& shape_coefficients,
                         const Eigen::VectorXd& expr_coefficients,
                         const fs::path& output_path);
    
    bool saveBackprojectedFaceTo2D(const Eigen::VectorXd& shape_coefficients,
                         const Eigen::VectorXd& expr_coefficients,
                         const fs::path& output_path);
    
    bool saveColoredTargetCloud(const fs::path& output_path);



    // Getters for inspection
    const Eigen::Affine3f& getTransformation() const { return transformation_; }
    const ImageHandler& getImageHandler() const { return image_handler_; }
    const H5Handler& getH5Handler() const { return h5_handler_; }
    bool isInitialized() const { return initialized_; }

private:
    // Configuration
    Config config_;
    bool initialized_;
    
    // Core components
    ImageHandler image_handler_;
    H5Handler h5_handler_;
    std::unique_ptr<FaceReconstructionOptimizer> optimizer_;
    
    // Transformation data
    Eigen::Affine3f transformation_;
    
    // Target data (transformed to model space)
    std::vector<Eigen::Vector3f> target_cloud_;
    std::vector<Eigen::Vector3f> target_normals_;
    std::vector<Eigen::Vector3f> target_landmarks_;
    std::vector<int> landmark_indices_;
    
    // Camera parameters
    Eigen::Matrix3f intrinsics_eigen_;
    
    // Helper methods
    bool initializeImageHandler();
    bool initializeH5Handler();
    bool computeProcustesTransformation();
    bool prepareTargetData();
    bool loadLandmarkIndices();
    bool createOptimizer();
    
    void transformVector3fInverse(const Eigen::Affine3f& transform,
                                 std::vector<Eigen::Vector3f>& vectors);
    void transformNormalsInverse(const Eigen::Affine3f& transform,
                                std::vector<Eigen::Vector3f>& normals);

        // Mesh orientation fix methods
    bool fixFaceWindingOrder(pcl::PolygonMesh& mesh);
    bool fixFaceOrientationConsistency(pcl::PolygonMesh& mesh);
    bool validateAndSmoothMesh(pcl::PolygonMesh& mesh);
    bool checkAndFixAdjacentFace(const pcl::PolygonMesh& mesh, 
                                size_t face1_idx, size_t face2_idx,
                                uint32_t shared_v1, uint32_t shared_v2);
    
    void log(const std::string& message);
};

// Implementation
FaceReconstructionPipeline::FaceReconstructionPipeline(const Config& config)
    : config_(config), initialized_(false) {
    
    log("=== Initializing Face Reconstruction Pipeline ===");
    log("Current directory: " + config_.current_dir.string());
    log("Root directory: " + config_.root_dir.string());
    log("Data directory: " + config_.data_dir.string());
    log("Output directory: " + config_.output_dir.string());
    log("Dataset directory: " + config_.dataset_dir.string());
    
    // Initialize all components
    bool success = initializeImageHandler() &&
                  initializeH5Handler() &&
                  computeProcustesTransformation() &&
                  prepareTargetData() &&
                  loadLandmarkIndices() &&
                  createOptimizer();
    
    if (success) {
        initialized_ = true;
        log("=== Pipeline initialization completed successfully ===");
    } else {
        log("=== Pipeline initialization failed ===");
    }
}

bool FaceReconstructionPipeline::initializeImageHandler() {
    log("=== Setting up Dataset ===");
    
    if (!image_handler_.setDirectory(config_.dataset_dir)) {
        log("Error: Failed to set dataset directory");
        return false;
    }
    
    log("Loaded dataset at " + config_.dataset_dir.string());
    log("Found " + std::to_string(image_handler_.getColorPaths().size()) + " color images.");
    log("Found " + std::to_string(image_handler_.getDepthPaths().size()) + " depth images.");
    
    if (!image_handler_.loadIntrinsics(config_.dataset_dir / "camera/c00_color_intrinsic.txt")) {
        log("Error: Failed to load camera intrinsics");
        return false;
    }
    
    log("Loaded camera intrinsics:");
    log("fx: " + std::to_string(image_handler_.fx) + 
        ", fy: " + std::to_string(image_handler_.fy) + 
        ", cx: " + std::to_string(image_handler_.cx) + 
        ", cy: " + std::to_string(image_handler_.cy));
    
    // Navigate to specified frame
    for (int i = 0; i < config_.frame_number; ++i) {
        if (!image_handler_.nextFrame()) {
            log("Warning: nextFrame() returned false at iteration " + std::to_string(i));
            break;
        }
    }
    
    // Setup camera intrinsics matrix
    cv::Mat intrinsics = image_handler_.getCameraMatrix();
    intrinsics_eigen_ << intrinsics.at<float>(0,0), intrinsics.at<float>(0,1), intrinsics.at<float>(0,2),
                        intrinsics.at<float>(1,0), intrinsics.at<float>(1,1), intrinsics.at<float>(1,2),
                        intrinsics.at<float>(2,0), intrinsics.at<float>(2,1), intrinsics.at<float>(2,2);
    
    return true;
}

bool FaceReconstructionPipeline::initializeH5Handler() {
    log("=== Initializing Basel Face Model ===");
    
    if (!h5_handler_.initModel(config_.h5_file, config_.enable_logging)) {
        log("Error: Could not initialize H5 model");
        return false;
    }
    
    log("Initialized H5 model successfully.");
    return true;
}

bool FaceReconstructionPipeline::computeProcustesTransformation() {
    log("=== Computing Procrustes Transformation ===");
    
    Eigen::MatrixXf basel_matrix;
    if (!h5_handler_.loadLandmarks(basel_matrix)) {
        log("Error: Could not load Basel landmarks");
        return false;
    }
    
    Eigen::MatrixXf dataset_matrix;
    if (!image_handler_.loadLandmarks(dataset_matrix)) {
        log("Error: Could not load dataset landmarks");
        return false;
    }
    
    if (!Procrustes::getTransformationFromMat(basel_matrix, dataset_matrix, transformation_)) {
        log("Error: Could not compute Procrustes transformation");
        return false;
    }
    
    log("Computed Procrustes transformation successfully");
    return true;
}

bool FaceReconstructionPipeline::prepareTargetData() {
    log("=== Preparing Target Data ===");
    
    // Get target normals
    image_handler_.getNormalsAsEigenVectors(&target_normals_);
    transformNormalsInverse(transformation_, target_normals_);
    
    // Get target point cloud
    image_handler_.getUncoloredPointCloudAsEigen(target_cloud_);
    transformVector3fInverse(transformation_, target_cloud_);
    
    // Get target landmarks
    Eigen::MatrixXf dataset_matrix;
    if (!image_handler_.loadLandmarks(dataset_matrix)) {
        log("Error: Could not load dataset landmarks for target data");
        return false;
    }
    
    target_landmarks_.reserve(dataset_matrix.rows());
    for (int i = 0; i < dataset_matrix.rows(); ++i) {
        Eigen::Vector3f point = dataset_matrix.row(i).transpose();
        target_landmarks_.push_back(point);
    }
    transformVector3fInverse(transformation_, target_landmarks_);
    
    log("Prepared target data: " + std::to_string(target_cloud_.size()) + " points, " +
        std::to_string(target_normals_.size()) + " normals, " +
        std::to_string(target_landmarks_.size()) + " landmarks");
    
    return true;
}

bool FaceReconstructionPipeline::loadLandmarkIndices() {
    log("=== Loading Landmark Indices ===");
    
    std::ifstream infile(config_.mapping_index_file);
    if (!infile.is_open()) {
        log("Error: Could not open index file: " + config_.mapping_index_file.string());
        return false;
    }
    
    landmark_indices_.clear();
    std::string line;
    while (std::getline(infile, line)) {
        if (line.empty()) continue;
        int index = std::stoi(line);
        landmark_indices_.push_back(index);
    }
    
    log("Loaded " + std::to_string(landmark_indices_.size()) + " landmark indices from index file.");
    return true;
}

bool FaceReconstructionPipeline::createOptimizer() {
    log("=== Creating Optimizer ===");
    
    try {
        optimizer_ = std::make_unique<FaceReconstructionOptimizer>(
            h5_handler_.getMeanShape(),
            h5_handler_.getBasisShape(),
            h5_handler_.getVarShape(),
            h5_handler_.getMeanExpression(),
            h5_handler_.getBasisExpression(),
            h5_handler_.getVarExpression(),
            target_cloud_,
            target_normals_,
            target_landmarks_,
            intrinsics_eigen_,
            landmark_indices_,
            config_.num_shape_coeffs_to_optimize,
            config_.num_expr_coeffs_to_optimize,
            config_.enable_logging
        );
        
        log("Optimizer created successfully");
        return true;
    } catch (const std::exception& e) {
        log("Error creating optimizer: " + std::string(e.what()));
        return false;
    }
}

bool FaceReconstructionPipeline::optimizeCoefficients(Eigen::VectorXd* shape_coefficients, 
                                                     Eigen::VectorXd* expr_coefficients) {
    if (!initialized_) {
        log("Error: Pipeline not initialized");
        return false;
    }
    
    if (!shape_coefficients || !expr_coefficients) {
        log("Error: Null coefficient pointers provided");
        return false;
    }
    
    log("=== Starting Optimization ===");
    
    // Initialize coefficients if needed
    if (shape_coefficients->size() != h5_handler_.getBasisShape().cols()) {
        *shape_coefficients = Eigen::VectorXd::Zero(h5_handler_.getBasisShape().cols());
    }
    
    if (expr_coefficients->size() != h5_handler_.getBasisExpression().cols()) {
        *expr_coefficients = Eigen::VectorXd::Zero(h5_handler_.getBasisExpression().cols());
    }
    
    bool success = optimizer_->optimize(*shape_coefficients, *expr_coefficients, config_.max_optimization_steps);
    
    if (success) {
        log("=== Optimization completed successfully ===");
        log("Shape coefficients range: [" + std::to_string(shape_coefficients->minCoeff()) + 
            ", " + std::to_string(shape_coefficients->maxCoeff()) + "]");
        log("Expression coefficients range: [" + std::to_string(expr_coefficients->minCoeff()) + 
            ", " + std::to_string(expr_coefficients->maxCoeff()) + "]");
    } else {
        log("=== Optimization failed ===");
    }
    
    return success;
}

bool FaceReconstructionPipeline::validateAndSmoothMesh(pcl::PolygonMesh& mesh) {
    log("Validating and smoothing mesh...");
    
    pcl::PointCloud<pcl::PointXYZ>::Ptr vertices(new pcl::PointCloud<pcl::PointXYZ>);
    pcl::fromPCLPointCloud2(mesh.cloud, *vertices);
    
    // Remove degenerate faces
    std::vector<pcl::Vertices> valid_polygons;
    int removed_faces = 0;
    
    for (const auto& polygon : mesh.polygons) {
        if (polygon.vertices.size() != 3) continue;
        
        uint32_t v0 = polygon.vertices[0];
        uint32_t v1 = polygon.vertices[1];
        uint32_t v2 = polygon.vertices[2];
        
        if (v0 >= vertices->size() || v1 >= vertices->size() || v2 >= vertices->size()) {
            removed_faces++;
            continue;
        }
        
        // Check for degenerate triangles
        pcl::PointXYZ p0 = vertices->points[v0];
        pcl::PointXYZ p1 = vertices->points[v1];
        pcl::PointXYZ p2 = vertices->points[v2];
        
        Eigen::Vector3f edge1(p1.x - p0.x, p1.y - p0.y, p1.z - p0.z);
        Eigen::Vector3f edge2(p2.x - p0.x, p2.y - p0.y, p2.z - p0.z);
        
        float area = edge1.cross(edge2).norm() * 0.5f;
        if (area > 1e-8f) { // Keep non-degenerate faces
            valid_polygons.push_back(polygon);
        } else {
            removed_faces++;
        }
    }
    
    mesh.polygons = valid_polygons;
    log("Removed " + std::to_string(removed_faces) + " degenerate faces");
    
    return true;
}

bool FaceReconstructionPipeline::checkAndFixAdjacentFace(const pcl::PolygonMesh& mesh, 
                                                        size_t face1_idx, size_t face2_idx,
                                                        uint32_t shared_v1, uint32_t shared_v2) {
    // Find the shared edge orientation in both faces
    const auto& face1 = mesh.polygons[face1_idx];
    const auto& face2 = mesh.polygons[face2_idx];
    
    // Find edge direction in face1
    int edge_dir_face1 = 0; // 1 for v1->v2, -1 for v2->v1
    for (size_t i = 0; i < 3; ++i) {
        uint32_t curr = face1.vertices[i];
        uint32_t next = face1.vertices[(i + 1) % 3];
        
        if (curr == shared_v1 && next == shared_v2) {
            edge_dir_face1 = 1;
            break;
        } else if (curr == shared_v2 && next == shared_v1) {
            edge_dir_face1 = -1;
            break;
        }
    }
    
    // Find edge direction in face2
    int edge_dir_face2 = 0;
    for (size_t i = 0; i < 3; ++i) {
        uint32_t curr = face2.vertices[i];
        uint32_t next = face2.vertices[(i + 1) % 3];
        
        if (curr == shared_v1 && next == shared_v2) {
            edge_dir_face2 = 1;
            break;
        } else if (curr == shared_v2 && next == shared_v1) {
            edge_dir_face2 = -1;
            break;
        }
    }
    
    // For consistent orientation, adjacent faces should have opposite edge directions
    return (edge_dir_face1 == edge_dir_face2);
}

bool FaceReconstructionPipeline::fixFaceOrientationConsistency(pcl::PolygonMesh& mesh) {
    log("Fixing face orientation consistency...");
    
    if (mesh.polygons.empty()) return false;
    
    std::vector<bool> visited(mesh.polygons.size(), false);
    
    // Build edge-to-face adjacency
    std::map<std::pair<uint32_t, uint32_t>, std::vector<size_t>> edge_to_faces;
    
    for (size_t face_idx = 0; face_idx < mesh.polygons.size(); ++face_idx) {
        if (mesh.polygons[face_idx].vertices.size() != 3) continue;
        
        for (size_t i = 0; i < 3; ++i) {
            uint32_t v1 = mesh.polygons[face_idx].vertices[i];
            uint32_t v2 = mesh.polygons[face_idx].vertices[(i + 1) % 3];
            
            auto edge = std::make_pair(std::min(v1, v2), std::max(v1, v2));
            edge_to_faces[edge].push_back(face_idx);
        }
    }
    
    // Propagate orientation starting from first face
    std::queue<size_t> to_process;
    if (!mesh.polygons.empty()) {
        visited[0] = true;
        to_process.push(0);
    }
    
    int flipped_faces = 0;
    
    while (!to_process.empty()) {
        size_t current_face = to_process.front();
        to_process.pop();
        
        if (mesh.polygons[current_face].vertices.size() != 3) continue;
        
        // Check all edges of current face
        for (size_t edge_idx = 0; edge_idx < 3; ++edge_idx) {
            uint32_t v1 = mesh.polygons[current_face].vertices[edge_idx];
            uint32_t v2 = mesh.polygons[current_face].vertices[(edge_idx + 1) % 3];
            
            auto edge = std::make_pair(std::min(v1, v2), std::max(v1, v2));
            
            // Find adjacent faces sharing this edge
            for (size_t adj_face_idx : edge_to_faces[edge]) {
                if (adj_face_idx == current_face || visited[adj_face_idx]) continue;
                if (mesh.polygons[adj_face_idx].vertices.size() != 3) continue;
                
                // Check if adjacent face has consistent orientation
                bool need_flip = checkAndFixAdjacentFace(mesh, current_face, adj_face_idx, v1, v2);
                
                if (need_flip) {
                    // Flip the adjacent face
                    std::swap(mesh.polygons[adj_face_idx].vertices[1], 
                            mesh.polygons[adj_face_idx].vertices[2]);
                    flipped_faces++;
                }
                
                visited[adj_face_idx] = true;
                to_process.push(adj_face_idx);
            }
        }
    }
    
    log("Flipped " + std::to_string(flipped_faces) + " faces for consistency");
    return true;
}

// Mesh orientation fix implementations
bool FaceReconstructionPipeline::fixFaceWindingOrder(pcl::PolygonMesh& mesh) {
    log("Fixing face winding order...");
    
    // Convert mesh to point cloud for normal computation
    pcl::PointCloud<pcl::PointXYZ>::Ptr vertices(new pcl::PointCloud<pcl::PointXYZ>);
    pcl::fromPCLPointCloud2(mesh.cloud, *vertices);
    
    // Compute normals
    pcl::PointCloud<pcl::Normal>::Ptr normals(new pcl::PointCloud<pcl::Normal>);
    pcl::NormalEstimation<pcl::PointXYZ, pcl::Normal> normal_estimator;
    pcl::search::KdTree<pcl::PointXYZ>::Ptr tree(new pcl::search::KdTree<pcl::PointXYZ>());
    
    normal_estimator.setInputCloud(vertices);
    normal_estimator.setSearchMethod(tree);
    normal_estimator.setKSearch(20);
    normal_estimator.compute(*normals);
    
    int flipped_faces = 0;
    
    // Check and fix each face
    for (size_t i = 0; i < mesh.polygons.size(); ++i) {
        if (mesh.polygons[i].vertices.size() != 3) continue;
        
        uint32_t v0_idx = mesh.polygons[i].vertices[0];
        uint32_t v1_idx = mesh.polygons[i].vertices[1];
        uint32_t v2_idx = mesh.polygons[i].vertices[2];
        
        if (v0_idx >= vertices->size() || v1_idx >= vertices->size() || v2_idx >= vertices->size()) {
            continue;
        }
        
        pcl::PointXYZ v0 = vertices->points[v0_idx];
        pcl::PointXYZ v1 = vertices->points[v1_idx];
        pcl::PointXYZ v2 = vertices->points[v2_idx];
        
        // Compute face normal using cross product
        Eigen::Vector3f edge1(v1.x - v0.x, v1.y - v0.y, v1.z - v0.z);
        Eigen::Vector3f edge2(v2.x - v0.x, v2.y - v0.y, v2.z - v0.z);
        Eigen::Vector3f face_normal = edge1.cross(edge2).normalized();
        
        // Get average vertex normal for this face
        Eigen::Vector3f avg_vertex_normal(0, 0, 0);
        if (v0_idx < normals->size() && v1_idx < normals->size() && v2_idx < normals->size()) {
            avg_vertex_normal += Eigen::Vector3f(normals->points[v0_idx].normal_x,
                                                normals->points[v0_idx].normal_y,
                                                normals->points[v0_idx].normal_z);
            avg_vertex_normal += Eigen::Vector3f(normals->points[v1_idx].normal_x,
                                                normals->points[v1_idx].normal_y,
                                                normals->points[v1_idx].normal_z);
            avg_vertex_normal += Eigen::Vector3f(normals->points[v2_idx].normal_x,
                                                normals->points[v2_idx].normal_y,
                                                normals->points[v2_idx].normal_z);
            avg_vertex_normal /= 3.0f;
            avg_vertex_normal.normalize();
            
            // Check if face normal and vertex normal are pointing in opposite directions
            float dot_product = face_normal.dot(avg_vertex_normal);
            if (dot_product < 0) {
                // Flip the face by swapping two vertices
                std::swap(mesh.polygons[i].vertices[1], mesh.polygons[i].vertices[2]);
                flipped_faces++;
            }
        }
    }
    
    log("Flipped " + std::to_string(flipped_faces) + " faces out of " + std::to_string(mesh.polygons.size()));
    return true;
}


bool FaceReconstructionPipeline::saveDeformedMesh(const Eigen::VectorXd& shape_coefficients,
                                                 const Eigen::VectorXd& expr_coefficients,
                                                 const fs::path& output_path) {
    if (!initialized_) {
        log("Error: Pipeline not initialized");
        return false;
    }
    
    log("=== Saving Deformed Mesh ===");
    
    try {
        // Get deformed shape in model space with coefficient bounds
        Eigen::VectorXd bounded_shape_coeffs = shape_coefficients;
        Eigen::VectorXd bounded_expr_coeffs = expr_coefficients;
        
    
        Eigen::VectorXd optimized_shape = optimizer_->getDeformedShape(bounded_shape_coeffs, bounded_expr_coeffs);
        std::vector<Eigen::Vector3f> final_model_cloud = optimizer_->extractPointsOfShape(optimized_shape);
        
        // Transform back to target space
        std::vector<Eigen::Vector3f> final_model_cloud_target_space = final_model_cloud;
        for (auto& point : final_model_cloud_target_space) {
            point = transformation_ * point;
        }
        
        // Convert to PCL point cloud
        pcl::PointCloud<pcl::PointXYZ>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZ>);
        cloud->points.reserve(final_model_cloud_target_space.size());
        
        for (const auto& point : final_model_cloud_target_space) {
            cloud->points.emplace_back(point.x(), point.y(), point.z());
        }
        
        // Generate mesh
        pcl::PolygonMesh mesh;
        h5_handler_.generateMesh(cloud, h5_handler_.getFaces(), mesh);
        
        // Apply mesh orientation fixes
        log("Applying mesh orientation fixes...");
        validateAndSmoothMesh(mesh);
        fixFaceWindingOrder(mesh);
        fixFaceOrientationConsistency(mesh);
        
        if (pcl::io::savePLYFile(output_path.string(), mesh) == 0) {
            log("Mesh saved to: " + output_path.string());
            return true;
        } else {
            log("Failed to save mesh to file.");
            return false;
        }
        
    } catch (const std::exception& e) {
        log("Error saving deformed mesh: " + std::string(e.what()));
        return false;
    }
}

bool FaceReconstructionPipeline::saveColoredTargetCloud(const fs::path& output_path) {
    if (!initialized_) {
        log("Error: Pipeline not initialized");
        return false;
    }
    
    log("=== Saving Colored Target Cloud ===");
    
    try {
        pcl::PointCloud<pcl::PointXYZRGB>::Ptr colored_target_cloud(new pcl::PointCloud<pcl::PointXYZRGB>());
        
        if (image_handler_.getColoredPointCloud(colored_target_cloud)) {
            if (pcl::io::savePLYFileBinary(output_path.string(), *colored_target_cloud) == 0) {
                log("Saved colored point cloud to: " + output_path.string());
                return true;
            } else {
                log("Failed to save colored point cloud!");
                return false;
            }
        } else {
            log("Failed to get colored point cloud!");
            return false;
        }
        
    } catch (const std::exception& e) {
        log("Error saving colored target cloud: " + std::string(e.what()));
        return false;
    }
}

bool FaceReconstructionPipeline::saveBackprojectedFaceTo2D(
    const Eigen::VectorXd& shape_coefficients,
    const Eigen::VectorXd& expr_coefficients,
    const fs::path& output_path) 
{
    try {
        // 1. Compute final mesh in target (camera) space
        Eigen::VectorXd optimized_shape = optimizer_->getDeformedShape(shape_coefficients, expr_coefficients);
        std::vector<Eigen::Vector3f> final_model_cloud = optimizer_->extractPointsOfShape(optimized_shape);

        for (auto& p : final_model_cloud)
            p = transformation_ * p;

        // 2. Convert to PCL cloud
        pcl::PointCloud<pcl::PointXYZ>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZ>());
        cloud->points.reserve(final_model_cloud.size());
        for (auto& p : final_model_cloud)
            cloud->points.emplace_back(p.x(), p.y(), p.z());

        // 3. Generate mesh
        pcl::PolygonMesh mesh;
        h5_handler_.generateMesh(cloud, h5_handler_.getFaces(), mesh);

        // 🔹 Apply the same mesh validation/orientation fixes as in saveDeformedMesh
        log("Applying mesh orientation fixes for 2D backprojection...");
        validateAndSmoothMesh(mesh);
        fixFaceWindingOrder(mesh);
        fixFaceOrientationConsistency(mesh);

        pcl::PointCloud<pcl::PointXYZ> mesh_vertices;
        pcl::fromPCLPointCloud2(mesh.cloud, mesh_vertices);

        // 4. Compute per-vertex normals (same as before)...
        std::vector<Eigen::Vector3f> vertexNormals(mesh_vertices.size(), Eigen::Vector3f::Zero());

        for (const auto& polygon : mesh.polygons) {
            if (polygon.vertices.size() < 3) continue;

            Eigen::Vector3f v0(mesh_vertices.points[polygon.vertices[0]].x,
                               mesh_vertices.points[polygon.vertices[0]].y,
                               mesh_vertices.points[polygon.vertices[0]].z);
            Eigen::Vector3f v1(mesh_vertices.points[polygon.vertices[1]].x,
                               mesh_vertices.points[polygon.vertices[1]].y,
                               mesh_vertices.points[polygon.vertices[1]].z);
            Eigen::Vector3f v2(mesh_vertices.points[polygon.vertices[2]].x,
                               mesh_vertices.points[polygon.vertices[2]].y,
                               mesh_vertices.points[polygon.vertices[2]].z);

            Eigen::Vector3f faceNormal = (v1 - v0).cross(v2 - v0).normalized();
            
            // Flip normals if they mostly face away from the camera
            if (faceNormal.dot(Eigen::Vector3f(0,0,1)) < 0) {
                faceNormal *= -1.0f;
            }

            for (int idx : polygon.vertices) {
                vertexNormals[idx] += faceNormal;
            }
        }

        for (auto& n : vertexNormals)
            n.normalize();

        // 5. Continue with shading and 2D overlay as before...
        cv::Mat colorFrame = image_handler_.getCurrentColorFrame();
        cv::Mat overlay = colorFrame.clone();
        cv::Mat cameraMatrix = image_handler_.getCameraMatrix(); // CV_32F

        auto projectPoint = [&](const Eigen::Vector3f& pt3D) -> cv::Point2f {
            float fx = cameraMatrix.at<float>(0,0);
            float fy = cameraMatrix.at<float>(1,1);
            float cx = cameraMatrix.at<float>(0,2);
            float cy = cameraMatrix.at<float>(1,2);

            return cv::Point2f(
                fx * (pt3D.x() / pt3D.z()) + cx,
                fy * (pt3D.y() / pt3D.z()) + cy
            );
        };

        Eigen::Vector3f lightDir(0.0f, -0.3f, 1.0f);
        lightDir.normalize();
        float ambient = 0.25f;
        float diffuse = 0.5f;

        for (const auto& polygon : mesh.polygons) {
            std::vector<cv::Point> pts2D;
            std::vector<int> intensities;

            for (int idx : polygon.vertices) {
                Eigen::Vector3f pt(mesh_vertices.points[idx].x,
                                   mesh_vertices.points[idx].y,
                                   mesh_vertices.points[idx].z);
                if (pt.z() <= 0) continue;

                cv::Point2f uv = projectPoint(pt);
                pts2D.emplace_back(cvRound(uv.x), cvRound(uv.y));

                float intensity = ambient + diffuse * std::max(0.0f, vertexNormals[idx].dot(lightDir));
                intensity = std::min(1.0f, std::max(0.0f, intensity));
                intensities.push_back(static_cast<int>(intensity * 255));
            }

            if (pts2D.size() >= 3) {
                int avgIntensity = std::accumulate(intensities.begin(), intensities.end(), 0) / intensities.size();
                cv::Scalar color(avgIntensity, avgIntensity, avgIntensity);
                std::vector<std::vector<cv::Point>> fillPolyPts = { pts2D };
                cv::fillPoly(overlay, fillPolyPts, color);
            }
        }

        cv::Mat blended;
        cv::addWeighted(colorFrame, 0.15, overlay, 0.85, 0, blended);

        return cv::imwrite(output_path.string(), blended);

    } catch (const std::exception& e) {
        log("Error saving backprojected mesh to 2D: " + std::string(e.what()));
        return false;
    }
}


void FaceReconstructionPipeline::transformVector3fInverse(
    const Eigen::Affine3f& transform,
    std::vector<Eigen::Vector3f>& landmarks) {
    
    Eigen::Affine3f inv_transform = transform.inverse();
    for (auto& point : landmarks) {
        point = inv_transform * point;
    }
}

void FaceReconstructionPipeline::transformNormalsInverse(
    const Eigen::Affine3f& transform,
    std::vector<Eigen::Vector3f>& normals) {
    
    // Inverse transpose of the rotation part
    Eigen::Matrix3f normal_transform = transform.linear().inverse().transpose();
    
    for (auto& normal : normals) {
        normal = normal_transform * normal;
        normal.normalize(); // Keep unit length
    }
}

void FaceReconstructionPipeline::log(const std::string& message) {
    if (config_.enable_logging) {
        std::cout << message << std::endl;
    }
}