#include "basel_face_model.h"
#include <iostream>
#include <fstream>
#include <sstream>

// PCL
#include <pcl/common/io.h>
#include <pcl/filters/extract_indices.h>
#include <pcl/filters/passthrough.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/PolygonMesh.h>
#include <pcl/TextureMesh.h>

BaselFaceModel::BaselFaceModel()
    : num_vertices_(0), num_triangles_(0), num_shape_components_(0), num_color_components_(0) {
}

BaselFaceModel::~BaselFaceModel() {
}

bool BaselFaceModel::loadMesh(const std::string& mesh_path)
{
    std::cout << "Loading mesh from: " << mesh_path << std::endl;
    if (pcl::io::loadPLYFile(mesh_path, mesh_) != 0) {
        std::cerr << "Error: Could not load mesh from " << mesh_path << std::endl;
        return false;
    }

    num_vertices_ = mesh_.cloud.width * mesh_.cloud.height;
    num_triangles_ = mesh_.polygons.size();

    return true;
}

bool BaselFaceModel::loadModel(const std::string& data_dir) {
    std::string bfm_path = data_dir + "/model2019_fullHead_lvl1.ply";
    std::cout << "Loading Basel Face Model from: " << bfm_path << std::endl;

    std::ifstream ply_file(bfm_path);
    if (!ply_file.is_open()) {
        std::cerr << "Error: Cannot open BFM model file at " << bfm_path << std::endl;
        return false;
    }

    std::string line;
    bool in_header = true;
    int vertex_count = 0;
    int face_count = 0;
    
    // Parse PLY header
    while (std::getline(ply_file, line) && in_header) {
        if (line.find("element vertex") != std::string::npos) {
            vertex_count = std::stoi(line.substr(line.find_last_of(" ") + 1));
        } else if (line.find("element face") != std::string::npos) {
            face_count = std::stoi(line.substr(line.find_last_of(" ") + 1));
        } else if (line == "end_header") {
            in_header = false;
        }
    }

    if (vertex_count == 0) {
        std::cerr << "Error: No vertices found in PLY file" << std::endl;
        return false;
    }

    num_vertices_ = vertex_count;
    num_triangles_ = face_count;
    num_shape_components_ = 199;  // Standard BFM components
    num_color_components_ = 199;

    // Initialize mean shape from PLY vertices
    mean_shape_ = Eigen::MatrixXd::Zero(3 * num_vertices_, 1);
    mean_color_ = Eigen::MatrixXd::Zero(3 * num_vertices_, 1);

    // Read vertices
    for (int i = 0; i < num_vertices_; ++i) {
        if (!std::getline(ply_file, line)) {
            std::cerr << "Error: Unexpected end of file while reading vertices" << std::endl;
            return false;
        }
        
        std::istringstream iss(line);
        float x, y, z, r, g, b;
        if (iss >> x >> y >> z >> r >> g >> b) {
            mean_shape_(3 * i + 0) = x;
            mean_shape_(3 * i + 1) = y;
            mean_shape_(3 * i + 2) = z;
            mean_color_(3 * i + 0) = r / 255.0f;  // Normalize to [0,1]
            mean_color_(3 * i + 1) = g / 255.0f;
            mean_color_(3 * i + 2) = b / 255.0f;
        }
    }



    // Initialize PCA components (dummy for now - would need actual BFM data)
    shape_pca_ = Eigen::MatrixXd::Random(3 * num_vertices_, num_shape_components_) * 0.01;
    color_pca_ = Eigen::MatrixXd::Random(3 * num_vertices_, num_color_components_) * 0.01;

    // Initialize variance
    shape_variance_ = Eigen::VectorXd::Ones(num_shape_components_);
    color_variance_ = Eigen::VectorXd::Ones(num_color_components_);

    // Read triangles if present
    if (num_triangles_ > 0) {
        triangles_ = Eigen::MatrixXi::Zero(num_triangles_, 3);
        for (int i = 0; i < num_triangles_; ++i) {
            if (!std::getline(ply_file, line)) break;
            
            std::istringstream iss(line);
            int count, v1, v2, v3;
            if (iss >> count >> v1 >> v2 >> v3 && count == 3) {
                triangles_(i, 0) = v1;
                triangles_(i, 1) = v2;
                triangles_(i, 2) = v3;
            }
        }
    }

    ply_file.close();

    std::cout << "Basel Face Model loaded successfully!" << std::endl;
    std::cout << "Vertices: " << num_vertices_ << ", Triangles: " << num_triangles_ << std::endl;

    return true;
}

Eigen::MatrixXd BaselFaceModel::generateFace(const Eigen::VectorXd& shape_params,
                                            const Eigen::VectorXd& color_params) const {
    if (shape_params.size() != num_shape_components_ ||
        color_params.size() != num_color_components_) {
        throw std::invalid_argument("Parameter dimensions don't match model components");
    }

    // Generate shape: mean + PCA * params
    Eigen::MatrixXd shape = mean_shape_ + shape_pca_ * shape_params;

    // Generate color: mean + PCA * params
    Eigen::MatrixXd color = mean_color_ + color_pca_ * color_params;

    // Combine shape and color
    Eigen::MatrixXd face(6 * num_vertices_, 1);
    face.topRows(3 * num_vertices_) = shape;
    face.bottomRows(3 * num_vertices_) = color;

    return face;
}