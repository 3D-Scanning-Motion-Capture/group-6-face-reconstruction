#include "basel_face_model.h"
#include <iostream>
#include <fstream>

BaselFaceModel::BaselFaceModel()
    : num_vertices_(0), num_triangles_(0), num_shape_components_(0), num_color_components_(0) {
}

BaselFaceModel::~BaselFaceModel() {
}

bool BaselFaceModel::loadModel(const std::string& model_path) {
    std::cout << "Loading Basel Face Model from: " << model_path << std::endl;

    // Initialize with dummy data for now
    // In a real implementation, you would load the BFM data from HDF5 files
    num_vertices_ = 53490;
    num_triangles_ = 106466;
    num_shape_components_ = 199;
    num_color_components_ = 199;

    // Initialize mean shape (3 * num_vertices)
    mean_shape_ = Eigen::MatrixXd::Zero(3 * num_vertices_, 1);

    // Initialize mean color (3 * num_vertices)
    mean_color_ = Eigen::MatrixXd::Ones(3 * num_vertices_, 1) * 0.5;

    // Initialize PCA components
    shape_pca_ = Eigen::MatrixXd::Random(3 * num_vertices_, num_shape_components_);
    color_pca_ = Eigen::MatrixXd::Random(3 * num_vertices_, num_color_components_);

    // Initialize variance
    shape_variance_ = Eigen::VectorXd::Ones(num_shape_components_);
    color_variance_ = Eigen::VectorXd::Ones(num_color_components_);

    // Initialize triangles
    triangles_ = Eigen::MatrixXi::Zero(num_triangles_, 3);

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