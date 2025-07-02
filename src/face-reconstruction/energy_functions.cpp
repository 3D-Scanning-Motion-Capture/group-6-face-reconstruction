#include "energy_functions.h"
#include <cmath>

EnergyFunctions::EnergyFunctions(const BaselFaceModel& face_model, const cv::Mat& target_image)
    : face_model_(face_model), target_image_(target_image), 
      w_dense_(1.0), w_sparse_(1.0), w_reg_(0.1) {
    
    if (target_image.channels() == 3) {
        cv::cvtColor(target_image, target_gray_, cv::COLOR_BGR2GRAY);
    } else {
        target_gray_ = target_image.clone();
    }
}

double EnergyFunctions::computeDenseEnergy(const OptimizationParameters& params) const {
    // Generate 3D face from parameters
    Eigen::MatrixXd face = face_model_.generateFace(params.shape_params, params.color_params);
    
    // Extract shape (first 3*N vertices)
    int num_vertices = face_model_.getNumVertices();
    Eigen::MatrixXd vertices_3d = face.topRows(3 * num_vertices);
    vertices_3d.resize(3, num_vertices);
    
    // Create camera model and project to 2D
    CameraModel camera(params.camera_params);
    Eigen::MatrixXd projected_2d = camera.project3Dto2D(vertices_3d);
    
    // Compute photometric error (simplified - would need proper rendering)
    double photometric_error = 0.0;
    int valid_pixels = 0;
    
    for (int i = 0; i < projected_2d.cols(); ++i) {
        int x = static_cast<int>(projected_2d(0, i));
        int y = static_cast<int>(projected_2d(1, i));
        
        if (x >= 0 && x < target_image_.cols && y >= 0 && y < target_image_.rows) {
            // Extract color from generated face
            double r = face(3 * num_vertices + 3 * i + 0);
            double g = face(3 * num_vertices + 3 * i + 1);
            double b = face(3 * num_vertices + 3 * i + 2);
            double rendered_gray = 0.299 * r + 0.587 * g + 0.114 * b;
            
            // Get target pixel value
            double target_gray = target_gray_.at<uchar>(y, x) / 255.0;
            
            // Compute squared difference
            double diff = rendered_gray - target_gray;
            photometric_error += diff * diff;
            valid_pixels++;
        }
    }
    
    return valid_pixels > 0 ? photometric_error / valid_pixels : 0.0;
}

double EnergyFunctions::computeSparseEnergy(const OptimizationParameters& params,
                                          const std::vector<cv::Point2f>& landmarks_2d,
                                          const std::vector<int>& landmark_indices) const {
    
    Eigen::VectorXd residuals = computeLandmarkResiduals(params, landmarks_2d, landmark_indices);
    return 0.5 * residuals.squaredNorm();
}

double EnergyFunctions::computeRegularizationEnergy(const OptimizationParameters& params) const {
    // L2 regularization on shape and color parameters
    double shape_reg = 0.0;
    double color_reg = 0.0;
    
    Eigen::VectorXd shape_variance = face_model_.getShapeVariance();
    Eigen::VectorXd color_variance = face_model_.getColorVariance();
    
    // Weighted by inverse variance (Mahalanobis distance)
    for (int i = 0; i < params.shape_params.size(); ++i) {
        if (shape_variance(i) > 1e-8) {
            shape_reg += (params.shape_params(i) * params.shape_params(i)) / shape_variance(i);
        }
    }
    
    for (int i = 0; i < params.color_params.size(); ++i) {
        if (color_variance(i) > 1e-8) {
            color_reg += (params.color_params(i) * params.color_params(i)) / color_variance(i);
        }
    }
    
    return 0.5 * (shape_reg + color_reg);
}

double EnergyFunctions::computeTotalEnergy(const OptimizationParameters& params,
                                         const std::vector<cv::Point2f>& landmarks_2d,
                                         const std::vector<int>& landmark_indices,
                                         double w_sparse, double w_reg) const {
    
    double E_dense = computeDenseEnergy(params);
    double E_sparse = computeSparseEnergy(params, landmarks_2d, landmark_indices);
    double E_reg = computeRegularizationEnergy(params);
    
    return w_dense_ * E_dense + w_sparse * E_sparse + w_reg * E_reg;
}

Eigen::VectorXd EnergyFunctions::computeLandmarkResiduals(const OptimizationParameters& params,
                                                        const std::vector<cv::Point2f>& landmarks_2d,
                                                        const std::vector<int>& landmark_indices) const {
    
    if (landmarks_2d.size() != landmark_indices.size()) {
        throw std::invalid_argument("Landmarks and indices size mismatch");
    }
    
    // Generate 3D face
    Eigen::MatrixXd face = face_model_.generateFace(params.shape_params, params.color_params);
    int num_vertices = face_model_.getNumVertices();
    Eigen::MatrixXd vertices_3d = face.topRows(3 * num_vertices);
    vertices_3d.resize(3, num_vertices);
    
    // Project to 2D
    CameraModel camera(params.camera_params);
    Eigen::MatrixXd projected_2d = camera.project3Dto2D(vertices_3d);
    
    // Compute residuals
    Eigen::VectorXd residuals(2 * landmarks_2d.size());
    
    for (size_t i = 0; i < landmarks_2d.size(); ++i) {
        int vertex_idx = landmark_indices[i];
        
        if (vertex_idx >= 0 && vertex_idx < num_vertices) {
            double proj_x = projected_2d(0, vertex_idx);
            double proj_y = projected_2d(1, vertex_idx);
            
            residuals[2 * i] = proj_x - landmarks_2d[i].x;
            residuals[2 * i + 1] = proj_y - landmarks_2d[i].y;
        } else {
            residuals[2 * i] = 0.0;
            residuals[2 * i + 1] = 0.0;
        }
    }
    
    return residuals;
}

Eigen::VectorXd EnergyFunctions::computeResiduals(const OptimizationParameters& params,
                                                const std::vector<cv::Point2f>& landmarks_2d,
                                                const std::vector<int>& landmark_indices) const {
    
    return computeLandmarkResiduals(params, landmarks_2d, landmark_indices);
}

Eigen::MatrixXd EnergyFunctions::computeJacobian(const OptimizationParameters& params,
                                               const std::vector<cv::Point2f>& landmarks_2d,
                                               const std::vector<int>& landmark_indices) const {
    
    // Numerical differentiation for Jacobian computation
    const double epsilon = 1e-6;
    int num_residuals = 2 * landmarks_2d.size();
    int num_params = params.shape_params.size() + params.color_params.size() + 6; // 6 for camera (3 rotation + 3 translation)
    
    Eigen::MatrixXd jacobian(num_residuals, num_params);
    
    // Current residuals
    Eigen::VectorXd residuals_current = computeResiduals(params, landmarks_2d, landmark_indices);
    
    // Perturb shape parameters
    OptimizationParameters params_perturbed = params;
    for (int i = 0; i < params.shape_params.size(); ++i) {
        params_perturbed.shape_params[i] += epsilon;
        Eigen::VectorXd residuals_perturbed = computeResiduals(params_perturbed, landmarks_2d, landmark_indices);
        jacobian.col(i) = (residuals_perturbed - residuals_current) / epsilon;
        params_perturbed.shape_params[i] -= epsilon;
    }
    
    // Perturb color parameters
    int offset = params.shape_params.size();
    for (int i = 0; i < params.color_params.size(); ++i) {
        params_perturbed.color_params[i] += epsilon;
        Eigen::VectorXd residuals_perturbed = computeResiduals(params_perturbed, landmarks_2d, landmark_indices);
        jacobian.col(offset + i) = (residuals_perturbed - residuals_current) / epsilon;
        params_perturbed.color_params[i] -= epsilon;
    }
    
    return jacobian;
}