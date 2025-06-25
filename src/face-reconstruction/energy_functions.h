#pragma once

#include "basel_face_model.h"
#include "camera_model.h"
#include <Eigen/Dense>
#include <opencv2/opencv.hpp>
#include <vector>

struct OptimizationParameters {
    Eigen::VectorXd shape_params;
    Eigen::VectorXd color_params;
    CameraParameters camera_params;
    
    OptimizationParameters(int shape_dim, int color_dim) {
        shape_params = Eigen::VectorXd::Zero(shape_dim);
        color_params = Eigen::VectorXd::Zero(color_dim);
    }
};

class EnergyFunctions {
public:
    EnergyFunctions(const BaselFaceModel& face_model, const cv::Mat& target_image);
    
    // Dense photometric energy E_dense
    double computeDenseEnergy(const OptimizationParameters& params) const;
    
    // Sparse landmark energy E_sparse
    double computeSparseEnergy(const OptimizationParameters& params,
                              const std::vector<cv::Point2f>& landmarks_2d,
                              const std::vector<int>& landmark_indices) const;
    
    // Regularization energy E_reg
    double computeRegularizationEnergy(const OptimizationParameters& params) const;
    
    // Total energy E = E_dense + w_sparse * E_sparse + w_reg * E_reg
    double computeTotalEnergy(const OptimizationParameters& params,
                             const std::vector<cv::Point2f>& landmarks_2d,
                             const std::vector<int>& landmark_indices,
                             double w_sparse = 1.0, double w_reg = 0.1) const;
    
    // Compute Jacobian for Gauss-Newton optimization
    Eigen::MatrixXd computeJacobian(const OptimizationParameters& params,
                                   const std::vector<cv::Point2f>& landmarks_2d,
                                   const std::vector<int>& landmark_indices) const;
    
    // Compute residuals
    Eigen::VectorXd computeResiduals(const OptimizationParameters& params,
                                    const std::vector<cv::Point2f>& landmarks_2d,
                                    const std::vector<int>& landmark_indices) const;
    
    void setWeights(double w_dense, double w_sparse, double w_reg) {
        w_dense_ = w_dense;
        w_sparse_ = w_sparse;
        w_reg_ = w_reg;
    }
    
private:
    const BaselFaceModel& face_model_;
    cv::Mat target_image_;
    cv::Mat target_gray_;
    
    double w_dense_;
    double w_sparse_;
    double w_reg_;
    
    // Helper functions
    double computePhotometricError(const Eigen::MatrixXd& rendered_vertices,
                                  const Eigen::MatrixXi& triangles,
                                  const CameraModel& camera) const;
    
    Eigen::VectorXd computeLandmarkResiduals(const OptimizationParameters& params,
                                           const std::vector<cv::Point2f>& landmarks_2d,
                                           const std::vector<int>& landmark_indices) const;
};