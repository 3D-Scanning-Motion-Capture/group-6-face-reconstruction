#include "camera_model.h"
#include <cmath>

CameraModel::CameraModel(const CameraParameters& params) : params_(params) {
    updateIntrinsicMatrix();
}

void CameraModel::updateIntrinsicMatrix() {
    K_ << params_.fx, 0, params_.cx,
          0, params_.fy, params_.cy,
          0, 0, 1;
}

Eigen::MatrixXd CameraModel::project3Dto2D(const Eigen::MatrixXd& points_3d) const {
    if (points_3d.rows() != 3) {
        throw std::invalid_argument("Input points must be 3xN matrix");
    }
    
    int num_points = points_3d.cols();
    Eigen::MatrixXd points_2d(2, num_points);
    
    // Transform to camera coordinate system: R * X + t
    Eigen::MatrixXd camera_points = params_.R * points_3d;
    camera_points.colwise() += params_.t;
    
    // Project to image plane
    for (int i = 0; i < num_points; ++i) {
        double X = camera_points(0, i);
        double Y = camera_points(1, i);
        double Z = camera_points(2, i);
        
        if (std::abs(Z) < 1e-8) {
            Z = 1e-8; // Avoid division by zero
        }
        
        // Perspective projection
        double x = X / Z;
        double y = Y / Z;
        
        // Apply intrinsic parameters
        points_2d(0, i) = params_.fx * x + params_.cx;
        points_2d(1, i) = params_.fy * y + params_.cy;
    }
    
    return points_2d;
}

Eigen::Matrix<double, 3, 4> CameraModel::getProjectionMatrix() const {
    Eigen::Matrix<double, 3, 4> P;
    P.leftCols(3) = K_ * params_.R;
    P.rightCols(1) = K_ * params_.t;
    return P;
}

Eigen::Matrix3d CameraModel::getIntrinsicMatrix() const {
    return K_;
}

void CameraModel::updateParameters(const CameraParameters& params) {
    params_ = params;
    updateIntrinsicMatrix();
}

Eigen::Matrix3d CameraModel::rodrigues(const Eigen::Vector3d& rvec) {
    double theta = rvec.norm();
    
    if (theta < 1e-8) {
        return Eigen::Matrix3d::Identity();
    }
    
    Eigen::Vector3d k = rvec / theta;
    Eigen::Matrix3d K;
    K << 0, -k(2), k(1),
         k(2), 0, -k(0),
         -k(1), k(0), 0;
    
    // Rodrigues' formula
    Eigen::Matrix3d R = Eigen::Matrix3d::Identity() + 
                       std::sin(theta) * K + 
                       (1 - std::cos(theta)) * K * K;
    
    return R;
}

Eigen::Vector3d CameraModel::rodriguesInv(const Eigen::Matrix3d& R) {
    double trace = R.trace();
    double theta = std::acos((trace - 1) / 2);
    
    if (std::abs(theta) < 1e-8) {
        return Eigen::Vector3d::Zero();
    }
    
    Eigen::Vector3d k;
    k(0) = R(2, 1) - R(1, 2);
    k(1) = R(0, 2) - R(2, 0);
    k(2) = R(1, 0) - R(0, 1);
    
    k = k / (2 * std::sin(theta));
    
    return theta * k;
}