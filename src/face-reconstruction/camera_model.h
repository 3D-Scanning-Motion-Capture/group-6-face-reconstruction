#pragma once

#include <Eigen/Dense>
#include <opencv2/opencv.hpp>

struct CameraParameters {
    double fx, fy;  // focal lengths
    double cx, cy;  // principal point
    Eigen::Matrix3d R;  // rotation matrix
    Eigen::Vector3d t;  // translation vector
    
    CameraParameters() {
        fx = fy = 500.0;
        cx = cy = 320.0;
        R = Eigen::Matrix3d::Identity();
        t = Eigen::Vector3d::Zero();
    }
};

class CameraModel {
public:
    CameraModel(const CameraParameters& params);
    
    // Project 3D points to 2D image coordinates
    Eigen::MatrixXd project3Dto2D(const Eigen::MatrixXd& points_3d) const;
    
    // Get projection matrix P = K[R|t]
    Eigen::Matrix<double, 3, 4> getProjectionMatrix() const;
    
    // Get intrinsic matrix K
    Eigen::Matrix3d getIntrinsicMatrix() const;
    
    // Update camera parameters
    void updateParameters(const CameraParameters& params);
    
    // Convert rotation vector to rotation matrix
    static Eigen::Matrix3d rodrigues(const Eigen::Vector3d& rvec);
    
    // Convert rotation matrix to rotation vector
    static Eigen::Vector3d rodriguesInv(const Eigen::Matrix3d& R);
    
    CameraParameters getParameters() const { return params_; }
    
private:
    CameraParameters params_;
    Eigen::Matrix3d K_; // intrinsic matrix
    
    void updateIntrinsicMatrix();
};