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

    
private:
    CameraParameters params_;
    Eigen::Matrix3d K_; // intrinsic matrix
    
    void updateIntrinsicMatrix();
};