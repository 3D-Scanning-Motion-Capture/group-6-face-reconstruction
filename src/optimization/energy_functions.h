#pragma once

#include <vector>
#include <Eigen/Dense>
#include "nanoflann.hpp"

// Wrapper to expose std::vector<Eigen::Vector3f> to nanoflann
struct EigenPointCloud {
    std::vector<Eigen::Vector3f> pts;

    inline size_t kdtree_get_point_count() const { return pts.size(); }

    inline float kdtree_get_pt(const size_t idx, const size_t dim) const {
        return pts[idx][dim];
    }

    template <class BBOX>
    bool kdtree_get_bbox(BBOX&) const { return false; }
};

class EnergyFunctions {
public:
    EnergyFunctions(const std::vector<Eigen::Vector3f>& target_points,
                    const std::vector<Eigen::Vector3f>& target_normals,
                    const std::vector<Eigen::Vector3f>& target_landmarks,
                    const Eigen::VectorXd& identity_stds,
                    const Eigen::Matrix3f& intrinsics);

    double computeDenseGeometricEnergy(const std::vector<Eigen::Vector3f>& source_points) const;

    double computeIdentityRegularizationLoss(const Eigen::VectorXd& identity_params) const;

    double computeLandmarkReprojectionLoss(const std::vector<Eigen::Vector3f>& source_landmarks_3D) const;

    double computeTotalEnergy(
        const std::vector<Eigen::Vector3f>& source_points,
        const std::vector<Eigen::Vector3f>& source_landmarks_3D,
        const Eigen::VectorXd& identity_params,
        double w_dense = 1.0,
        double w_landmark = 1.0,
        double w_identity = 1.0
    ) const;

private:
    EigenPointCloud target_cloud_wrapper_;
    const std::vector<Eigen::Vector3f>& target_normals_;
    const std::vector<Eigen::Vector3f>& target_landmarks_;
    const Eigen::VectorXd& identity_stds_;
    const Eigen::Matrix3f& intrinsics_;

    using KDTree = nanoflann::KDTreeSingleIndexAdaptor<
        nanoflann::L2_Simple_Adaptor<float, EigenPointCloud>,
        EigenPointCloud,
        3>;

    KDTree kdtree_;
};


