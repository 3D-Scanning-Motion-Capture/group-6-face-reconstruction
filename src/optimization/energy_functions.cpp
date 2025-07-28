#include "energy_functions.h"

EnergyFunctions::EnergyFunctions(
    const std::vector<Eigen::Vector3f>& target_points,
    const std::vector<Eigen::Vector3f>& target_normals,
    const std::vector<Eigen::Vector3f>& target_landmarks,
    const Eigen::VectorXd& identity_stds,
    const Eigen::Matrix3f& intrinsics)
    : target_cloud_wrapper_{target_points},
      target_normals_(target_normals),
      target_landmarks_(target_landmarks),
      identity_stds_(identity_stds),
      intrinsics_(intrinsics),
      kdtree_(3, target_cloud_wrapper_, nanoflann::KDTreeSingleIndexAdaptorParams(10))
{
    kdtree_.buildIndex();
}

double EnergyFunctions::computeDenseGeometricEnergy(const std::vector<Eigen::Vector3f>& source_points) const {
    double point_to_point_sum = 0.0;
    double point_to_plane_sum = 0.0;

    for (const auto& p : source_points) {
        float query[3] = {p.x(), p.y(), p.z()};
        unsigned int nearest_idx;
        float out_dist_sqr;

        kdtree_.knnSearch(query, 1, &nearest_idx, &out_dist_sqr);

        const Eigen::Vector3f& q = target_cloud_wrapper_.pts[nearest_idx];
        const Eigen::Vector3f& n = target_normals_[nearest_idx];

        Eigen::Vector3f diff = p - q;
        point_to_point_sum += diff.squaredNorm();
        point_to_plane_sum += std::pow(diff.dot(n.normalized()), 2.0f);
    }

    return point_to_point_sum + point_to_plane_sum;
}

double EnergyFunctions::computeIdentityRegularizationLoss(
    const Eigen::VectorXd& identity_params
) const {
    if (identity_params.size() != identity_stds_.size()) {
        throw std::runtime_error("Size mismatch: identity_params and identity_stds must have the same size.");
    }

    // Element-wise normalization and squared L2 norm
    Eigen::VectorXd normalized = identity_params.array() / identity_stds_.array();
    return normalized.squaredNorm();  // ∑ (αᵢ / σᵢ)²
}


double EnergyFunctions::computeLandmarkReprojectionLoss(
    const std::vector<Eigen::Vector3f>& source_landmarks_3D
) const {
    if (source_landmarks_3D.size() != target_landmarks_.size()) {
        throw std::runtime_error("Source and target landmark sizes do not match.");
    }

    double total_loss = 0.0;

    for (size_t i = 0; i < source_landmarks_3D.size(); ++i) {
        const Eigen::Vector3f& src = source_landmarks_3D[i];
        const Eigen::Vector3f& tgt = target_landmarks_[i];

        // Project both to image space
        Eigen::Vector3f proj_src = intrinsics_ * src;
        Eigen::Vector3f proj_tgt = intrinsics_ * tgt;

        Eigen::Vector2f src_2D = proj_src.head<2>() / proj_src.z();
        Eigen::Vector2f tgt_2D = proj_tgt.head<2>() / proj_tgt.z();

        total_loss += (src_2D - tgt_2D).squaredNorm();  // L2^2 in image space
    }

    return total_loss;
}


double EnergyFunctions::computeTotalEnergy(
    const std::vector<Eigen::Vector3f>& source_points,
    const std::vector<Eigen::Vector3f>& source_landmarks_3D,
    const Eigen::VectorXd& identity_params,
    double w_dense,
    double w_landmark,
    double w_identity
) const {
    double dense_energy = computeDenseGeometricEnergy(source_points);
    double landmark_energy = computeLandmarkReprojectionLoss(source_landmarks_3D);
    double identity_energy = computeIdentityRegularizationLoss(identity_params);

    return w_dense * dense_energy + w_landmark * landmark_energy + w_identity * identity_energy;
}
