#pragma once

#include <ceres/ceres.h>
#include <ceres/rotation.h>
#include <Eigen/Dense>
#include <vector>
#include <limits>
#include <cmath>


#include "nanoflann.hpp"

struct PointCloudAdaptor {
    const std::vector<Eigen::Vector3f>& pts;

    PointCloudAdaptor(const std::vector<Eigen::Vector3f>& points) : pts(points) {}

    inline size_t kdtree_get_point_count() const { return pts.size(); }

    inline float kdtree_get_pt(const size_t idx, const size_t dim) const {
        return pts[idx][dim];
    }

    template <class BBOX>
    bool kdtree_get_bbox(BBOX&) const { return false; }  // Not used
};

using KDTree = nanoflann::KDTreeSingleIndexAdaptor<
    nanoflann::L2_Simple_Adaptor<float, PointCloudAdaptor>,
    PointCloudAdaptor,
    3 /* dim */
>;

// ======================== COST FUNCTIONS ==========================

// Dense point-to-point residual
struct DenseResidual {
    DenseResidual(const Eigen::VectorXd& mean_shape,
                  const Eigen::MatrixXd& basis_shape,
                  const Eigen::Vector3f& target_point,
                  int vertex_index)
        : mean_shape_(mean_shape),
          basis_shape_(basis_shape),
          target_point_(target_point),
          vertex_index_(vertex_index) {}

    template <typename T>
    bool operator()(const T* const coeffs, T* residuals) const {
        for (int j = 0; j < 3; ++j) {
            T value = T(mean_shape_(3 * vertex_index_ + j));
            for (int k = 0; k < basis_shape_.cols(); ++k) {
                value += T(basis_shape_(3 * vertex_index_ + j, k)) * coeffs[k];
            }
            residuals[j] = value - T(target_point_[j]);
        }
        return true;
    }

    const Eigen::VectorXd mean_shape_;
    const Eigen::MatrixXd basis_shape_;
    const Eigen::Vector3f target_point_;
    const int vertex_index_;
};


// Sparse landmark projection residual
struct LandmarkResidual {
    LandmarkResidual(const Eigen::Vector3f& model_point, const Eigen::Vector3f& target_point, const Eigen::Matrix3f& intrinsics)
        : model_point_(model_point), target_point_(target_point), intrinsics_(intrinsics) {}

    template <typename T>
    bool operator()(const T* const coeffs, T* residuals) const {
        T px = T(model_point_.x()) + coeffs[0];
        T py = T(model_point_.y()) + coeffs[1];
        T pz = T(model_point_.z()) + coeffs[2];

        T u = T(intrinsics_(0, 0)) * px / pz + T(intrinsics_(0, 2));
        T v = T(intrinsics_(1, 1)) * py / pz + T(intrinsics_(1, 2));

        residuals[0] = u - T(target_point_.x());
        residuals[1] = v - T(target_point_.y());
        return true;
    }

    static ceres::CostFunction* Create(const Eigen::Vector3f& model_point, const Eigen::Vector3f& target_point, const Eigen::Matrix3f& intrinsics) {
        return new ceres::AutoDiffCostFunction<LandmarkResidual, 2, 3>(new LandmarkResidual(model_point, target_point, intrinsics));
    }

    Eigen::Vector3f model_point_;
    Eigen::Vector3f target_point_;
    Eigen::Matrix3f intrinsics_;
};

// Regularization residual
struct RegularizationResidual {
    RegularizationResidual(double stddev) : stddev_(stddev) {}

    template <typename T>
    bool operator()(const T* const coeff, T* residual) const {
        residual[0] = coeff[0] / T(stddev_);
        return true;
    }

    static ceres::CostFunction* Create(double stddev) {
        return new ceres::AutoDiffCostFunction<RegularizationResidual, 1, 1>(new RegularizationResidual(stddev));
    }

    double stddev_;
};

// ======================== OPTIMIZER CLASS ==========================

class FaceOptimizer {
public:
    FaceOptimizer(
        const Eigen::VectorXd& mean_shape,
        const Eigen::MatrixXd& basis_shape,
        const Eigen::VectorXd& var_shape,
        const Eigen::Matrix3f& intrinsics
    )
        : mean_shape_(mean_shape),
          basis_shape_(basis_shape),
          var_shape_(var_shape),
          intrinsics_(intrinsics)
    {
        n_vertices_ = mean_shape.size() / 3;
        n_coeffs_ = var_shape.size();
        coeffs_.resize(n_coeffs_, 0.0);
        target_adaptor_ = nullptr;
        kd_tree_ = nullptr;
    }

    void setTarget(
    const std::vector<Eigen::Vector3f>& target_cloud,
    const std::vector<Eigen::Vector3f>& target_normals,
    const std::vector<Eigen::Vector3f>& target_landmarks
    ) {
        target_cloud_ = target_cloud;
        target_normals_ = target_normals;
        target_landmarks_ = target_landmarks;

        if (kd_tree_) delete kd_tree_;
        if (target_adaptor_) delete target_adaptor_;

        target_adaptor_ = new PointCloudAdaptor(target_cloud_);
        kd_tree_ = new KDTree(3, *target_adaptor_, nanoflann::KDTreeSingleIndexAdaptorParams(10));
        kd_tree_->buildIndex();
    }

    void setModelLandmarkIndices(const std::vector<int>& indices) {
        model_landmark_indices_ = indices;
    }

    void optimize(int max_iterations = 50) {
        ceres::Problem problem;

        // Add regularization
        for (int i = 0; i < n_coeffs_; ++i) {
            double stddev = std::sqrt(var_shape_(i));
            ceres::CostFunction* cost = RegularizationResidual::Create(stddev);
            problem.AddResidualBlock(cost, nullptr, &coeffs_[i]);  // ✅ size = 1
        }


        // Compute current model shape with initial coeffs
        Eigen::VectorXd model_shape = mean_shape_ + basis_shape_ * Eigen::Map<Eigen::VectorXd>(coeffs_.data(), coeffs_.size());
        std::vector<Eigen::Vector3f> model_cloud = extractVertices(model_shape);

        // Dense residuals (nearest neighbor search)
        int num_coeffs = static_cast<int>(basis_shape_.cols());

        for (size_t i = 0; i < model_cloud.size(); ++i) {
            const Eigen::Vector3f& model_pt = model_cloud[i];
            const Eigen::Vector3f target_pt = findNearest(model_pt);

            auto* cost = new ceres::AutoDiffCostFunction<DenseResidual, 3, ceres::DYNAMIC>(
                new DenseResidual(mean_shape_, basis_shape_, target_pt, static_cast<int>(i)),
                3, num_coeffs);

            problem.AddResidualBlock(cost, new ceres::HuberLoss(1.0), coeffs_.data());
        }

        for (size_t i = 0; i < model_landmark_indices_.size(); ++i) {
            int idx = model_landmark_indices_[i];
            const Eigen::Vector3f& model_lm = model_cloud[idx];
            const Eigen::Vector3f& target_lm = target_landmarks_[i];

            ceres::CostFunction* cost = LandmarkResidual::Create(model_lm, target_lm, intrinsics_);
            problem.AddResidualBlock(cost, nullptr, coeffs_.data());
        }

        ceres::Solver::Options options;
        options.linear_solver_type = ceres::DENSE_QR;
        options.max_num_iterations = max_iterations;
        options.minimizer_progress_to_stdout = true;

        ceres::Solver::Summary summary;
        ceres::Solve(options, &problem, &summary);
        std::cout << summary.FullReport() << std::endl;
    }

    ~FaceOptimizer() {
        if (kd_tree_) {
            delete kd_tree_;
            kd_tree_ = nullptr;
        }
        if (target_adaptor_) {
            delete target_adaptor_;
            target_adaptor_ = nullptr;
        }
    }

    const std::vector<double>& getCoefficients() const {
        return coeffs_;
    }

    Eigen::VectorXd getReconstructedShape() const {
        return mean_shape_ + basis_shape_ * Eigen::Map<const Eigen::VectorXd>(coeffs_.data(), coeffs_.size());
    }

    std::vector<Eigen::Vector3f> extractVertices(const Eigen::VectorXd& shape) const {
        std::vector<Eigen::Vector3f> vertices;
        vertices.reserve(n_vertices_);
        for (int i = 0; i < n_vertices_; ++i) {
            vertices.emplace_back(
                static_cast<float>(shape[3 * i + 0]),
                static_cast<float>(shape[3 * i + 1]),
                static_cast<float>(shape[3 * i + 2])
            );
        }
        return vertices;
    }

private:
    Eigen::Vector3f findNearest(const Eigen::Vector3f& point) const {
        float query_pt[3] = { point.x(), point.y(), point.z() };
        size_t ret_index;
        float out_dist_sqr;
        nanoflann::KNNResultSet<float> resultSet(1);
        resultSet.init(&ret_index, &out_dist_sqr);
        kd_tree_->findNeighbors(resultSet, query_pt, nanoflann::SearchParameters(10));
        return target_cloud_[ret_index];
    }

    Eigen::VectorXd mean_shape_;
    Eigen::MatrixXd basis_shape_;
    Eigen::VectorXd var_shape_;
    Eigen::Matrix3f intrinsics_;

    std::vector<Eigen::Vector3f> target_cloud_;
    std::vector<Eigen::Vector3f> target_normals_;
    std::vector<Eigen::Vector3f> target_landmarks_;
    std::vector<int> model_landmark_indices_;

    PointCloudAdaptor* target_adaptor_;
    KDTree* kd_tree_;

    std::vector<double> coeffs_;
    int n_vertices_;
    int n_coeffs_;
};
