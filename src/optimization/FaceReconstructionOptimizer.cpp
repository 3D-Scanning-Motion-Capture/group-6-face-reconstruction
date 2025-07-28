#pragma once

#include <vector>
#include <ceres/ceres.h>
#include <Eigen/Dense>
#include <Eigen/Core>
#include <memory>

class FaceReconstructionOptimizer {
public:
    // Constructor
    FaceReconstructionOptimizer(
        const Eigen::VectorXd& mean_shape,
        const Eigen::MatrixXd& basis_shape,
        const Eigen::VectorXd& var_shape,
        const std::vector<Eigen::Vector3f>& target_cloud,
        const std::vector<Eigen::Vector3f>& target_normals,
        const std::vector<Eigen::Vector3f>& target_landmarks,
        const Eigen::Matrix3f& intrinsics,
        const std::vector<int>& landmark_indices
    );

    // Main optimization function
    bool optimize(Eigen::VectorXd& shape_coefficients, int max_iterations = 1000);

    // Public helper functions for accessing results
    std::vector<Eigen::Vector3f> extractPointsOfShape(const Eigen::VectorXd& shape) const;
    std::vector<Eigen::Vector3f> getDeformedModelLandmarks(const Eigen::VectorXd& shape_coefficients) const;
    Eigen::VectorXd getDeformedShape(const Eigen::VectorXd& shape_coefficients) const;
    bool saveDeformedModelAsPLY(const Eigen::VectorXd& shape_coefficients, 
                               const std::string& filename) const;

private:
    // Custom cost function using analytical derivatives
    class DenseCostFunction : public ceres::CostFunction {
    public:
        DenseCostFunction(const Eigen::Vector3f& target_point,
                         const Eigen::VectorXd& mean_shape,
                         const Eigen::MatrixXd& basis_shape,
                         int vertex_index)
            : target_point_(target_point), mean_shape_(mean_shape),
              basis_shape_(basis_shape), vertex_index_(vertex_index) {
            
            set_num_residuals(3);
            mutable_parameter_block_sizes()->push_back(basis_shape.cols());
        }

        bool Evaluate(double const* const* parameters,
                     double* residuals,
                     double** jacobians) const override {
            
            const double* shape_coeffs = parameters[0];
            int num_coeffs = basis_shape_.cols();
            
            // Extract mean position for this vertex
            double mean_x = mean_shape_(vertex_index_ * 3 + 0);
            double mean_y = mean_shape_(vertex_index_ * 3 + 1);
            double mean_z = mean_shape_(vertex_index_ * 3 + 2);

            // Apply shape deformation: modified_shape = mean_shape + basis_shape @ coeffs
            double deformed_x = mean_x;
            double deformed_y = mean_y;
            double deformed_z = mean_z;

            for (int i = 0; i < num_coeffs; ++i) {
                deformed_x += basis_shape_(vertex_index_ * 3 + 0, i) * shape_coeffs[i];
                deformed_y += basis_shape_(vertex_index_ * 3 + 1, i) * shape_coeffs[i];
                deformed_z += basis_shape_(vertex_index_ * 3 + 2, i) * shape_coeffs[i];
            }

            // L2 distance to target point
            residuals[0] = deformed_x - target_point_.x();
            residuals[1] = deformed_y - target_point_.y();
            residuals[2] = deformed_z - target_point_.z();

            // Compute jacobians if requested
            if (jacobians != nullptr && jacobians[0] != nullptr) {
                for (int i = 0; i < num_coeffs; ++i) {
                    jacobians[0][0 * num_coeffs + i] = basis_shape_(vertex_index_ * 3 + 0, i); // d(res_x)/d(coeff_i)
                    jacobians[0][1 * num_coeffs + i] = basis_shape_(vertex_index_ * 3 + 1, i); // d(res_y)/d(coeff_i)
                    jacobians[0][2 * num_coeffs + i] = basis_shape_(vertex_index_ * 3 + 2, i); // d(res_z)/d(coeff_i)
                }
            }

            return true;
        }

    private:
        const Eigen::Vector3f target_point_;
        const Eigen::VectorXd& mean_shape_;
        const Eigen::MatrixXd& basis_shape_;
        int vertex_index_;
    };

    class SparseCostFunction : public ceres::CostFunction {
    public:
        SparseCostFunction(const Eigen::Vector3f& target_landmark,
                          const Eigen::VectorXd& mean_shape,
                          const Eigen::MatrixXd& basis_shape,
                          const Eigen::Matrix3f& intrinsics,
                          int landmark_index)
            : target_landmark_(target_landmark), mean_shape_(mean_shape),
              basis_shape_(basis_shape), intrinsics_(intrinsics), 
              landmark_index_(landmark_index) {
            
            set_num_residuals(2);
            mutable_parameter_block_sizes()->push_back(basis_shape.cols());
        }

        bool Evaluate(double const* const* parameters,
                     double* residuals,
                     double** jacobians) const override {
            
            const double* shape_coeffs = parameters[0];
            int num_coeffs = basis_shape_.cols();

            // Extract mean position for this landmark
            double mean_x = mean_shape_(landmark_index_ * 3 + 0);
            double mean_y = mean_shape_(landmark_index_ * 3 + 1);
            double mean_z = mean_shape_(landmark_index_ * 3 + 2);

            // Apply shape deformation
            double deformed_x = mean_x;
            double deformed_y = mean_y;
            double deformed_z = mean_z;

            for (int i = 0; i < num_coeffs; ++i) {
                deformed_x += basis_shape_(landmark_index_ * 3 + 0, i) * shape_coeffs[i];
                deformed_y += basis_shape_(landmark_index_ * 3 + 1, i) * shape_coeffs[i];
                deformed_z += basis_shape_(landmark_index_ * 3 + 2, i) * shape_coeffs[i];
            }

            // Project to 2D using camera intrinsics
            double fx = intrinsics_(0, 0);
            double fy = intrinsics_(1, 1);
            double cx = intrinsics_(0, 2);
            double cy = intrinsics_(1, 2);

            // Model landmark 2D projection
            double model_u = fx * deformed_x / deformed_z + cx;
            double model_v = fy * deformed_y / deformed_z + cy;

            // Target landmark 2D projection
            double target_u = fx * target_landmark_.x() / target_landmark_.z() + cx;
            double target_v = fy * target_landmark_.y() / target_landmark_.z() + cy;

            // L2 distance in 2D
            residuals[0] = model_u - target_u;
            residuals[1] = model_v - target_v;

            // Compute jacobians if requested
            if (jacobians != nullptr && jacobians[0] != nullptr) {
                double inv_z = 1.0 / deformed_z;
                double inv_z_sq = inv_z * inv_z;

                for (int i = 0; i < num_coeffs; ++i) {
                    double dx_dcoeff = basis_shape_(landmark_index_ * 3 + 0, i);
                    double dy_dcoeff = basis_shape_(landmark_index_ * 3 + 1, i);
                    double dz_dcoeff = basis_shape_(landmark_index_ * 3 + 2, i);

                    // du/dcoeff = fx * (dx_dcoeff * z - x * dz_dcoeff) / z^2
                    double du_dcoeff = fx * (dx_dcoeff * deformed_z - deformed_x * dz_dcoeff) * inv_z_sq;
                    // dv/dcoeff = fy * (dy_dcoeff * z - y * dz_dcoeff) / z^2
                    double dv_dcoeff = fy * (dy_dcoeff * deformed_z - deformed_y * dz_dcoeff) * inv_z_sq;

                    jacobians[0][0 * num_coeffs + i] = du_dcoeff; // d(res_u)/d(coeff_i)
                    jacobians[0][1 * num_coeffs + i] = dv_dcoeff; // d(res_v)/d(coeff_i)
                }
            }

            return true;
        }

    private:
        const Eigen::Vector3f target_landmark_;
        const Eigen::VectorXd& mean_shape_;
        const Eigen::MatrixXd& basis_shape_;
        const Eigen::Matrix3f& intrinsics_;
        int landmark_index_;
    };

    class RegularizationCostFunction : public ceres::CostFunction {
    public:
        RegularizationCostFunction(double std_dev, int coeff_index, int total_coeffs)
            : std_dev_(std_dev), coeff_index_(coeff_index) {
            
            set_num_residuals(1);
            mutable_parameter_block_sizes()->push_back(total_coeffs);
        }

        bool Evaluate(double const* const* parameters,
                     double* residuals,
                     double** jacobians) const override {
            
            const double* shape_coeffs = parameters[0];
            int num_coeffs = parameter_block_sizes()[0];

            // Regularization: coeff / std_dev
            residuals[0] = shape_coeffs[coeff_index_] / std_dev_;

            // Compute jacobians if requested
            if (jacobians != nullptr && jacobians[0] != nullptr) {
                // Initialize all jacobians to zero
                for (int i = 0; i < num_coeffs; ++i) {
                    jacobians[0][i] = 0.0;
                }
                // Only the coefficient at coeff_index_ contributes
                jacobians[0][coeff_index_] = 1.0 / std_dev_;
            }

            return true;
        }

    private:
        double std_dev_;
        int coeff_index_;
    };

    // Data members
    const Eigen::VectorXd& mean_shape_;
    const Eigen::MatrixXd& basis_shape_;
    const Eigen::VectorXd& var_shape_;
    const std::vector<Eigen::Vector3f>& target_cloud_;
    const std::vector<Eigen::Vector3f>& target_normals_;
    const std::vector<Eigen::Vector3f>& target_landmarks_;
    const Eigen::Matrix3f& intrinsics_;
    const std::vector<int>& landmark_indices_;

    // Helper functions
    std::vector<int> findNearestNeighbors(const std::vector<Eigen::Vector3f>& model_cloud,
                                        const std::vector<Eigen::Vector3f>& target_cloud) const;
};

// Implementation
FaceReconstructionOptimizer::FaceReconstructionOptimizer(
    const Eigen::VectorXd& mean_shape,
    const Eigen::MatrixXd& basis_shape,
    const Eigen::VectorXd& var_shape,
    const std::vector<Eigen::Vector3f>& target_cloud,
    const std::vector<Eigen::Vector3f>& target_normals,
    const std::vector<Eigen::Vector3f>& target_landmarks,
    const Eigen::Matrix3f& intrinsics,
    const std::vector<int>& landmark_indices)
    : mean_shape_(mean_shape), basis_shape_(basis_shape), var_shape_(var_shape),
      target_cloud_(target_cloud), target_normals_(target_normals), 
      target_landmarks_(target_landmarks), intrinsics_(intrinsics),
      landmark_indices_(landmark_indices) {
}

bool FaceReconstructionOptimizer::optimize(Eigen::VectorXd& shape_coefficients, int max_iterations) {
    // Initialize shape coefficients if not already done
    if (shape_coefficients.size() != basis_shape_.cols()) {
        shape_coefficients = Eigen::VectorXd::Zero(basis_shape_.cols());
    }

    // Create Ceres problem
    ceres::Problem problem;

    // Get current deformed model for nearest neighbor search and landmark extraction
    Eigen::VectorXd current_deformed_shape = getDeformedShape(shape_coefficients);
    std::vector<Eigen::Vector3f> model_cloud = extractPointsOfShape(current_deformed_shape);
    std::vector<Eigen::Vector3f> model_landmarks = getDeformedModelLandmarks(shape_coefficients);
    
    // 1. Dense residuals - nearest neighbor matching
    std::vector<int> nn_indices = findNearestNeighbors(model_cloud, target_cloud_);
    
    for (size_t i = 0; i < model_cloud.size(); ++i) {
        if (nn_indices[i] >= 0 && nn_indices[i] < static_cast<int>(target_cloud_.size())) {
            ceres::CostFunction* cost_function = 
                new DenseCostFunction(target_cloud_[nn_indices[i]], mean_shape_, 
                                    basis_shape_, static_cast<int>(i));
            problem.AddResidualBlock(cost_function, nullptr, shape_coefficients.data());
        }
    }

    // 2. Sparse residuals - landmark matching in 2D
    for (size_t i = 0; i < target_landmarks_.size() && i < landmark_indices_.size(); ++i) {
        ceres::CostFunction* cost_function = 
            new SparseCostFunction(target_landmarks_[i], mean_shape_, basis_shape_, 
                                 intrinsics_, landmark_indices_[i]);
        problem.AddResidualBlock(cost_function, nullptr, shape_coefficients.data());
    }

    // 3. Regularization residuals
    for (int i = 0; i < shape_coefficients.size(); ++i) {
        double std_dev = std::sqrt(var_shape_(i));
        ceres::CostFunction* cost_function = 
            new RegularizationCostFunction(std_dev, i, shape_coefficients.size());
        problem.AddResidualBlock(cost_function, nullptr, shape_coefficients.data());
    }

    // Configure solver
    ceres::Solver::Options options;
    options.max_num_iterations = max_iterations;
    options.linear_solver_type = ceres::DENSE_QR;
    options.minimizer_progress_to_stdout = true;
    options.function_tolerance = 1e-6;
    options.parameter_tolerance = 1e-8;

    // Solve
    ceres::Solver::Summary summary;
    ceres::Solve(options, &problem, &summary);

    std::cout << summary.BriefReport() << std::endl;
    
    return summary.termination_type == ceres::CONVERGENCE;
}

std::vector<Eigen::Vector3f> FaceReconstructionOptimizer::extractPointsOfShape(
    const Eigen::VectorXd& shape) const {
    std::vector<Eigen::Vector3f> points;
    points.reserve(shape.size() / 3);
    
    for (int i = 0; i < shape.size(); i += 3) {
        points.emplace_back(shape(i), shape(i + 1), shape(i + 2));
    }
    
    return points;
}

std::vector<int> FaceReconstructionOptimizer::findNearestNeighbors(
    const std::vector<Eigen::Vector3f>& model_cloud,
    const std::vector<Eigen::Vector3f>& target_cloud) const {
    std::vector<int> nn_indices(model_cloud.size());
    
    for (size_t i = 0; i < model_cloud.size(); ++i) {
        float min_dist = std::numeric_limits<float>::max();
        int best_idx = -1;
        
        for (size_t j = 0; j < target_cloud.size(); ++j) {
            float dist = (model_cloud[i] - target_cloud[j]).squaredNorm();
            if (dist < min_dist) {
                min_dist = dist;
                best_idx = static_cast<int>(j);
            }
        }
        nn_indices[i] = best_idx;
    }
    
    return nn_indices;
}

std::vector<Eigen::Vector3f> FaceReconstructionOptimizer::getDeformedModelLandmarks(
    const Eigen::VectorXd& shape_coefficients) const {
    
    // Apply deformation: modified_shape = mean_shape + basis_shape * coeffs
    Eigen::VectorXd deformed_shape = getDeformedShape(shape_coefficients);
    
    std::vector<Eigen::Vector3f> deformed_landmarks;
    deformed_landmarks.reserve(landmark_indices_.size());
    
    for (int landmark_idx : landmark_indices_) {
        if (landmark_idx >= 0 && landmark_idx * 3 + 2 < deformed_shape.size()) {
            Eigen::Vector3f landmark_pos(
                deformed_shape(landmark_idx * 3 + 0),
                deformed_shape(landmark_idx * 3 + 1),
                deformed_shape(landmark_idx * 3 + 2)
            );
            deformed_landmarks.push_back(landmark_pos);
        }
    }
    
    return deformed_landmarks;
}

Eigen::VectorXd FaceReconstructionOptimizer::getDeformedShape(
    const Eigen::VectorXd& shape_coefficients) const {
    return mean_shape_ + basis_shape_ * shape_coefficients;
}

bool FaceReconstructionOptimizer::saveDeformedModelAsPLY(
    const Eigen::VectorXd& shape_coefficients, 
    const std::string& filename) const {
    
    Eigen::VectorXd deformed_shape = getDeformedShape(shape_coefficients);
    std::vector<Eigen::Vector3f> vertices = extractPointsOfShape(deformed_shape);
    
    std::ofstream file(filename);
    if (!file.is_open()) {
        std::cerr << "Error: Could not open file " << filename << " for writing." << std::endl;
        return false;
    }
    
    // Write PLY header
    file << "ply\n";
    file << "format ascii 1.0\n";
    file << "element vertex " << vertices.size() << "\n";
    file << "property float x\n";
    file << "property float y\n";
    file << "property float z\n";
    file << "end_header\n";
    
    // Write vertices
    for (const auto& vertex : vertices) {
        file << vertex.x() << " " << vertex.y() << " " << vertex.z() << "\n";
    }
    
    file.close();
    std::cout << "Saved deformed model to: " << filename << std::endl;
    std::cout << "Number of vertices: " << vertices.size() << std::endl;
    
    return true;
}