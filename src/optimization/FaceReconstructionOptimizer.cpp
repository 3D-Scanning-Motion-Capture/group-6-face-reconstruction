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
        const Eigen::VectorXd& mean_expr,
        const Eigen::MatrixXd& basis_expr,
        const Eigen::VectorXd& var_expr,
        const std::vector<Eigen::Vector3f>& target_cloud,
        const std::vector<Eigen::Vector3f>& target_normals,
        const std::vector<Eigen::Vector3f>& target_landmarks,
        const Eigen::Matrix3f& intrinsics,
        const std::vector<int>& landmark_indices,
        const int num_shape_coeffs_to_optimize,
        const int num_expr_coeffs_to_optimize
    );

    // Main optimization function
    bool optimize(Eigen::VectorXd& shape_coefficients, 
                 Eigen::VectorXd& expr_coefficients, 
                 int max_iterations = 1000);

    // Public helper functions for accessing results
    std::vector<Eigen::Vector3f> extractPointsOfShape(const Eigen::VectorXd& shape) const;
    std::vector<Eigen::Vector3f> getDeformedModelLandmarks(const Eigen::VectorXd& shape_coefficients,
                                                          const Eigen::VectorXd& expr_coefficients) const;
    Eigen::VectorXd getDeformedShape(const Eigen::VectorXd& shape_coefficients,
                                    const Eigen::VectorXd& expr_coefficients) const;
    bool saveDeformedModelAsPLY(const Eigen::VectorXd& shape_coefficients,
                               const Eigen::VectorXd& expr_coefficients,
                               const std::string& filename) const;

private:
    // Custom cost function using analytical derivatives with expression support
    class DenseCostFunction : public ceres::CostFunction {
    public:
        DenseCostFunction(const Eigen::Vector3f& target_point,
                         const Eigen::Vector3f& target_normal,
                         const Eigen::VectorXd& mean_shape,
                         const Eigen::MatrixXd& basis_shape,
                         const Eigen::VectorXd& mean_expr,
                         const Eigen::MatrixXd& basis_expr,
                         int vertex_index,
                         double point_to_point_weight = 1.0,
                         double point_to_plane_weight = 1.0,
                         int num_shape_coeffs_to_optimize = 199,
                         int num_expr_coeffs_to_optimize = 100)
            : target_point_(target_point), mean_shape_(mean_shape), basis_shape_(basis_shape),
              mean_expr_(mean_expr), basis_expr_(basis_expr), vertex_index_(vertex_index),
              point_to_point_weight_(point_to_point_weight),
              point_to_plane_weight_(point_to_plane_weight),
              num_shape_coeffs_to_optimize_(num_shape_coeffs_to_optimize),
              num_expr_coeffs_to_optimize_(num_expr_coeffs_to_optimize) {
            
            // Safely normalize the target normal
            float normal_norm = target_normal.norm();
            if (normal_norm > 1e-6f) {
                target_normal_ = target_normal / normal_norm;
            } else {
                // Use default normal if invalid
                target_normal_ = Eigen::Vector3f::UnitZ();
            }
            
            // 3 residuals for point-to-point + 1 residual for point-to-plane = 4 total
            set_num_residuals(4);
            mutable_parameter_block_sizes()->push_back(basis_shape.cols()); // shape coefficients
            mutable_parameter_block_sizes()->push_back(basis_expr.cols());  // expression coefficients
        }

        bool Evaluate(double const* const* parameters,
                     double* residuals,
                     double** jacobians) const override {
            
            const double* shape_coeffs = parameters[0];
            const double* expr_coeffs = parameters[1];
            int num_shape_coeffs = basis_shape_.cols();
            int num_expr_coeffs = basis_expr_.cols();
            
            // Extract mean position for this vertex
            double mean_x = mean_shape_(vertex_index_ * 3 + 0);
            double mean_y = mean_shape_(vertex_index_ * 3 + 1);
            double mean_z = mean_shape_(vertex_index_ * 3 + 2);

            // Apply shape deformation: modified_shape = mean_shape + basis_shape @ shape_coeffs
            double shape_deformed_x = mean_x;
            double shape_deformed_y = mean_y;
            double shape_deformed_z = mean_z;

            for (int i = 0; i < num_shape_coeffs; ++i) {
                shape_deformed_x += basis_shape_(vertex_index_ * 3 + 0, i) * shape_coeffs[i];
                shape_deformed_y += basis_shape_(vertex_index_ * 3 + 1, i) * shape_coeffs[i];
                shape_deformed_z += basis_shape_(vertex_index_ * 3 + 2, i) * shape_coeffs[i];
            }

            // Apply expression deformation: expression_offset = basis_expr @ expr_coeffs
            double expr_offset_x = 0.0;
            double expr_offset_y = 0.0;
            double expr_offset_z = 0.0;

            for (int i = 0; i < num_expr_coeffs; ++i) {
                expr_offset_x += basis_expr_(vertex_index_ * 3 + 0, i) * expr_coeffs[i];
                expr_offset_y += basis_expr_(vertex_index_ * 3 + 1, i) * expr_coeffs[i];
                expr_offset_z += basis_expr_(vertex_index_ * 3 + 2, i) * expr_coeffs[i];
            }

            // Final deformed position: expressed_shape = mean_shape + shape_offset + expression_offset
            double final_x = shape_deformed_x + expr_offset_x;
            double final_y = shape_deformed_y + expr_offset_y;
            double final_z = shape_deformed_z + expr_offset_z;

            // Compute difference vector (deformed_point - target_point)
            double diff_x = final_x - target_point_.x();
            double diff_y = final_y - target_point_.y();
            double diff_z = final_z - target_point_.z();

            // Point-to-point residuals (weighted L2 distance)
            residuals[0] = point_to_point_weight_ * diff_x;
            residuals[1] = point_to_point_weight_ * diff_y;
            residuals[2] = point_to_point_weight_ * diff_z;

            // Point-to-plane residual (dot product with normal)
            double point_to_plane_distance = diff_x * static_cast<double>(target_normal_.x()) + 
                                            diff_y * static_cast<double>(target_normal_.y()) + 
                                            diff_z * static_cast<double>(target_normal_.z());
            
            // Check for valid computation
            if (std::isfinite(point_to_plane_distance)) {
                residuals[3] = point_to_plane_weight_ * point_to_plane_distance;
            } else {
                residuals[3] = 0.0; // Set to zero if invalid
            }

            // Compute jacobians if requested
            if (jacobians != nullptr) {
                // Shape coefficients jacobian (parameter block 0)
                if (jacobians[0] != nullptr) {
                    for (int i = 0; i < num_shape_coeffs; ++i) {
                        // Point-to-point jacobians
                        jacobians[0][0 * num_shape_coeffs + i] = point_to_point_weight_ * basis_shape_(vertex_index_ * 3 + 0, i);
                        jacobians[0][1 * num_shape_coeffs + i] = point_to_point_weight_ * basis_shape_(vertex_index_ * 3 + 1, i);
                        jacobians[0][2 * num_shape_coeffs + i] = point_to_point_weight_ * basis_shape_(vertex_index_ * 3 + 2, i);
                        
                        // Point-to-plane jacobian
                        double point_to_plane_jacobian = point_to_plane_weight_ * (
                            basis_shape_(vertex_index_ * 3 + 0, i) * static_cast<double>(target_normal_.x()) +
                            basis_shape_(vertex_index_ * 3 + 1, i) * static_cast<double>(target_normal_.y()) +
                            basis_shape_(vertex_index_ * 3 + 2, i) * static_cast<double>(target_normal_.z())
                        );
                        
                        if (std::isfinite(point_to_plane_jacobian)) {
                            jacobians[0][3 * num_shape_coeffs + i] = point_to_plane_jacobian;
                        } else {
                            jacobians[0][3 * num_shape_coeffs + i] = 0.0;
                        }
                    }
                }

                // Expression coefficients jacobian (parameter block 1)
                if (jacobians[1] != nullptr) {
                    for (int i = 0; i < num_expr_coeffs; ++i) {
                        // Point-to-point jacobians
                        jacobians[1][0 * num_expr_coeffs + i] = point_to_point_weight_ * basis_expr_(vertex_index_ * 3 + 0, i);
                        jacobians[1][1 * num_expr_coeffs + i] = point_to_point_weight_ * basis_expr_(vertex_index_ * 3 + 1, i);
                        jacobians[1][2 * num_expr_coeffs + i] = point_to_point_weight_ * basis_expr_(vertex_index_ * 3 + 2, i);
                        
                        // Point-to-plane jacobian
                        double point_to_plane_jacobian = point_to_plane_weight_ * (
                            basis_expr_(vertex_index_ * 3 + 0, i) * static_cast<double>(target_normal_.x()) +
                            basis_expr_(vertex_index_ * 3 + 1, i) * static_cast<double>(target_normal_.y()) +
                            basis_expr_(vertex_index_ * 3 + 2, i) * static_cast<double>(target_normal_.z())
                        );
                        
                        if (std::isfinite(point_to_plane_jacobian)) {
                            jacobians[1][3 * num_expr_coeffs + i] = point_to_plane_jacobian;
                        } else {
                            jacobians[1][3 * num_expr_coeffs + i] = 0.0;
                        }
                    }
                }
            }

            return true;
        }

    private:
        const Eigen::Vector3f target_point_;
        Eigen::Vector3f target_normal_;
        const Eigen::VectorXd& mean_shape_;
        const Eigen::MatrixXd& basis_shape_;
        const Eigen::VectorXd& mean_expr_;
        const Eigen::MatrixXd& basis_expr_;
        int vertex_index_;
        double point_to_point_weight_;
        double point_to_plane_weight_;
        int num_shape_coeffs_to_optimize_;
        int num_expr_coeffs_to_optimize_;
    };

    class SparseCostFunction : public ceres::CostFunction {
    public:
        SparseCostFunction(const Eigen::Vector3f& target_landmark,
                          const Eigen::VectorXd& mean_shape,
                          const Eigen::MatrixXd& basis_shape,
                          const Eigen::VectorXd& mean_expr,
                          const Eigen::MatrixXd& basis_expr,
                          const Eigen::Matrix3f& intrinsics,
                          int landmark_index,
                        int num_shape_coeffs_to_optimize = 199,
                        int num_expr_coeffs_to_optimize = 100)
            : target_landmark_(target_landmark), mean_shape_(mean_shape),
              basis_shape_(basis_shape), mean_expr_(mean_expr), basis_expr_(basis_expr),
              intrinsics_(intrinsics), landmark_index_(landmark_index),
              num_shape_coeffs_to_optimize_(num_shape_coeffs_to_optimize),
              num_expr_coeffs_to_optimize_(num_expr_coeffs_to_optimize) {
            
            set_num_residuals(2);
            mutable_parameter_block_sizes()->push_back(basis_shape.cols()); // shape coefficients
            mutable_parameter_block_sizes()->push_back(basis_expr.cols());  // expression coefficients
        }

        bool Evaluate(double const* const* parameters,
                     double* residuals,
                     double** jacobians) const override {
            
            const double* shape_coeffs = parameters[0];
            const double* expr_coeffs = parameters[1];
            int num_shape_coeffs = basis_shape_.cols();
            int num_expr_coeffs = basis_expr_.cols();

            // Extract mean position for this landmark
            double mean_x = mean_shape_(landmark_index_ * 3 + 0);
            double mean_y = mean_shape_(landmark_index_ * 3 + 1);
            double mean_z = mean_shape_(landmark_index_ * 3 + 2);

            // Apply shape deformation
            double shape_deformed_x = mean_x;
            double shape_deformed_y = mean_y;
            double shape_deformed_z = mean_z;

            for (int i = 0; i < num_shape_coeffs; ++i) {
                shape_deformed_x += basis_shape_(landmark_index_ * 3 + 0, i) * shape_coeffs[i];
                shape_deformed_y += basis_shape_(landmark_index_ * 3 + 1, i) * shape_coeffs[i];
                shape_deformed_z += basis_shape_(landmark_index_ * 3 + 2, i) * shape_coeffs[i];
            }

            // Apply expression deformation
            double expr_offset_x = 0.0;
            double expr_offset_y = 0.0;
            double expr_offset_z = 0.0;

            for (int i = 0; i < num_expr_coeffs; ++i) {
                expr_offset_x += basis_expr_(landmark_index_ * 3 + 0, i) * expr_coeffs[i];
                expr_offset_y += basis_expr_(landmark_index_ * 3 + 1, i) * expr_coeffs[i];
                expr_offset_z += basis_expr_(landmark_index_ * 3 + 2, i) * expr_coeffs[i];
            }

            // Final deformed position
            double final_x = shape_deformed_x + expr_offset_x;
            double final_y = shape_deformed_y + expr_offset_y;
            double final_z = shape_deformed_z + expr_offset_z;

            // Project to 2D using camera intrinsics
            double fx = intrinsics_(0, 0);
            double fy = intrinsics_(1, 1);
            double cx = intrinsics_(0, 2);
            double cy = intrinsics_(1, 2);

            // Model landmark 2D projection
            double model_u = fx * final_x / final_z + cx;
            double model_v = fy * final_y / final_z + cy;

            // Target landmark 2D projection
            double target_u = fx * target_landmark_.x() / target_landmark_.z() + cx;
            double target_v = fy * target_landmark_.y() / target_landmark_.z() + cy;

            // L2 distance in 2D
            residuals[0] = model_u - target_u;
            residuals[1] = model_v - target_v;

            // Compute jacobians if requested
            if (jacobians != nullptr) {
                double inv_z = 1.0 / final_z;
                double inv_z_sq = inv_z * inv_z;

                // Shape coefficients jacobian (parameter block 0)
                if (jacobians[0] != nullptr) {
                    for (int i = 0; i < num_shape_coeffs; ++i) {
                        double dx_dcoeff = basis_shape_(landmark_index_ * 3 + 0, i);
                        double dy_dcoeff = basis_shape_(landmark_index_ * 3 + 1, i);
                        double dz_dcoeff = basis_shape_(landmark_index_ * 3 + 2, i);

                        double du_dcoeff = fx * (dx_dcoeff * final_z - final_x * dz_dcoeff) * inv_z_sq;
                        double dv_dcoeff = fy * (dy_dcoeff * final_z - final_y * dz_dcoeff) * inv_z_sq;

                        jacobians[0][0 * num_shape_coeffs + i] = du_dcoeff;
                        jacobians[0][1 * num_shape_coeffs + i] = dv_dcoeff;
                    }
                }

                // Expression coefficients jacobian (parameter block 1)
                if (jacobians[1] != nullptr) {
                    for (int i = 0; i < num_expr_coeffs; ++i) {
                        double dx_dcoeff = basis_expr_(landmark_index_ * 3 + 0, i);
                        double dy_dcoeff = basis_expr_(landmark_index_ * 3 + 1, i);
                        double dz_dcoeff = basis_expr_(landmark_index_ * 3 + 2, i);

                        double du_dcoeff = fx * (dx_dcoeff * final_z - final_x * dz_dcoeff) * inv_z_sq;
                        double dv_dcoeff = fy * (dy_dcoeff * final_z - final_y * dz_dcoeff) * inv_z_sq;

                        jacobians[1][0 * num_expr_coeffs + i] = du_dcoeff;
                        jacobians[1][1 * num_expr_coeffs + i] = dv_dcoeff;
                    }
                }
            }

            return true;
        }

    private:
        const Eigen::Vector3f target_landmark_;
        const Eigen::VectorXd& mean_shape_;
        const Eigen::MatrixXd& basis_shape_;
        const Eigen::VectorXd& mean_expr_;
        const Eigen::MatrixXd& basis_expr_;
        const Eigen::Matrix3f& intrinsics_;
        int landmark_index_;
        int num_shape_coeffs_to_optimize_;
        int num_expr_coeffs_to_optimize_;
    };

    class ShapeRegularizationCostFunction : public ceres::CostFunction {
    public:
        ShapeRegularizationCostFunction(double std_dev, int coeff_index, int total_coeffs)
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
            residuals[0] = 0.5  * shape_coeffs[coeff_index_] / std_dev_;

            // Compute jacobians if requested
            if (jacobians != nullptr && jacobians[0] != nullptr) {
                // Initialize all jacobians to zero
                for (int i = 0; i < num_coeffs; ++i) {
                    jacobians[0][i] = 0.0;
                }
                // Only the coefficient at coeff_index_ contributes
                jacobians[0][coeff_index_] = 0.5 / std_dev_;
            }

            return true;
        }

    private:
        double std_dev_;
        int coeff_index_;
    };

    class ExpressionRegularizationCostFunction : public ceres::CostFunction {
    public:
        ExpressionRegularizationCostFunction(double std_dev, int coeff_index, int total_coeffs)
            : std_dev_(std_dev), coeff_index_(coeff_index) {
            
            set_num_residuals(1);
            mutable_parameter_block_sizes()->push_back(total_coeffs);
        }

        bool Evaluate(double const* const* parameters,
                     double* residuals,
                     double** jacobians) const override {
            
            const double* expr_coeffs = parameters[0];
            int num_coeffs = parameter_block_sizes()[0];

            // Regularization: coeff / std_dev
            residuals[0] = 2 * expr_coeffs[coeff_index_] / std_dev_;

            // Compute jacobians if requested
            if (jacobians != nullptr && jacobians[0] != nullptr) {
                // Initialize all jacobians to zero
                for (int i = 0; i < num_coeffs; ++i) {
                    jacobians[0][i] = 0.0;
                }
                // Only the coefficient at coeff_index_ contributes
                jacobians[0][coeff_index_] = 2 / std_dev_;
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
    const Eigen::VectorXd& mean_expr_;
    const Eigen::MatrixXd& basis_expr_;
    const Eigen::VectorXd& var_expr_;
    const std::vector<Eigen::Vector3f>& target_cloud_;
    const std::vector<Eigen::Vector3f>& target_normals_;
    const std::vector<Eigen::Vector3f>& target_landmarks_;
    const Eigen::Matrix3f& intrinsics_;
    const std::vector<int>& landmark_indices_;
    int num_shape_coeffs_to_optimize_;
    int num_expr_coeffs_to_optimize_; 

    // Helper functions
    std::vector<int> findNearestNeighbors(const std::vector<Eigen::Vector3f>& model_cloud,
                                        const std::vector<Eigen::Vector3f>& target_cloud) const;
};





// Implementation
// Implementation
FaceReconstructionOptimizer::FaceReconstructionOptimizer(
    const Eigen::VectorXd& mean_shape,
    const Eigen::MatrixXd& basis_shape,
    const Eigen::VectorXd& var_shape,
    const Eigen::VectorXd& mean_expr,
    const Eigen::MatrixXd& basis_expr,
    const Eigen::VectorXd& var_expr,
    const std::vector<Eigen::Vector3f>& target_cloud,
    const std::vector<Eigen::Vector3f>& target_normals,
    const std::vector<Eigen::Vector3f>& target_landmarks,
    const Eigen::Matrix3f& intrinsics,
    const std::vector<int>& landmark_indices,
    const int num_shape_coeffs_to_optimize,
    const int num_expr_coeffs_to_optimize
    )
    : mean_shape_(mean_shape), basis_shape_(basis_shape), var_shape_(var_shape),
      mean_expr_(mean_expr), basis_expr_(basis_expr), var_expr_(var_expr),
      target_cloud_(target_cloud), target_normals_(target_normals), 
      target_landmarks_(target_landmarks), intrinsics_(intrinsics),
      landmark_indices_(landmark_indices),  
    num_shape_coeffs_to_optimize_(num_shape_coeffs_to_optimize),
    num_expr_coeffs_to_optimize_(num_expr_coeffs_to_optimize) {
}

bool FaceReconstructionOptimizer::optimize(Eigen::VectorXd& shape_coefficients, 
                                          Eigen::VectorXd& expr_coefficients, 
                                          int max_iterations) {
    // Initialize shape coefficients if not already done
    if (shape_coefficients.size() != basis_shape_.cols()) {
        shape_coefficients = Eigen::VectorXd::Zero(basis_shape_.cols());
    }
    
    // Initialize expression coefficients if not already done
    if (expr_coefficients.size() != basis_expr_.cols()) {
        expr_coefficients = Eigen::VectorXd::Zero(basis_expr_.cols());
    }

    // Create Ceres problem
    ceres::Problem problem;

    // Get current deformed model for nearest neighbor search and landmark extraction
    Eigen::VectorXd current_deformed_shape = getDeformedShape(shape_coefficients, expr_coefficients);
    std::vector<Eigen::Vector3f> model_cloud = extractPointsOfShape(current_deformed_shape);
    std::vector<Eigen::Vector3f> model_landmarks = getDeformedModelLandmarks(shape_coefficients, expr_coefficients);
    
    // 1. Dense residuals - nearest neighbor matching with point-to-point and point-to-plane
    std::vector<int> nn_indices = findNearestNeighbors(model_cloud, target_cloud_);
    
    for (size_t i = 0; i < model_cloud.size(); ++i) {
        if (nn_indices[i] >= 0 && nn_indices[i] < static_cast<int>(target_cloud_.size())) {
            // Get corresponding target normal with validation
            Eigen::Vector3f target_normal = Eigen::Vector3f::UnitZ(); // Default normal
            if (nn_indices[i] < static_cast<int>(target_normals_.size())) {
                Eigen::Vector3f candidate_normal = target_normals_[nn_indices[i]];
                // Validate the normal vector
                if (candidate_normal.norm() > 1e-6f && std::isfinite(candidate_normal.norm())) {
                    target_normal = candidate_normal;
                }
            }
            
            // You can adjust these weights based on your preference
            double point_to_point_weight = 0.25;
            double point_to_plane_weight = 0.5; // Reduced weight for point-to-plane initially
            
            ceres::CostFunction* cost_function = 
                new DenseCostFunction(target_cloud_[nn_indices[i]], target_normal,
                                    mean_shape_, basis_shape_, mean_expr_, basis_expr_,
                                    static_cast<int>(i),
                                    point_to_point_weight, point_to_plane_weight, num_shape_coeffs_to_optimize_, num_expr_coeffs_to_optimize_);
            problem.AddResidualBlock(cost_function, nullptr, 
                                   shape_coefficients.data(), expr_coefficients.data());
        }
    }

    // 2. Sparse residuals - landmark matching in 2D
    for (size_t i = 0; i < target_landmarks_.size() && i < landmark_indices_.size(); ++i) {
        ceres::CostFunction* cost_function = 
            new SparseCostFunction(target_landmarks_[i], mean_shape_, basis_shape_,
                                 mean_expr_, basis_expr_, intrinsics_, landmark_indices_[i], num_shape_coeffs_to_optimize_, num_expr_coeffs_to_optimize_);
        ceres::LossFunction* loss = new ceres::CauchyLoss(25.0);
        problem.AddResidualBlock(cost_function, loss, 
                               shape_coefficients.data(), expr_coefficients.data());
    }

    // 3. Shape regularization residuals
    for (int i = 0; i < shape_coefficients.size(); ++i) {
        double std_dev = std::sqrt(var_shape_(i));
        ceres::CostFunction* cost_function = 
            new ShapeRegularizationCostFunction(std_dev, i, shape_coefficients.size());
        problem.AddResidualBlock(cost_function, nullptr, shape_coefficients.data());
    }

    // 4. Expression regularization residuals
    for (int i = 0; i < expr_coefficients.size(); ++i) {
        double std_dev = std::sqrt(var_expr_(i));
        ceres::CostFunction* cost_function = 
            new ExpressionRegularizationCostFunction(std_dev, i, expr_coefficients.size());
        problem.AddResidualBlock(cost_function, nullptr, expr_coefficients.data());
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
    const Eigen::VectorXd& shape_coefficients,
    const Eigen::VectorXd& expr_coefficients) const {
    
    // Apply deformation: expressed_shape = mean_shape + basis_shape * shape_coeffs + basis_expr * expr_coeffs
    Eigen::VectorXd deformed_shape = getDeformedShape(shape_coefficients, expr_coefficients);
    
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
    const Eigen::VectorXd& shape_coefficients,
    const Eigen::VectorXd& expr_coefficients) const {

    // Use only the first num_*_coeffs_to_optimize_ columns and coefficients
    Eigen::VectorXd shape_offset = basis_shape_.leftCols(num_shape_coeffs_to_optimize_) *
                                   shape_coefficients.head(num_shape_coeffs_to_optimize_);

    Eigen::VectorXd expr_offset  = basis_expr_.leftCols(num_expr_coeffs_to_optimize_) *
                                   expr_coefficients.head(num_expr_coeffs_to_optimize_);

    return mean_shape_ + shape_offset + expr_offset;
}

bool FaceReconstructionOptimizer::saveDeformedModelAsPLY(
    const Eigen::VectorXd& shape_coefficients,
    const Eigen::VectorXd& expr_coefficients,
    const std::string& filename) const {
    
    Eigen::VectorXd deformed_shape = getDeformedShape(shape_coefficients, expr_coefficients);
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