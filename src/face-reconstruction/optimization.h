#pragma once

#include "energy_functions.h"
#include <functional>

struct OptimizationSettings {
    int max_iterations = 100;
    double tolerance = 1e-6;
    double lambda = 1e-3;  // Levenberg-Marquardt damping
    bool use_levenberg_marquardt = true;
    bool verbose = true;
    
    double w_sparse = 1.0;
    double w_reg = 0.1;
};

class GaussNewtonOptimizer {
public:
    GaussNewtonOptimizer(const OptimizationSettings& settings = OptimizationSettings());
    
    // Optimize face reconstruction parameters
    bool optimize(OptimizationParameters& params,
                 const EnergyFunctions& energy_func,
                 const std::vector<cv::Point2f>& landmarks_2d,
                 const std::vector<int>& landmark_indices);
    
    // Get optimization statistics
    struct OptimizationStats {
        int iterations;
        double initial_energy;
        double final_energy;
        std::vector<double> energy_history;
        bool converged;
    };
    
    OptimizationStats getStats() const { return stats_; }
    
private:
    OptimizationSettings settings_;
    OptimizationStats stats_;
    
    // Single optimization step
    bool performStep(OptimizationParameters& params,
                    const EnergyFunctions& energy_func,
                    const std::vector<cv::Point2f>& landmarks_2d,
                    const std::vector<int>& landmark_indices,
                    double& current_energy);
    
    // Convert parameters to vector form for optimization
    Eigen::VectorXd parametersToVector(const OptimizationParameters& params) const;
    
    // Convert vector back to parameters
    OptimizationParameters vectorToParameters(const Eigen::VectorXd& vec,
                                            int shape_dim, int color_dim) const;
    
    // Update parameters with step
    void updateParameters(OptimizationParameters& params, const Eigen::VectorXd& step) const;
};