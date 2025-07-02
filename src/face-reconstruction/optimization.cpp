#include "optimization.h"
#include <iostream>
#include <iomanip>

GaussNewtonOptimizer::GaussNewtonOptimizer(const OptimizationSettings& settings)
    : settings_(settings) {
}

bool GaussNewtonOptimizer::optimize(OptimizationParameters& params,
                                   const EnergyFunctions& energy_func,
                                   const std::vector<cv::Point2f>& landmarks_2d,
                                   const std::vector<int>& landmark_indices) {
    
    stats_ = OptimizationStats();
    stats_.energy_history.clear();
    
    // Compute initial energy
    double current_energy = energy_func.computeTotalEnergy(params, landmarks_2d, landmark_indices,
                                                          settings_.w_sparse, settings_.w_reg);
    stats_.initial_energy = current_energy;
    stats_.energy_history.push_back(current_energy);
    
    if (settings_.verbose) {
        std::cout << "Starting Gauss-Newton optimization..." << std::endl;
        std::cout << "Initial energy: " << std::scientific << std::setprecision(6) 
                  << current_energy << std::endl;
    }
    
    // Optimization loop
    for (int iter = 0; iter < settings_.max_iterations; ++iter) {
        stats_.iterations = iter + 1;
        
        double prev_energy = current_energy;
        
        // Perform one optimization step
        bool step_success = performStep(params, energy_func, landmarks_2d, 
                                       landmark_indices, current_energy);
        
        stats_.energy_history.push_back(current_energy);
        
        if (settings_.verbose && (iter % 10 == 0 || iter < 5)) {
            std::cout << "Iteration " << std::setw(3) << iter + 1 
                      << ", Energy: " << std::scientific << std::setprecision(6) 
                      << current_energy 
                      << ", Change: " << std::scientific << std::setprecision(3)
                      << (prev_energy - current_energy) << std::endl;
        }
        
        // Check convergence
        double energy_change = std::abs(prev_energy - current_energy);
        if (energy_change < settings_.tolerance) {
            stats_.converged = true;
            if (settings_.verbose) {
                std::cout << "Converged after " << iter + 1 << " iterations" << std::endl;
            }
            break;
        }
        
        if (!step_success) {
            if (settings_.verbose) {
                std::cout << "Optimization step failed at iteration " << iter + 1 << std::endl;
            }
            break;
        }
    }
    
    stats_.final_energy = current_energy;
    
    if (settings_.verbose) {
        std::cout << "Final energy: " << std::scientific << std::setprecision(6) 
                  << stats_.final_energy << std::endl;
        std::cout << "Energy reduction: " << std::scientific << std::setprecision(6)
                  << (stats_.initial_energy - stats_.final_energy) << std::endl;
    }
    
    return stats_.converged || (stats_.initial_energy - stats_.final_energy) > settings_.tolerance;
}

bool GaussNewtonOptimizer::performStep(OptimizationParameters& params,
                                      const EnergyFunctions& energy_func,
                                      const std::vector<cv::Point2f>& landmarks_2d,
                                      const std::vector<int>& landmark_indices,
                                      double& current_energy) {
    
    // Compute residuals and Jacobian
    Eigen::VectorXd residuals = energy_func.computeResiduals(params, landmarks_2d, landmark_indices);
    Eigen::MatrixXd jacobian = energy_func.computeJacobian(params, landmarks_2d, landmark_indices);
    
    if (residuals.size() == 0 || jacobian.rows() == 0) {
        return false;
    }
    
    // Compute Hessian approximation: J^T * J
    Eigen::MatrixXd hessian = jacobian.transpose() * jacobian;
    
    // Add Levenberg-Marquardt damping if enabled
    if (settings_.use_levenberg_marquardt) {
        Eigen::MatrixXd damping = settings_.lambda * Eigen::MatrixXd::Identity(hessian.rows(), hessian.cols());
        hessian += damping;
    }
    
    // Compute gradient: J^T * r
    Eigen::VectorXd gradient = jacobian.transpose() * residuals;
    
    // Solve normal equations: H * step = -gradient
    Eigen::VectorXd step;
    try {
        // Use LDLT decomposition for efficiency and numerical stability
        Eigen::LDLT<Eigen::MatrixXd> solver(hessian);
        if (solver.info() != Eigen::Success) {
            return false;
        }
        step = -solver.solve(gradient);
    } catch (...) {
        return false;
    }
    
    // Update parameters
    OptimizationParameters new_params = params;
    updateParameters(new_params, step);
    
    // Compute new energy
    double new_energy = energy_func.computeTotalEnergy(new_params, landmarks_2d, landmark_indices,
                                                      settings_.w_sparse, settings_.w_reg);
    
    // Accept step if energy decreases
    if (new_energy < current_energy || !settings_.use_levenberg_marquardt) {
        params = new_params;
        current_energy = new_energy;
        
        // Decrease damping for next iteration
        if (settings_.use_levenberg_marquardt) {
            settings_.lambda *= 0.5;
        }
        return true;
    } else {
        // Increase damping and reject step
        if (settings_.use_levenberg_marquardt) {
            settings_.lambda *= 2.0;
        }
        return false;
    }
}

void GaussNewtonOptimizer::updateParameters(OptimizationParameters& params, 
                                           const Eigen::VectorXd& step) const {
    
    int shape_size = params.shape_params.size();
    int color_size = params.color_params.size();
    
    // Update shape parameters
    for (int i = 0; i < shape_size; ++i) {
        params.shape_params[i] += step[i];
    }
    
    // Update color parameters
    for (int i = 0; i < color_size; ++i) {
        params.color_params[i] += step[shape_size + i];
    }
    
    // Update camera parameters (simplified - only translation for now)
    if (step.size() > shape_size + color_size + 2) {
        params.camera_params.t[0] += step[shape_size + color_size];
        params.camera_params.t[1] += step[shape_size + color_size + 1];
        params.camera_params.t[2] += step[shape_size + color_size + 2];
    }
}

Eigen::VectorXd GaussNewtonOptimizer::parametersToVector(const OptimizationParameters& params) const {
    int total_size = params.shape_params.size() + params.color_params.size() + 3; // +3 for translation
    Eigen::VectorXd vec(total_size);
    
    int offset = 0;
    vec.segment(offset, params.shape_params.size()) = params.shape_params;
    offset += params.shape_params.size();
    
    vec.segment(offset, params.color_params.size()) = params.color_params;
    offset += params.color_params.size();
    
    vec.segment(offset, 3) = params.camera_params.t;
    
    return vec;
}

OptimizationParameters GaussNewtonOptimizer::vectorToParameters(const Eigen::VectorXd& vec,
                                                               int shape_dim, int color_dim) const {
    OptimizationParameters params(shape_dim, color_dim);
    
    int offset = 0;
    params.shape_params = vec.segment(offset, shape_dim);
    offset += shape_dim;
    
    params.color_params = vec.segment(offset, color_dim);
    offset += color_dim;
    
    params.camera_params.t = vec.segment(offset, 3);
    
    return params;
}