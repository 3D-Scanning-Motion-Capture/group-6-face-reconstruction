#include <iostream>
#include <filesystem>

#include "FaceReconstructionPipeline.h"

namespace fs = std::filesystem;

int main(int, char *[]) {
    std::cout << "3D Face Reconstruction using Basel Face Model" << std::endl;
    std::cout << "=============================================" << std::endl;

    try {
        // Setup configuration
        FaceReconstructionPipeline::Config config;
        
        // Directory paths
        config.current_dir = fs::current_path();
        config.root_dir = fs::path(config.current_dir / "../../../").lexically_normal();
        config.data_dir = config.root_dir / "data";
        config.output_dir = config.root_dir / "output";
        config.dataset_dir = config.data_dir / "aria_talebizadeh_smile";
        
        // File paths
        config.h5_file = config.data_dir / "model2019_face12.h5";
        config.mapping_index_file = config.current_dir / ".." / "data" / "mapping_index.txt";
        
        // Optimization parameters
        config.frame_number = 33;
        config.num_shape_coeffs_to_optimize = 60; //80
        config.num_expr_coeffs_to_optimize = 30; //40
        config.max_optimization_steps = 100;
        config.enable_logging = true;

        // Create pipeline
        FaceReconstructionPipeline pipeline(config);
        
        if (!pipeline.isInitialized()) {
            std::cerr << "Error: Failed to initialize pipeline" << std::endl;
            return -1;
        }

        // Initialize coefficient vectors
        Eigen::VectorXd shape_coefficients;
        Eigen::VectorXd expr_coefficients;

        // Optimize coefficients
        if (!pipeline.optimizeCoefficients(&shape_coefficients, &expr_coefficients)) {
            std::cerr << "Error: Optimization failed" << std::endl;
            return -1;
        }

        // Save results
        pipeline.saveDeformedMesh(
            shape_coefficients, 
            expr_coefficients,
            config.output_dir / "deformed_mesh_smile.ply"
        );

        pipeline.saveBackprojectedFaceTo2D(
            shape_coefficients, 
            expr_coefficients,
            config.output_dir / "deformed_mesh_smile.png"
        );

        pipeline.saveColoredTargetCloud(
            config.output_dir / "colored_target_cloud_smile.ply"
        );


        
        config.dataset_dir = config.data_dir / "aria_talebizadeh_eyeblink";
        config.frame_number = 14;


        // Create pipeline
        FaceReconstructionPipeline pipeline_eyeblink(config);
        
        if (!pipeline_eyeblink.isInitialized()) {
            std::cerr << "Error: Failed to initialize pipeline" << std::endl;
            return -1;
        }

        // Initialize coefficient vectors
        Eigen::VectorXd shape_coefficients_eyeblink;
        Eigen::VectorXd expr_coefficients_eyeblink;

        // Optimize coefficients
        if (!pipeline_eyeblink.optimizeCoefficients(&shape_coefficients_eyeblink, &expr_coefficients_eyeblink)) {
            std::cerr << "Error: Optimization failed" << std::endl;
            return -1;
        }

        // Save results
        pipeline_eyeblink.saveDeformedMesh(
            shape_coefficients_eyeblink, 
            expr_coefficients_eyeblink,
            config.output_dir / "deformed_mesh_fastalk.ply"
        );

        pipeline_eyeblink.saveBackprojectedFaceTo2D(
            shape_coefficients_eyeblink, 
            expr_coefficients_eyeblink,
            config.output_dir / "deformed_mesh_fastalk.png"
        );

        pipeline_eyeblink.saveColoredTargetCloud(
            config.output_dir / "colored_target_cloud_fastalk.ply"
        );

        // Save results
        pipeline_eyeblink.saveDeformedMesh(
            shape_coefficients_eyeblink, 
            expr_coefficients,
            config.output_dir / "transfered_smile_to_fastalk_mesh.ply"
        );

        pipeline_eyeblink.saveBackprojectedFaceTo2D(
            shape_coefficients_eyeblink, 
            expr_coefficients,
            config.output_dir / "transfered_smile_to_fastalk_mesh.png"
        );

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return -1;
    }

    return 0;
}