#include <iostream>
#include <filesystem>
#include <string>
#include <map>

#include "FaceReconstructionPipeline.h"

namespace fs = std::filesystem;

void printUsage(const char* program_name) {
    std::cout << "Usage: " << program_name << " <mode> [options]\n\n";
    std::cout << "Modes:\n";
    std::cout << "  --recon     Face reconstruction mode\n";
    std::cout << "  --transfer  Face transfer mode\n\n";
    std::cout << "Required options for --recon:\n";
    std::cout << "  --data-dir <path>         Input data directory\n";
    std::cout << "  --model-path <path>       Model file path\n";
    std::cout << "  --frame-number <num>      Frame number to process\n\n";
    std::cout << "Optional options for --recon:\n";
    std::cout << "  --output-dir <path>       Output directory (default: output)\n";
    std::cout << "  --shape-coeffs <num>      Number of shape coefficients (default: 60)\n";
    std::cout << "  --expr-coeffs <num>       Number of expression coefficients (default: 30)\n";
    std::cout << "  --max-steps <num>         Maximum optimization steps (default: 100)\n";
    std::cout << "  --enable-logging          Enable logging (default: disabled)\n\n";
    std::cout << "Additional required options for --transfer:\n";
    std::cout << "  --data-dir-2 <path>       Second data directory\n";
    std::cout << "  --frame-number-2 <num>    Frame number for second dataset\n";
}

std::map<std::string, std::string> parseArguments(int argc, char* argv[]) {
    std::map<std::string, std::string> args;
    
    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        
        if (arg == "--recon" || arg == "--transfer") {
            args["mode"] = arg;
        } else if (arg == "--enable-logging") {
            // Boolean flag - set to "1" if present
            args[arg] = "1";
        } else if (arg.substr(0, 2) == "--" && i + 1 < argc) {
            // Check if next argument is also a flag (starts with --) or if we're at the end
            if (i + 1 >= argc || std::string(argv[i + 1]).substr(0, 2) == "--") {
                std::cerr << "Error: Argument " << arg << " requires a value" << std::endl;
                continue;
            }
            args[arg] = argv[i + 1];
            i++; // Skip the next argument since we used it as a value
        }
    }
    
    return args;
}

int main(int argc, char* argv[]) {
    std::cout << "3D Face Reconstruction using Basel Face Model" << std::endl;
    std::cout << "=============================================" << std::endl;

    if (argc < 2) {
        printUsage(argv[0]);
        return -1;
    }

    auto args = parseArguments(argc, argv);
    
    if (args.find("mode") == args.end()) {
        std::cerr << "Error: Mode (--recon or --transfer) must be specified\n";
        printUsage(argv[0]);
        return -1;
    }

    std::string mode = args["mode"];
    
    if (mode != "--recon" && mode != "--transfer") {
        std::cerr << "Error: Invalid mode. Use --recon or --transfer\n";
        printUsage(argv[0]);
        return -1;
    }

    // Check required arguments
    if (!args.count("--data-dir") || !args.count("--model-path") || !args.count("--frame-number")) {
        std::cerr << "Error: Missing required arguments (--data-dir, --model-path, --frame-number)\n";
        printUsage(argv[0]);
        return -1;
    }

    if (mode == "--transfer" && (!args.count("--data-dir-2") || !args.count("--frame-number-2"))) {
        std::cerr << "Error: Transfer mode requires --data-dir-2 and --frame-number-2\n";
        printUsage(argv[0]);
        return -1;
    }

    try {
        // Setup configuration with default values
        FaceReconstructionPipeline::Config config;
        
        // Parse required arguments
        std::string data_dir = args["--data-dir"];
        std::string model_path = args["--model-path"];
        int frame_number = std::stoi(args["--frame-number"]);
        
        // Parse optional arguments with defaults
        std::string output_dir = args.count("--output-dir") ? args["--output-dir"] : "output";
        int num_shape_coeffs = args.count("--shape-coeffs") ? std::stoi(args["--shape-coeffs"]) : 60;
        int num_expr_coeffs = args.count("--expr-coeffs") ? std::stoi(args["--expr-coeffs"]) : 30;
        int max_steps = args.count("--max-steps") ? std::stoi(args["--max-steps"]) : 100;
        bool enable_logging = args.count("--enable-logging") > 0;

        // Extract video name from data directory for output naming
        std::string video_name = fs::path(data_dir).filename().string();

        // Directory paths
        config.current_dir = fs::current_path();
        config.root_dir = fs::path(config.current_dir / "../../../").lexically_normal();
        config.output_dir = config.root_dir / output_dir;
        config.dataset_dir = config.root_dir / data_dir;
        
        // File paths
        config.h5_file = config.root_dir / model_path;
        config.mapping_index_file = config.root_dir / "configs" / "mapping_index.txt";
        
        // Optimization parameters
        config.frame_number = frame_number;
        config.num_shape_coeffs_to_optimize = num_shape_coeffs;
        config.num_expr_coeffs_to_optimize = num_expr_coeffs;
        config.max_optimization_steps = max_steps;
        config.enable_logging = enable_logging;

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

        // Save results with new naming convention
        pipeline.saveDeformedMesh(
            shape_coefficients, 
            expr_coefficients,
            config.output_dir / ("recon-" + video_name + "-" + std::to_string(frame_number) + ".ply")
        );

        pipeline.saveBackprojectedFaceTo2D(
            shape_coefficients, 
            expr_coefficients,
            config.output_dir / ("recon-" + video_name + "-" + std::to_string(frame_number) + ".png")
        );

        pipeline.saveColoredTargetCloud(
            config.output_dir / ("colored-cloud-" + video_name + "-" + std::to_string(frame_number) + ".ply")
        );

        // If recon mode, we're done here
        if (mode == "--recon") {
            std::cout << "Face reconstruction completed successfully!" << std::endl;
            return 0;
        }

        // Transfer mode - continue with second dataset
        std::string data_dir_2 = args["--data-dir-2"];
        int frame_number_2 = std::stoi(args["--frame-number-2"]);
        
        // Extract video name from second data directory
        std::string video_name_2 = fs::path(data_dir_2).filename().string();

        config.dataset_dir = config.root_dir / data_dir_2;
        config.frame_number = frame_number_2;

        // Create second pipeline
        FaceReconstructionPipeline pipeline_eyeblink(config);
        
        if (!pipeline_eyeblink.isInitialized()) {
            std::cerr << "Error: Failed to initialize second pipeline" << std::endl;
            return -1;
        }

        // Initialize coefficient vectors for second dataset
        Eigen::VectorXd shape_coefficients_eyeblink;
        Eigen::VectorXd expr_coefficients_eyeblink;

        // Optimize coefficients for second dataset
        if (!pipeline_eyeblink.optimizeCoefficients(&shape_coefficients_eyeblink, &expr_coefficients_eyeblink)) {
            std::cerr << "Error: Second optimization failed" << std::endl;
            return -1;
        }

        // Save results for second dataset with new naming convention
        pipeline_eyeblink.saveDeformedMesh(
            shape_coefficients_eyeblink, 
            expr_coefficients_eyeblink,
            config.output_dir / ("recon-" + video_name_2 + "-" + std::to_string(frame_number_2) + ".ply")
        );

        pipeline_eyeblink.saveBackprojectedFaceTo2D(
            shape_coefficients_eyeblink, 
            expr_coefficients_eyeblink,
            config.output_dir / ("recon-" + video_name_2 + "-" + std::to_string(frame_number_2) + ".png")
        );

        pipeline_eyeblink.saveColoredTargetCloud(
            config.output_dir / ("colored-cloud-" + video_name_2 + "-" + std::to_string(frame_number_2) + ".ply")
        );

        // Transfer expression from first to second with new naming convention
        pipeline_eyeblink.saveDeformedMesh(
            shape_coefficients_eyeblink, 
            expr_coefficients,  // Use expression from first dataset
            config.output_dir / ("transfer-" + video_name + "-" + std::to_string(frame_number) + "-to-" + video_name_2 + "-" + std::to_string(frame_number_2) + ".ply")
        );

        pipeline_eyeblink.saveBackprojectedFaceTo2D(
            shape_coefficients_eyeblink, 
            expr_coefficients,  // Use expression from first dataset
            config.output_dir / ("transfer-" + video_name + "-" + std::to_string(frame_number) + "-to-" + video_name_2 + "-" + std::to_string(frame_number_2) + ".png")
        );

        std::cout << "Face transfer completed successfully!" << std::endl;

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return -1;
    } catch (...) {
        std::cerr << "Error: Unknown exception occurred" << std::endl;
        return -1;
    }

    return 0;
}