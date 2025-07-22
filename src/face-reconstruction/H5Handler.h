#pragma once

#include <vector>
#include <string>
#include <iostream>
#include <fstream>
#include <sstream>
#include <set>
#include <limits>
#include <tuple>
#include <stdexcept>

#include <pcl/io/ply_io.h>
#include <pcl/point_types.h>
#include <Eigen/Dense>
#include <H5Cpp.h>
#include <nlohmann/json.hpp>

using namespace H5;
using json = nlohmann::json;

class H5Handler
{
public:
    bool initModel(const std::string &model_path);
    static bool write_landmarks_to_file(const std::string &filename, const std::vector<Eigen::Vector3f> &landmarks, const std::vector<std::string> &ids, const std::vector<int> &indices);
    static std::tuple<std::vector<Eigen::Vector3f>, std::vector<std::string>, std::vector<int>>
    extract_landmarks_with_vertices(const std::string &h5file);
    static int map_dlib_to_h5(int dlib_index);
    static int map_h5_landmark(int h5_index);
    bool loadLandmarks(Eigen::MatrixXf &landmark_matrix);

    pcl::PointCloud<pcl::PointXYZ>::Ptr getPoints() const { return points; }

    // Getters for shape model
    Eigen::VectorXd& getMeanShape() { return mean_shape; }
    Eigen::MatrixXd& getBasisShape() { return basis_shape; }
    Eigen::VectorXd& getVarShape() { return var_shape; }

    // Getters for expression model
    Eigen::VectorXd& getMeanExpression() { return mean_expr; }
    Eigen::MatrixXd& getBasisExpression() { return basis_expr; }
    Eigen::VectorXd& getVarExpression() { return var_expr; }
    

private:
    // Shape model
    Eigen::VectorXd mean_shape;
    Eigen::MatrixXd basis_shape;
    Eigen::VectorXd var_shape;

    // Expression model
    Eigen::VectorXd mean_expr;
    Eigen::MatrixXd basis_expr;
    Eigen::VectorXd var_expr;

    // 3D point cloud
    pcl::PointCloud<pcl::PointXYZ>::Ptr points;

    // HDF5 dataset handle (e.g. for shape/representer/points)
    H5::DataSet dataset;

    // Helpers to read from HDF5 into Eigen
    void readVectorDataset(const H5::H5File& file, const std::string& name, Eigen::VectorXd& vec);
    void readMatrixDataset(const H5::H5File& file, const std::string& name, Eigen::MatrixXd& mat);
};