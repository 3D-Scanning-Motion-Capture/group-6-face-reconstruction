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

private:
    pcl::PointCloud<pcl::PointXYZ>::Ptr points;
    DataSet dataset;
};