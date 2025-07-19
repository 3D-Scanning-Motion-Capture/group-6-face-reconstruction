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

    std::vector<size_t> basel_indices = {
        23595, 24551, 25269, 24648, 25234, 23760, 25085, 28587, 24240, 25005,
        24080, 27165, 25672, 25856, 27824, 27001, 24095, 24442, 5278, 304, 194,
        2800, 197, 4397, 4065, 2771, 183, 1024, 501, 498, 2093, 2277, 509,
        1944, 473, 3734, 4509, 14884, 7513, 31137, 31021, 24772, 29864, 2271,
        4685, 26550, 26367, 2971, 4508, 37163, 25224, 40861, 25209, 41980,
        47416, 27167, 18121, 2974, 1645, 1630, 4489, 30073, 6337, 31128, 27173};

    std::vector<size_t> dataeset_indices = {
        33, 34, 41, 35, 40, 36, 39, 37, 38, 60, 61, 67, 62, 66, 63, 65, 64, 96,
        46, 45, 47, 44, 48, 43, 49, 42, 50, 72, 71, 73, 70, 74, 69, 75, 68, 97,
        51, 52, 53, 54, 57, 55, 56, 59, 58, 76, 88, 82, 92, 77, 89, 95, 87, 86,
        85, 94, 84, 81, 91, 93, 83, 78, 79, 80, 90};
    
    // std::vector<Eigen::Vector3f> basel_landmarks =
    // {
    //     Eigen::Vector3f(-47.888699, -36.277802, -87.017502),
    //     Eigen::Vector3f(-39.835400, -47.238899, -98.048103),
    //     Eigen::Vector3f(-39.085800, -43.119801, -96.693703),
    //     Eigen::Vector3f(-32.166698, -48.138000, -101.212997),
    //     Eigen::Vector3f(-31.117701, -43.169998, -98.703499),
    //     Eigen::Vector3f(-24.573900, -45.626900, -101.239998),
    //     Eigen::Vector3f(-25.079300, -42.509499, -98.627502),
    //     Eigen::Vector3f(-17.814100, -46.056198, -104.135002),
    //     Eigen::Vector3f(-19.306400, -40.868599, -97.883301),
    //     Eigen::Vector3f(-42.855099, -32.125801, -87.761101),
    //     Eigen::Vector3f(-38.926300, -34.979698, -91.532799),
    //     Eigen::Vector3f(-39.033401, -31.810801, -90.803902),
    //     Eigen::Vector3f(-31.003099, -37.097301, -94.986504),
    //     Eigen::Vector3f(-31.283600, -30.504400, -94.117599),
    //     Eigen::Vector3f(-25.027800, -36.383801, -94.600700),
    //     Eigen::Vector3f(-24.695, -30.600599, -93.624702),
    //     Eigen::Vector3f(-21.240299, -32.016998, -92.464104),
    //     Eigen::Vector3f(-30.077400, -34.317799, -95.085899),
    //     Eigen::Vector3f(50.983299, -38.621101, -85.905296),
    //     Eigen::Vector3f(46.634102, -49.386799, -94.217499),
    //     Eigen::Vector3f(45.114399, -43.423500, -93.593102),
    //     Eigen::Vector3f(39.569000, -50.438301, -99.100502),
    //     Eigen::Vector3f(39.021099, -45.969299, -97.916603),
    //     Eigen::Vector3f(30.610800, -52.345402, -103.512001),
    //     Eigen::Vector3f(30.012800, -46.734798, -100.944000),
    //     Eigen::Vector3f(20.822800, -49.902599, -105.696999),
    //     Eigen::Vector3f(20.689400, -45.986698, -102.786003),
    //     Eigen::Vector3f(41.532600, -33.182499, -88.318398),
    //     Eigen::Vector3f(38.926300, -34.979698, -91.532799),
    //     Eigen::Vector3f(39.391998, -30.708401, -89.993103),
    //     Eigen::Vector3f(31.003099, -37.097301, -94.986504),
    //     Eigen::Vector3f(31.283600, -30.504400, -94.117599),
    //     Eigen::Vector3f(24.191299, -36.079601, -94.352798),
    //     Eigen::Vector3f(23.403999, -31.536800, -93.455902),
    //     Eigen::Vector3f(19.952101, -32.929401, -92.927696),
    //     Eigen::Vector3f(31.101999, -33.314400, -94.862000),
    //     Eigen::Vector3f(1.47013, -32.548, -111.102),
    //     Eigen::Vector3f(0.886804, -20.4761, -119.769),
    //     Eigen::Vector3f(1.08544, -902668.0, -128.107), // wrong value?
    //     Eigen::Vector3f(0.0, -1.97613, -131.126),
    //     Eigen::Vector3f(0.0, 4.58736, -128.4),
    //     Eigen::Vector3f(-12.848900, 2.903740, -117.178001),
    //     Eigen::Vector3f(-7.812840, 2.056540, -125.247002),
    //     Eigen::Vector3f(13.297200, 3.411690, -115.954002),
    //     Eigen::Vector3f(9.905250, 1.660900, -122.728996),
    //     Eigen::Vector3f(-17.997499, 38.589500, -100.440002),
    //     Eigen::Vector3f(-14.323600, 37.845501, -97.408501),
    //     Eigen::Vector3f(17.997499, 38.589500, -100.440002),
    //     Eigen::Vector3f(14.911800, 38.335899, -98.745697),
    //     Eigen::Vector3f(-13.448300, 33.475300, -106.767998),
    //     Eigen::Vector3f(-12.150000, 34.077599, -103.607002),
    //     Eigen::Vector3f(-11.555200, 43.830299, -104.768997),
    //     Eigen::Vector3f(-10.988400, 41.507702, -104.196999),
    //     Eigen::Vector3f(-6.230450, 44.795399, -106.730003),
    //     Eigen::Vector3f(0.000000, 45.161201, -107.362999),
    //     Eigen::Vector3f(0.000000, 42.586102, -106.575996),
    //     Eigen::Vector3f(6.230460, 44.795399, -106.730003),
    //     Eigen::Vector3f(13.644300, 32.818699, -107.348999),
    //     Eigen::Vector3f(12.150000, 34.077599, -103.607002),
    //     Eigen::Vector3f(10.988400, 41.507702, -104.196999),
    //     Eigen::Vector3f(13.116400, 42.572102, -103.602997),
    //     Eigen::Vector3f(-3.708250, 32.743198, -108.934998),
    //     Eigen::Vector3f(3.708250, 32.743198, -108.934998),
    //     Eigen::Vector3f(0.000000, 31.025499, -111.327003),
    //     Eigen::Vector3f(0.000000, 32.595001, -109.24800)
    // };

private:
    pcl::PointCloud<pcl::PointXYZ>::Ptr points;
    DataSet dataset;
};