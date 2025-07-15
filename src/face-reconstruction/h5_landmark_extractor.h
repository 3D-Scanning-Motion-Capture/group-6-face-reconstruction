// h5_landmark_extractor.cpp       Jim Pickrell 2025
//
// Read an H5 file and extract the Landmarks from Json Structure
// which is contained in the file.
// Find the corresponding vertices in the model
// Returns lists of vertices, vertex names, and object indices
//
// Also included here mapping functions from dlib98 to basel60.
//
// Dependencies: Eigen, Hdf5, Nlohman (for json)
// to compile
/*

g++ -std=c++17 h5_landmark_extractor.cpp -o h5_landmark_extractor
    -I/usr/include/eigen3
    -I/usr/include/nlohmann
    -I/usr/include/hdf5/serial
    -L/usr/lib/x86_64-linux-gnu
    -lhdf5_serial_cpp
    -lhdf5_serial

*/

#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <set>
#include <limits>
#include <tuple>
#include <stdexcept>
#include <H5Cpp.h>
#include <nlohmann/json.hpp>
#include <Eigen/Dense>

using namespace H5;
using json = nlohmann::json;
using Eigen::Vector3f;


bool write_landmarks_to_file(const std::string &filename, const std::vector<Vector3f> &landmarks, const std::vector<std::string> &ids, const std::vector<int> &indices)
{

    if (landmarks.size() != ids.size() || landmarks.size() != indices.size())
    {
        std::cerr << "Error: Mismatched sizes in write_landmarks_to_file." << std::endl;
        return false;
    }

    std::ofstream out(filename);

    for (size_t i = 0; i < landmarks.size(); ++i)
    {
        out << landmarks[i](0) << ", " << landmarks[i](1) << ", " << landmarks[i](2) << std::endl;
    }

    out.close();
    return true;
}

// Extract landmarks, names, and matched vertex indices
std::tuple<std::vector<Vector3f>, std::vector<std::string>, std::vector<int>>
extract_landmarks_with_vertices(const std::string &h5file, const std::string &output_txt_file)
{
    // Load vertices from shape/representer/points (3 x N → transpose to N x 3)
    H5File file(h5file, H5F_ACC_RDONLY);
    DataSet vds = file.openDataSet("shape/representer/points");
    hsize_t dims[2];
    vds.getSpace().getSimpleExtentDims(dims);
    std::vector<double> raw(dims[0] * dims[1]);
    vds.read(raw.data(), PredType::NATIVE_DOUBLE);

    std::vector<Vector3f> vertices(dims[1]);
    for (size_t i = 0; i < dims[1]; ++i)
    {
        vertices[i] = Vector3f(
            raw[i],
            raw[i + dims[1]],
            raw[i + 2 * dims[1]]);
    }

    // Read embedded JSON landmark list
    DataSet lds = file.openDataSet("metadata/landmarks/json");
    size_t size = lds.getInMemDataSize();
    std::vector<char> buffer(size + 1);
    lds.read(buffer.data(), lds.getDataType());
    buffer[size] = '\0';

    std::string jsonText(buffer.data());
    json j = json::parse(jsonText);

    std::vector<Vector3f> landmark_points;
    std::vector<std::string> landmark_ids;
    std::vector<int> matched_indices;
    std::set<int> used;

    std::ofstream out(output_txt_file);
    out << "# index : vertex : name : [x, y, z] : distance\n";

    for (size_t i = 0; i < j.size(); ++i)
    {
        Vector3f pt(
            j[i]["coordinates"][0],
            j[i]["coordinates"][1],
            j[i]["coordinates"][2]);
        std::string name = j[i]["id"];

        double bestDist = std::numeric_limits<double>::max();
        int bestIdx = -1;

        for (size_t k = 0; k < vertices.size(); ++k)
        {
            if (used.count(k))
                continue;
            double dist = (pt - vertices[k]).norm();
            if (dist < bestDist)
            {
                bestDist = dist;
                bestIdx = static_cast<int>(k);
            }
        }

        if (bestIdx >= 0)
        {
            used.insert(bestIdx);
            const auto &vtx = vertices[bestIdx];
            out << i << " : vertex " << bestIdx << " : " << name
                << " : [" << vtx(0) << ", " << vtx(1) << ", " << vtx(2) << "]"
                << " : " << bestDist << " mm\n";

            landmark_points.push_back(pt);
            landmark_ids.push_back(name);
            matched_indices.push_back(bestIdx);
        }
    }

    out.close();

    if (landmark_points.size() < 10)
    {
        throw std::runtime_error("Landmark extraction failed — fewer than 10 points found.");
    }

    return {landmark_points, landmark_ids, matched_indices};
}

int map_h5_landmark(int h5_index)
{
    // Hardcoded mapping from .h5 index (0–59) to dlib 68-point index
    static const std::map<int, int> h5_to_dlib = {
        {0, 31},
        {1, 39},
        {2, 32},
        {4, 42},
        {5, 66},
        {6, 8},
        {7, 48},
        {8, 36},
        {9, 52},
        {10, 22},
        {12, 50},
        {14, 48},
        {22, 45},
        {24, 57},
        {26, 62},
        {27, 54},
        {28, 58},
        {29, 43},
        {31, 37},
        {32, 19},
        {33, 21},
        {34, 35},
        {35, 20},
        {37, 33},
        {38, 22},
        {40, 24},
        {41, 23},
        {45, 31},
        {47, 30},
        {48, 56},
        {49, 40},
        {52, 21},
        {53, 51},
        {54, 35},
        {55, 34},
        {56, 54},
        {59, 46}};

    auto it = h5_to_dlib.find(h5_index);
    if (it != h5_to_dlib.end())
    {
        return it->second;
    }
    else
    {
        return -1; // No known match
    }
}

int map_dlib_to_h5(int dlib_index)
{
    static const std::map<int, int> dlib_to_h5 = {
        {8, 6},
        {19, 32},
        {20, 35},
        {21, 33}, // Also maps to 52
        {22, 10}, // Also maps to 38
        {23, 41},
        {24, 40},
        {30, 47},
        {31, 0}, // Also maps to 45
        {32, 2},
        {33, 37},
        {34, 55},
        {35, 34}, // Also maps to 54
        {36, 8},
        {37, 31},
        {39, 1},
        {40, 49},
        {42, 4},
        {43, 29},
        {45, 22},
        {46, 59},
        {48, 7}, // Also maps to 14
        {50, 12},
        {51, 53},
        {52, 9},
        {54, 27}, // Also maps to 56
        {56, 48},
        {57, 24},
        {58, 28},
        {62, 26},
        {66, 5}};

    auto it = dlib_to_h5.find(dlib_index);
    if (it != dlib_to_h5.end())
    {
        return it->second;
    }
    else
    {
        return -1; // No known mapping
    }
}

// // 🔧 Minimal main() that verifies the output
// int main()
// {
//     std::string rootDir = "../../../";
//     std::string dataDir = rootDir + "data/";
//     std::string outputDir = rootDir + "output/";

//     std::string h5file = dataDir + "model2019_bfm.h5";
//     std::string outFile = outputDir + "landmark_map_export.txt";

//     try
//     {
//         auto [points, ids, indices] = extract_landmarks_with_vertices(h5file, outFile);

//         std::cout << "Extracted " << ids.size() << " landmarks from " << h5file << "\n";

//         std::cout << outFile << std::endl;

//         if (points.size() != ids.size() || ids.size() != indices.size())
//         {
//             std::cerr << "Mismatched list sizes — extraction inconsistency.\n";
//             return 1;
//         }

//         for (size_t i = 0; i < std::min<size_t>(5, ids.size()); ++i)
//         {
//             const auto &pt = points[i];
//             std::cout << "  " << i << " : vertex " << indices[i] << " : " << ids[i]
//                       << " : [" << pt(0) << ", " << pt(1) << ", " << pt(2) << "]\n";
//         }
//     }
//     catch (const std::exception &ex)
//     {
//         std::cerr << "Error: " << ex.what() << "\n";
//         return 1;
//     }

//     return 0;
// }
