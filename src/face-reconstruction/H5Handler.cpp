#include "H5Handler.h"

bool H5Handler::initModel(const std::string &model_path)
{
    H5File file(model_path, H5F_ACC_RDONLY);
    dataset = file.openDataSet("shape/representer/points");

    std::cout << "Opened dataset shape/representer/points" << std::endl;


    hsize_t dims[2];
    dataset.getSpace().getSimpleExtentDims(dims);
    std::cout << "Dimensions: " << dims[0] << " x " << dims[1] << std::endl;
    std::vector<double> raw(dims[0] * dims[1]);
    dataset.read(raw.data(), PredType::NATIVE_DOUBLE);
    std::cout << "Read " << raw.size() << " values from dataset." << std::endl;

    points = pcl::PointCloud<pcl::PointXYZ>::Ptr(new pcl::PointCloud<pcl::PointXYZ>());
    points->reserve(dims[1]);

    for (size_t i = 0; i < dims[1]; ++i)
    {
        pcl::PointXYZ point;
        point.x = raw[i];
        point.y = raw[i + dims[1]];
        point.z = raw[i + 2 * dims[1]];
        points->push_back(point);
    }


    
    std::cout << "Loaded " << points->size() << " points from model." << std::endl;

    // === Load Shape Model ===
    readVectorDataset(file, "shape/model/mean", mean_shape);
    readMatrixDataset(file, "shape/model/pcaBasis", basis_shape);
    readVectorDataset(file, "shape/model/pcaVariance", var_shape);

    // === Load Expression Model ===
    readVectorDataset(file, "expression/model/mean", mean_expr);
    readMatrixDataset(file, "expression/model/pcaBasis", basis_expr);
    readVectorDataset(file, "expression/model/pcaVariance", var_expr);


    return true;
}

void H5Handler::readVectorDataset(const H5File& file, const std::string& name, Eigen::VectorXd& vec)
{
    DataSet ds = file.openDataSet(name);
    DataSpace space = ds.getSpace();

    hsize_t dims[1];
    space.getSimpleExtentDims(dims);

    std::vector<double> buffer(dims[0]);
    ds.read(buffer.data(), PredType::NATIVE_DOUBLE);

    vec = Eigen::Map<Eigen::VectorXd>(buffer.data(), dims[0]);

    std::cout << "Loaded vector: " << name << " (" << dims[0] << " elements)" << std::endl;
}

void H5Handler::readMatrixDataset(const H5File& file, const std::string& name, Eigen::MatrixXd& mat)
{
    DataSet ds = file.openDataSet(name);
    DataSpace space = ds.getSpace();

    hsize_t dims[2];
    space.getSimpleExtentDims(dims);

    std::vector<double> buffer(dims[0] * dims[1]);
    ds.read(buffer.data(), PredType::NATIVE_DOUBLE);

    mat = Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>(buffer.data(), dims[0], dims[1]);

    std::cout << "Loaded matrix: " << name << " (" << dims[0] << "x" << dims[1] << ")" << std::endl;
}

std::tuple<std::vector<Eigen::Vector3f>, std::vector<std::string>, std::vector<int>>
H5Handler::extract_landmarks_with_vertices(const std::string &h5file)
{
    // Load vertices from shape/representer/points (3 x N → transpose to N x 3)
    H5File file(h5file, H5F_ACC_RDONLY);
    DataSet vds = file.openDataSet("shape/representer/points");

    hsize_t dims[2];
    vds.getSpace().getSimpleExtentDims(dims);
    std::vector<double> raw(dims[0] * dims[1]);
    vds.read(raw.data(), PredType::NATIVE_DOUBLE);

    std::vector<Eigen::Vector3f> vertices(dims[1]);
    for (size_t i = 0; i < dims[1]; ++i)
    {
        vertices[i] = Eigen::Vector3f(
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

    std::vector<Eigen::Vector3f> landmark_points;
    std::vector<std::string> landmark_ids;
    std::vector<int> matched_indices;
    std::set<int> used;

    for (size_t i = 0; i < j.size(); ++i)
    {
        Eigen::Vector3f pt(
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
            landmark_points.push_back(pt);
            landmark_ids.push_back(name);
            matched_indices.push_back(bestIdx);
        }
    }

    if (landmark_points.size() < 10)
    {
        throw std::runtime_error("Landmark extraction failed — fewer than 10 points found.");
    }

    return {landmark_points, landmark_ids, matched_indices};
}

bool H5Handler::write_landmarks_to_file(const std::string &filename, const std::vector<Eigen::Vector3f> &landmarks, const std::vector<std::string> &ids, const std::vector<int> &indices)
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

int H5Handler::map_h5_landmark(int h5_index)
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

int H5Handler::map_dlib_to_h5(int dlib_index)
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

bool H5Handler::loadLandmarks(Eigen::MatrixXf &landmark_matrix) 
{
    std::ifstream file("../../../data/mapping.csv");
    std::string line;
    std::vector<std::vector<std::string>> values;

    while(std::getline(file,line))
    {
        std::istringstream ss(line);
        std::vector<std::string> row_entries;
        std::string entry;
        while(ss >> entry)
        {
            row_entries.push_back(entry);
        }
        values.push_back(row_entries);
    }
    file.close();

    if (values.empty())
    {
        std::cerr << "Error: No data found in file." << std::endl;
        return false;
    }

    Eigen::MatrixXf points(values.size(), 3);

    for(size_t i = 0; i < values.size(); ++i)
    {
        if (values[i].size() != 3)
        {
            std::cerr << "Error: Invalid number of columns in row " << i << std::endl;
            for (const auto &val : values[i])
            {
                std::cerr << val << " ";
            }
            std::cerr << std::endl;
            return false;
        }
        points(i, 0) = std::stof(values[i][0]);
        points(i, 1) = std::stof(values[i][1]);
        points(i, 2) = std::stof(values[i][2]);
    }

    landmark_matrix = points;
    
    return true;
}
