#include "H5Handler.h"
#include <cmath>
#include <random>
#include <hdf5.h>
#include <pcl/io/ply_io.h>
#include <pcl/point_types.h>
#include <pcl/PolygonMesh.h>
#include <pcl/conversions.h>
#include <pcl/Vertices.h>

bool H5Handler::initModel(const std::string &model_path, bool enable_logging)
{
    H5File file(model_path, H5F_ACC_RDONLY);
    enable_logging_ = enable_logging;
    dataset = file.openDataSet("shape/representer/points");

    if(enable_logging_){
        std::cout << "Opened dataset shape/representer/points" << std::endl;
    }


    hsize_t dims[2];
    dataset.getSpace().getSimpleExtentDims(dims);
    if(enable_logging_){
        std::cout << "Dimensions: " << dims[0] << " x " << dims[1] << std::endl;
    }
    std::vector<double> raw(dims[0] * dims[1]);
    dataset.read(raw.data(), PredType::NATIVE_DOUBLE);
    if(enable_logging_){
        std::cout << "Read " << raw.size() << " values from dataset." << std::endl;
    }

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


    if(enable_logging_){
        std::cout << "Loaded " << points->size() << " points from model." << std::endl;
    }

    // === Load Shape Model ===
    readVectorDataset(file, "shape/model/mean", mean_shape);
    readMatrixDataset(file, "shape/model/pcaBasis", basis_shape);
    readVectorDataset(file, "shape/model/pcaVariance", var_shape);

    // === Load Expression Model ===
    readVectorDataset(file, "expression/model/mean", mean_expr);
    readMatrixDataset(file, "expression/model/pcaBasis", basis_expr);
    readVectorDataset(file, "expression/model/pcaVariance", var_expr);

    // Loading faces
    DataSet dataset_faces = file.openDataSet("shape/representer/cells");
    hsize_t face_dims[2];
    dataset_faces.getSpace().getSimpleExtentDims(face_dims);
    std::vector<int> face_data(face_dims[0] * face_dims[1]);
    dataset_faces.read(face_data.data(), PredType::NATIVE_INT);

    for (size_t i = 0; i < face_dims[1]; ++i)
    {
        std::vector<int> face(3);
        face[0] = face_data[i];
        face[1] = face_data[i + face_dims[1]];
        face[2] = face_data[i + 2 * face_dims[1]];
        faces.push_back(face);
    }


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

    if(enable_logging_){
        std::cout << "Loaded vector: " << name << " (" << dims[0] << " elements)" << std::endl;
    }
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
    
    if(enable_logging_){
        std::cout << "Loaded matrix: " << name << " (" << dims[0] << "x" << dims[1] << ")" << std::endl;
    }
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

// VertexExtractor functionality implementation

bool H5Handler::loadH5Data(const std::string& h5Path) {
    hid_t file_id = H5Fopen(h5Path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    if (file_id < 0) {
        std::cerr << "Error opening HDF5 file: " << h5Path << std::endl;
        return false;
    }

    try {
        // Load shape data
        hid_t shape_mean_dataset = H5Dopen2(file_id, "/shape/model/mean", H5P_DEFAULT);
        hid_t shape_basis_dataset = H5Dopen2(file_id, "/shape/model/pcaBasis", H5P_DEFAULT);
        hid_t shape_var_dataset = H5Dopen2(file_id, "/shape/model/pcaVariance", H5P_DEFAULT);

        // Load expression data
        hid_t expr_mean_dataset = H5Dopen2(file_id, "/expression/model/mean", H5P_DEFAULT);
        hid_t expr_basis_dataset = H5Dopen2(file_id, "/expression/model/pcaBasis", H5P_DEFAULT);
        hid_t expr_var_dataset = H5Dopen2(file_id, "/expression/model/pcaVariance", H5P_DEFAULT);

        // Load faces
        hid_t faces_dataset = H5Dopen2(file_id, "/shape/representer/cells", H5P_DEFAULT);

        // Get dimensions
        hid_t shape_mean_space = H5Dget_space(shape_mean_dataset);
        hsize_t shape_mean_dims[1];
        H5Sget_simple_extent_dims(shape_mean_space, shape_mean_dims, nullptr);
        
        hid_t shape_basis_space = H5Dget_space(shape_basis_dataset);
        hsize_t shape_basis_dims[2];
        H5Sget_simple_extent_dims(shape_basis_space, shape_basis_dims, nullptr);

        hid_t expr_basis_space = H5Dget_space(expr_basis_dataset);
        hsize_t expr_basis_dims[2];
        H5Sget_simple_extent_dims(expr_basis_space, expr_basis_dims, nullptr);

        hid_t faces_space = H5Dget_space(faces_dataset);
        hsize_t faces_dims[2];
        H5Sget_simple_extent_dims(faces_space, faces_dims, nullptr);

        // Set dimensions
        nVertices = shape_mean_dims[0] / 3;
        nShapeComponents = shape_basis_dims[1];
        nExprComponents = expr_basis_dims[1];

        // Read shape data into Eigen structures
        std::vector<double> shape_mean_buffer(shape_mean_dims[0]);
        H5Dread(shape_mean_dataset, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, shape_mean_buffer.data());
        mean_shape = Eigen::Map<Eigen::VectorXd>(shape_mean_buffer.data(), shape_mean_dims[0]);

        std::vector<double> shape_basis_buffer(shape_basis_dims[0] * shape_basis_dims[1]);
        H5Dread(shape_basis_dataset, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, shape_basis_buffer.data());
        basis_shape = Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>(
            shape_basis_buffer.data(), shape_basis_dims[0], shape_basis_dims[1]);

        std::vector<double> shape_var_buffer(shape_basis_dims[1]);
        H5Dread(shape_var_dataset, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, shape_var_buffer.data());
        var_shape = Eigen::Map<Eigen::VectorXd>(shape_var_buffer.data(), shape_basis_dims[1]);

        // Read expression data into Eigen structures
        std::vector<double> expr_mean_buffer(shape_mean_dims[0]);
        H5Dread(expr_mean_dataset, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, expr_mean_buffer.data());
        mean_expr = Eigen::Map<Eigen::VectorXd>(expr_mean_buffer.data(), shape_mean_dims[0]);

        std::vector<double> expr_basis_buffer(expr_basis_dims[0] * expr_basis_dims[1]);
        H5Dread(expr_basis_dataset, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, expr_basis_buffer.data());
        basis_expr = Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>(
            expr_basis_buffer.data(), expr_basis_dims[0], expr_basis_dims[1]);

        std::vector<double> expr_var_buffer(expr_basis_dims[1]);
        H5Dread(expr_var_dataset, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, expr_var_buffer.data());
        var_expr = Eigen::Map<Eigen::VectorXd>(expr_var_buffer.data(), expr_basis_dims[1]);

        // Read faces (transpose from 3xN to Nx3)
        std::vector<int> facesFlat(faces_dims[0] * faces_dims[1]);
        H5Dread(faces_dataset, H5T_NATIVE_INT, H5S_ALL, H5S_ALL, H5P_DEFAULT, facesFlat.data());
        
        faces.resize(faces_dims[1]);
        for (size_t i = 0; i < faces_dims[1]; ++i) {
            faces[i].resize(3);
            for (size_t j = 0; j < 3; ++j) {
                faces[i][j] = facesFlat[j * faces_dims[1] + i];
            }
        }

        // Close datasets and spaces
        H5Dclose(shape_mean_dataset);
        H5Dclose(shape_basis_dataset);
        H5Dclose(shape_var_dataset);
        H5Dclose(expr_mean_dataset);
        H5Dclose(expr_basis_dataset);
        H5Dclose(expr_var_dataset);
        H5Dclose(faces_dataset);
        H5Sclose(shape_mean_space);
        H5Sclose(shape_basis_space);
        H5Sclose(expr_basis_space);
        H5Sclose(faces_space);

    } catch (const std::exception& e) {
        std::cerr << "Error reading HDF5 data: " << e.what() << std::endl;
        H5Fclose(file_id);
        return false;
    }

    H5Fclose(file_id);
    return true;
}

void H5Handler::writePly(const std::string& filename, 
                         const std::vector<std::vector<double>>& vertices, 
                         const std::vector<std::vector<int>>& faces) const {
    std::ofstream file(filename);
    if (!file.is_open()) {
        std::cerr << "Error opening file for writing: " << filename << std::endl;
        return;
    }

    file << "ply\n";
    file << "format ascii 1.0\n";
    file << "element vertex " << vertices.size() << "\n";
    file << "property float x\n";
    file << "property float y\n";
    file << "property float z\n";
    file << "element face " << faces.size() << "\n";
    file << "property list uchar int vertex_indices\n";
    file << "end_header\n";

    for (const auto& vertex : vertices) {
        file << vertex[0] << " " << vertex[1] << " " << vertex[2] << "\n";
    }

    for (const auto& face : faces) {
        file << "3 " << face[0] << " " << face[1] << " " << face[2] << "\n";
    }

    file.close();
}

std::vector<std::vector<double>> H5Handler::reshapeVertices(const std::vector<double>& flatVertices) const {
    std::vector<std::vector<double>> vertices(nVertices, std::vector<double>(3));
    for (size_t i = 0; i < nVertices; ++i) {
        for (size_t j = 0; j < 3; ++j) {
            vertices[i][j] = flatVertices[i * 3 + j];
        }
    }
    return vertices;
}

void H5Handler::saveMeanFace(const std::string& filename) const {
    std::vector<double> meanShapeVec(mean_shape.data(), mean_shape.data() + mean_shape.size());
    auto meanVertices = reshapeVertices(meanShapeVec);
    writePly(filename, meanVertices, faces);
}

std::vector<double> H5Handler::generateRandomShapeCoeffs(int numComponents, double multiplier) const {
    std::vector<double> coeffs(nShapeComponents, 0.0);
    
    for (int i = 0; i < std::min(numComponents, static_cast<int>(nShapeComponents)); ++i) {
        coeffs[i] = multiplier * std::sqrt(var_shape[i]);
    }
    
    return coeffs;
}

std::vector<double> H5Handler::generateRandomExprCoeffs(int numComponents, double multiplier) const {
    std::vector<double> coeffs(nExprComponents, 0.0);
    
    for (int i = 0; i < std::min(numComponents, static_cast<int>(nExprComponents)); ++i) {
        coeffs[i] = multiplier * std::sqrt(var_expr[i]);
    }
    
    return coeffs;
}

std::vector<double> H5Handler::applyShapeModification(const std::vector<double>& shapeCoeffs) const {
    Eigen::VectorXd coeffsEigen = Eigen::Map<const Eigen::VectorXd>(shapeCoeffs.data(), 
                                                                     std::min(shapeCoeffs.size(), (size_t)basis_shape.cols()));
    Eigen::VectorXd modifiedShape = mean_shape + basis_shape * coeffsEigen;
    
    std::vector<double> result(modifiedShape.data(), modifiedShape.data() + modifiedShape.size());
    return result;
}

std::vector<double> H5Handler::applyExpressionModification(const std::vector<double>& exprCoeffs) const {
    Eigen::VectorXd coeffsEigen = Eigen::Map<const Eigen::VectorXd>(exprCoeffs.data(), 
                                                                     std::min(exprCoeffs.size(), (size_t)basis_expr.cols()));
    Eigen::VectorXd expressedShape = mean_shape + basis_expr * coeffsEigen;
    
    std::vector<double> result(expressedShape.data(), expressedShape.data() + expressedShape.size());
    return result;
}

void H5Handler::saveModifiedShapeFace(const std::string& filename, 
                                      const std::vector<double>& shapeCoeffs) const {
    auto modifiedShape = applyShapeModification(shapeCoeffs);
    auto modifiedVertices = reshapeVertices(modifiedShape);
    writePly(filename, modifiedVertices, faces);
}

void H5Handler::saveExpressionFace(const std::string& filename, 
                                   const std::vector<double>& exprCoeffs) const {
    auto expressedShape = applyExpressionModification(exprCoeffs);
    auto expressedVertices = reshapeVertices(expressedShape);
    writePly(filename, expressedVertices, faces);
}




bool H5Handler::generateMesh(pcl::PointCloud<pcl::PointXYZ>::Ptr points, std::vector<std::vector<int>> faces, pcl::PolygonMesh &mesh)
{
    if (points->empty() || faces.empty())
    {
        std::cerr << "Error: Empty point cloud or face list." << std::endl;
        return false;
    }

    // Step 2: Convert to PCL PointCloud2
    pcl::PolygonMesh new_mesh;
    pcl::toPCLPointCloud2(*points, new_mesh.cloud);

    // Step 3: Create faces
    for (size_t i = 0; i < faces.size(); ++i) {

        const auto& face = faces[i];
        std::set<int> unique(face.begin(), face.end());
        if(face.size() < 3 || unique.size() < 3) {
            std::cerr << "Skipping degenerate face: " << i << "| ";;
            for (int idx : face) std::cerr << idx << " ";
            std::cerr << std::endl;
            continue; // Skip degenerate faces
        }

    
        pcl::Vertices v;
        v.vertices = {face[0], face[1], face[2]};
        new_mesh.polygons.push_back(v);
    }
    mesh = new_mesh;
    return true;
}