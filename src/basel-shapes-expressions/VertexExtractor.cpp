#include "VertexExtractor.h"
#include <fstream>
#include <iostream>
#include <cmath>
#include <random>
#include <hdf5.h>

VertexExtractor::VertexExtractor() : nShapeComponents(0), nExprComponents(0), nVertices(0) {}

VertexExtractor::~VertexExtractor() {}

bool VertexExtractor::loadH5Data(const std::string& h5Path) {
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

        // Allocate and read data
        meanShape.resize(shape_mean_dims[0]);
        H5Dread(shape_mean_dataset, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, meanShape.data());

        std::vector<double> shapeBasisFlat(shape_basis_dims[0] * shape_basis_dims[1]);
        H5Dread(shape_basis_dataset, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, shapeBasisFlat.data());
        
        basisShape.resize(shape_basis_dims[0]);
        for (size_t i = 0; i < shape_basis_dims[0]; ++i) {
            basisShape[i].resize(shape_basis_dims[1]);
            for (size_t j = 0; j < shape_basis_dims[1]; ++j) {
                basisShape[i][j] = shapeBasisFlat[i * shape_basis_dims[1] + j];
            }
        }

        varShape.resize(shape_basis_dims[1]);
        H5Dread(shape_var_dataset, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, varShape.data());

        meanExpr.resize(shape_mean_dims[0]);
        H5Dread(expr_mean_dataset, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, meanExpr.data());

        std::vector<double> exprBasisFlat(expr_basis_dims[0] * expr_basis_dims[1]);
        H5Dread(expr_basis_dataset, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, exprBasisFlat.data());
        
        basisExpr.resize(expr_basis_dims[0]);
        for (size_t i = 0; i < expr_basis_dims[0]; ++i) {
            basisExpr[i].resize(expr_basis_dims[1]);
            for (size_t j = 0; j < expr_basis_dims[1]; ++j) {
                basisExpr[i][j] = exprBasisFlat[i * expr_basis_dims[1] + j];
            }
        }

        varExpr.resize(expr_basis_dims[1]);
        H5Dread(expr_var_dataset, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, varExpr.data());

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

void VertexExtractor::writePly(const std::string& filename, 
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

std::vector<std::vector<double>> VertexExtractor::reshapeVertices(const std::vector<double>& flatVertices) const {
    std::vector<std::vector<double>> vertices(nVertices, std::vector<double>(3));
    for (size_t i = 0; i < nVertices; ++i) {
        for (size_t j = 0; j < 3; ++j) {
            vertices[i][j] = flatVertices[i * 3 + j];
        }
    }
    return vertices;
}

void VertexExtractor::saveMeanFace(const std::string& filename) const {
    auto meanVertices = reshapeVertices(meanShape);
    writePly(filename, meanVertices, faces);
}

std::vector<double> VertexExtractor::generateRandomShapeCoeffs(int numComponents, double multiplier) const {
    std::vector<double> coeffs(nShapeComponents, 0.0);
    
    for (int i = 0; i < std::min(numComponents, static_cast<int>(nShapeComponents)); ++i) {
        coeffs[i] = multiplier * std::sqrt(varShape[i]);
    }
    
    return coeffs;
}

std::vector<double> VertexExtractor::generateRandomExprCoeffs(int numComponents, double multiplier) const {
    std::vector<double> coeffs(nExprComponents, 0.0);
    
    for (int i = 0; i < std::min(numComponents, static_cast<int>(nExprComponents)); ++i) {
        coeffs[i] = multiplier * std::sqrt(varExpr[i]);
    }
    
    return coeffs;
}

std::vector<double> VertexExtractor::applyShapeModification(const std::vector<double>& shapeCoeffs) const {
    std::vector<double> modifiedShape = meanShape;
    
    for (size_t i = 0; i < meanShape.size(); ++i) {
        for (size_t j = 0; j < nShapeComponents && j < shapeCoeffs.size(); ++j) {
            modifiedShape[i] += basisShape[i][j] * shapeCoeffs[j];
        }
    }
    
    return modifiedShape;
}

std::vector<double> VertexExtractor::applyExpressionModification(const std::vector<double>& exprCoeffs) const {
    std::vector<double> expressionOffset(meanShape.size(), 0.0);
    
    for (size_t i = 0; i < meanShape.size(); ++i) {
        for (size_t j = 0; j < nExprComponents && j < exprCoeffs.size(); ++j) {
            expressionOffset[i] += basisExpr[i][j] * exprCoeffs[j];
        }
    }
    
    std::vector<double> expressedShape = meanShape;
    for (size_t i = 0; i < meanShape.size(); ++i) {
        expressedShape[i] += expressionOffset[i];
    }
    
    return expressedShape;
}

void VertexExtractor::saveModifiedShapeFace(const std::string& filename, 
                                            const std::vector<double>& shapeCoeffs) const {
    auto modifiedShape = applyShapeModification(shapeCoeffs);
    auto modifiedVertices = reshapeVertices(modifiedShape);
    writePly(filename, modifiedVertices, faces);
}

void VertexExtractor::saveExpressionFace(const std::string& filename, 
                                         const std::vector<double>& exprCoeffs) const {
    auto expressedShape = applyExpressionModification(exprCoeffs);
    auto expressedVertices = reshapeVertices(expressedShape);
    writePly(filename, expressedVertices, faces);
}