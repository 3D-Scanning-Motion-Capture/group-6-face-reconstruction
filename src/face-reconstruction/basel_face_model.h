#pragma once

#include <Eigen/Dense>
#include <vector>
#include <string>
#include <pcl/io/ply_io.h>
#include <Eigen/Dense>

// PCL
#include <pcl/common/io.h>
#include <pcl/filters/extract_indices.h>
#include <pcl/filters/passthrough.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/PolygonMesh.h>
#include <pcl/TextureMesh.h>


class BaselFaceModel {
public:
    BaselFaceModel();
    ~BaselFaceModel();

    bool loadModel(const std::string& model_path);
    bool loadMesh(const std::string& mesh_path);

    Eigen::MatrixXd generateFace(const Eigen::VectorXd& shape_params,
                                const Eigen::VectorXd& color_params) const;

    Eigen::MatrixXd getMeanShape() const { return mean_shape_; }
    Eigen::MatrixXd getMeanColor() const { return mean_color_; }
    Eigen::MatrixXd getShapePCA() const { return shape_pca_; }
    Eigen::MatrixXd getColorPCA() const { return color_pca_; }
    Eigen::VectorXd getShapeVariance() const { return shape_variance_; }
    Eigen::VectorXd getColorVariance() const { return color_variance_; }

    int getNumVertices() const { return num_vertices_; }
    int getNumTriangles() const { return num_triangles_; }
    pcl::PolygonMesh getMesh() const { return mesh_; }

private:
    Eigen::MatrixXd mean_shape_;
    Eigen::MatrixXd mean_color_;
    Eigen::MatrixXd shape_pca_;
    Eigen::MatrixXd color_pca_;
    Eigen::VectorXd shape_variance_;
    Eigen::VectorXd color_variance_;
    Eigen::MatrixXi triangles_;

    pcl::PolygonMesh mesh_;

    int num_vertices_;
    int num_triangles_;
    int num_shape_components_;
    int num_color_components_;
};