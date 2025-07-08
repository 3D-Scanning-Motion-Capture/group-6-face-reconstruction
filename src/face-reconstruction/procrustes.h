#include "Eigen.h"

#include <iostream>

class Procrustes
{
public:
    static MatrixXf getMatrixFromVectors(std::vector<Vector3f> points);
    static Eigen::Affine3f getTransformation(const std::vector<Vector3f> &sourcePoints, const std::vector<Vector3f> &targetPoints);
    static Eigen::Affine3f getTransformationFromMat(const MatrixXf &X, const MatrixXf &Y);
    // static MatrixXf transformPoints(MatrixXf& points, const Eigen::Affine3f& transformation);
};