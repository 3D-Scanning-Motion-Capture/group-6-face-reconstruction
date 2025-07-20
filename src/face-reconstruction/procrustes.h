#include "Eigen.h"

#include <iostream>

class Procrustes
{
public:
    static MatrixXf getMatrixFromVectors(std::vector<Vector3f> points);
    static bool getTransformation(const std::vector<Vector3f> &sourcePoints, const std::vector<Vector3f> &targetPoints, Eigen::Affine3f &transformation);
    static bool getTransformationFromMat(const MatrixXf &X, const MatrixXf &Y, Eigen::Affine3f &transformation);
    static bool procrustesIgl(
        const Eigen::MatrixXf &X,
        const Eigen::MatrixXf &Y,
        const bool includeScaling,
        const bool includeReflections,
        float &scale,
        Eigen::MatrixXf &R,
        Eigen::MatrixXf &t);

    static bool procrustesIgl(
        const Eigen::MatrixXf &X,
        const Eigen::MatrixXf &Y,
        const bool includeScaling,
        const bool includeReflections,
        Eigen::Affine3f &transformation);
};