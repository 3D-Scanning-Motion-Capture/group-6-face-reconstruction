#include "Eigen.h"

#include <iostream>

class Procrustes
{
public:
    static Matrix4f getTransformation(const std::vector<Vector3f> &sourcePoints, const std::vector<Vector3f> &targetPoints);
    static MatrixXf getMatrixFromVectors(std::vector<Vector3f> points);
	
};