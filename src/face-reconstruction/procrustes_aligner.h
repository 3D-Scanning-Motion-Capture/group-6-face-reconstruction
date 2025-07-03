#pragma once
#include "SimpleMesh.h"
#include <iostream>

class ProcrustesAligner {
public:
	Matrix4f estimatePose(const std::vector<Vector3f>& sourcePoints, const std::vector<Vector3f>& targetPoints) {
		ASSERT(sourcePoints.size() == targetPoints.size() && "The number of source and target points should be the same, since every source point is matched with corresponding target point.");

		// We estimate the pose between source and target points using Procrustes algorithm.
		// Our shapes have the same scale, therefore we don't estimate scale. We estimated rotation and translation
		// from source points to target points.

		auto sourceMean = computeMean(sourcePoints);
		auto targetMean = computeMean(targetPoints);
		
		Matrix3f rotation = estimateRotation(sourcePoints, sourceMean, targetPoints, targetMean);
		double scale = estimateScale(sourcePoints, targetPoints, sourceMean, targetMean, rotation);
		Vector3f translation = computeTranslation(sourceMean, targetMean, rotation, scale);

		// TODO: Compute the transformation matrix by using the computed rotation and translation.
		// You can access parts of the matrix with .block(start_row, start_col, num_rows, num_cols) = elements
		
		std::cout << scale << std::endl;

		Matrix4f estimatedPose = Matrix4f::Identity();
		estimatedPose.block(0, 0, 3, 3) = rotation;
		estimatedPose.block(0, 3, 3, 1) = translation;
		return estimatedPose;
	}

private:
	Vector3f computeMean(const std::vector<Vector3f>& points) {
		// TODO: Compute the mean of input points.
		// Hint: You can use the .size() method to get the length of a vector.

		Vector3f mean = Vector3f::Zero();
		for(auto p : points)
		{
			mean += p;
		}
		mean /= points.size();

		return mean;
	}

	double estimateScale(const std::vector<Vector3f>& sourcePoints, const std::vector<Vector3f>& targetPoints, const Vector3f sourceMean, const Vector3f& targetMean, const Matrix3f rotation) 
	{
		MatrixXf x = MatrixXf::Zero(sourcePoints.size(), 3);
		MatrixXf y = MatrixXf::Zero(targetPoints.size(), 3);

		for(int i = 0; i < sourcePoints.size(); ++i)
		{
			Vector3f normalized_src = sourcePoints[i] - sourceMean;
			x(i, 0) = normalized_src.x();
			x(i, 1) = normalized_src.y();
			x(i, 2) = normalized_src.z();
		}

		for(int i = 0; i < targetPoints.size(); ++i)
		{
			Vector3f normalized_target = sourcePoints[i] - sourceMean;
			y(i, 0) = normalized_target.x();
			y(i, 1) = normalized_target.y();
			y(i, 2) = normalized_target.z();
		}

		double numerator = (y.transpose() * x * rotation).trace();
		double denominator = (x.transpose() * x).trace();
		double scale = numerator / denominator;
		return scale;
	}


	Matrix3f estimateRotation(const std::vector<Vector3f>& sourcePoints, const Vector3f& sourceMean, const std::vector<Vector3f>& targetPoints, const Vector3f& targetMean) {
		// TODO: Estimate the rotation from source to target points, following the Procrustes algorithm.
		// To compute the singular value decomposition you can use JacobiSVD() from Eigen.
		// Hint: You can initialize an Eigen matrix with "MatrixXf m(num_rows,num_cols);" and access/modify parts of it using the .block() method (see above).

		Matrix3f rotation = Matrix3f::Identity(); 
		MatrixXf xHat = MatrixXf::Zero(sourcePoints.size(), 3);
		MatrixXf x = MatrixXf::Zero(targetPoints.size(), 3);

		for(int i = 0; i < sourcePoints.size(); ++i)
		{
			Vector3f normalized_src = sourcePoints[i] - sourceMean;
			xHat(i, 0) = normalized_src.x();
			xHat(i, 1) = normalized_src.y();
			xHat(i, 2) = normalized_src.z();
		}

		for(int i = 0; i < targetPoints.size(); ++i) 
		{
			Vector3f normalized_target = targetPoints[i] - targetMean;
			x(i, 0) = normalized_target.x();
			x(i, 1) = normalized_target.y();
			x(i, 2) = normalized_target.z();
		}

		Matrix3f xTx = x.transpose() * xHat;
		JacobiSVD<Matrix3f> svd(xTx, ComputeFullU | ComputeFullV);
		rotation = svd.matrixU() * svd.matrixV().transpose();

		if(rotation.determinant() == -1)
		{
			Matrix3f m;
			m << 1, 0, 0, 0, 1, 0, 0, -1;
			rotation = svd.matrixU() * m * svd.matrixV().transpose();
		}

		return rotation;
	}

	Vector3f computeTranslation(const Vector3f& sourceMean, const Vector3f& targetMean, const Matrix3f& rotation, double scale) {
		// TODO: Compute the translation vector from source to target points.

		Vector3f translation = Vector3f::Zero();
		translation = -rotation * scale * sourceMean + targetMean;
        return translation;
	}

};
 