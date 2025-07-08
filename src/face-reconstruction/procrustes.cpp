#include "procrustes.h"

MatrixXf Procrustes::getMatrixFromVectors(std::vector<Vector3f> points)
{
	MatrixXf mat = MatrixXf::Identity(points.size(), 3);
	for (size_t i = 0; i < points.size(); ++i)
	{
		mat.row(i) = points[i];
	}
	return mat;
}

Matrix4f Procrustes::getTransformation(const std::vector<Vector3f> &sourcePoints, const std::vector<Vector3f> &targetPoints)
	{
		std::cout << "Using updated pose function" << std::endl;
		assert(sourcePoints.size() == targetPoints.size() && "The number of source- and target-points must match.");

		MatrixXf X = getMatrixFromVectors(sourcePoints);
		MatrixXf Y = getMatrixFromVectors(targetPoints);

		Vector3f sourceMean = X.colwise().mean();
		Vector3f targetMean = Y.colwise().mean();

		MatrixXf X_centered = X.rowwise() - sourceMean.transpose();
		MatrixXf Y_centered = Y.rowwise() - targetMean.transpose();

		float X_avg_dist = X_centered.norm();
		float Y_avg_dist = Y_centered.norm();
		float scale = Y_avg_dist / X_avg_dist;

		Y_centered *= scale;

		std::cout << "x_dst: " << X_avg_dist << " | y_dst: " << Y_avg_dist << " | Scale: " << scale << std::endl;

		Matrix3f xTx = Y_centered.transpose() * X_centered;
		JacobiSVD<Matrix3f> svd(xTx, ComputeFullU | ComputeFullV);
		Matrix3f rotation = svd.matrixU() * svd.matrixV().transpose();

		if (rotation.determinant() < 0)
		{
			Matrix3f m;
			rotation = svd.matrixU() * m * svd.matrixV().transpose();
		}

		Vector3f translation = -rotation * scale * sourceMean + targetMean;

		Eigen::Affine3f transform;
		transform.linear() = rotation;
		transform.translation() = translation;
		transform.scale(scale);

		return transform.matrix();
	}