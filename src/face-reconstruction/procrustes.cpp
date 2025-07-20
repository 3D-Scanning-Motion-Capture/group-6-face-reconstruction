#include "procrustes.h"

#include <igl/procrustes.h>

/**
 * transform from std::vector<Vector3f> to MatrixXf.
 * The returned matrix contains one 3d point per row
 */
MatrixXf Procrustes::getMatrixFromVectors(std::vector<Vector3f> points)
{
	MatrixXf mat = MatrixXf::Identity(points.size(), 3);
	for (size_t i = 0; i < points.size(); ++i)
	{
		mat.row(i) = points[i];
	}
	return mat;
}


bool Procrustes::procrustesIgl(
	const Eigen::MatrixXf &X,
	const Eigen::MatrixXf &Y,
	const bool includeScaling,
	const bool includeReflections,
	Eigen::Affine3f &transformation)
{
	float scale;
	Eigen::MatrixXf R;
	Eigen::Vector3f t;

	igl::procrustes<Eigen::MatrixXf, Eigen::MatrixXf, float, Eigen::MatrixXf, Eigen::Vector3f>(
		X, Y, includeScaling, includeReflections, scale, R, t);

	transformation = Eigen::Affine3f::Identity();
	transformation.linear() = R;
	transformation.translation() = t;
	transformation.scale(scale);
	return true;
}

/**
 * get a transformation matrix form  to Y.
 * expects one 3d point per vector entry
 */
bool Procrustes::getTransformation(const std::vector<Vector3f> &X_vec, const std::vector<Vector3f> &Y_vec, Eigen::Affine3f &transformation)
{
	if (X_vec.size() != Y_vec.size())
	{
		return false;
	}

	MatrixXf X = getMatrixFromVectors(X_vec);
	MatrixXf Y = getMatrixFromVectors(Y_vec);

	return Procrustes::getTransformationFromMat(X, Y, transformation);
}

/**
 * get a transformation matrix from X to Y.
 * expects one 3d point per matrix row
 */
bool Procrustes::getTransformationFromMat(const MatrixXf &X, const MatrixXf &Y,
										  Eigen::Affine3f &transformation)
{
	if (X.rows() != Y.rows() || X.cols() != Y.cols())
		return false;

	Vector3f sourceMean = X.colwise().mean();
	Vector3f targetMean = Y.colwise().mean();

	MatrixXf X_centered = X.rowwise() - sourceMean.transpose();
	MatrixXf Y_centered = Y.rowwise() - targetMean.transpose();

	float scale = Y_centered.norm() / X_centered.norm();
	Y_centered *= scale;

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

	transformation = transform;

	return true;
}