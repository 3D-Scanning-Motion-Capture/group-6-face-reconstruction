#include "procrustes.h"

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


/**
 * get a transformation matrix form  to Y.
 * expects one 3d point per vector entry
 */
Eigen::Affine3f Procrustes::getTransformation(const std::vector<Vector3f> &X_vec, const std::vector<Vector3f> &Y_vec)
{
	assert(X_vec.size() == Y_vec.size() && "The number of source- and target-points must match.");

	MatrixXf X = getMatrixFromVectors(X_vec);
	MatrixXf Y = getMatrixFromVectors(Y_vec);

	return Procrustes::getTransformationFromMat(X, Y);
}


/**
 * get a transformation matrix from X to Y.
 * expects one 3d point per matrix row
 */
Eigen::Affine3f Procrustes::getTransformationFromMat(const MatrixXf &X, const MatrixXf &Y)
{
	assert(X.rows() == X.rows() && X.cols() == Y.cols()  && "The number of source- and target-points must match.");

	Vector3f sourceMean = X.colwise().mean();
	Vector3f targetMean = Y.colwise().mean();

	MatrixXf X_centered = X.rowwise() - sourceMean.transpose();
	MatrixXf Y_centered = Y.rowwise() - targetMean.transpose();

	float X_avg_dist = X_centered.norm();
	float Y_avg_dist = Y_centered.norm();
	float scale = Y_avg_dist / X_avg_dist;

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

	return transform;
}

// MatrixXf Procrustes::transformPoints(MatrixXf &points, const Eigen::Affine3f &transformation)
// {
// 	points = transformation * points;
// }