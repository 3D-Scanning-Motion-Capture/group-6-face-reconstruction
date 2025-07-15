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

template <
	typename DerivedX,
	typename DerivedY,
	typename Scalar,
	typename DerivedR,
	typename DerivedT>
bool Procrustes::procrustesIgl(
	const Eigen::MatrixBase<DerivedX> &X,
	const Eigen::MatrixBase<DerivedY> &Y,
	const bool includeScaling,
	const bool includeReflections,
	Scalar &scale,
	Eigen::PlainObjectBase<DerivedR> &R,
	Eigen::PlainObjectBase<DerivedT> &t)
{
	assert(X.rows() == Y.rows() && "Same number of points");
	assert(X.cols() == Y.cols() && "Points have same dimensions");

	// Center data
	const Eigen::Matrix<typename DerivedX::Scalar, Eigen::Dynamic, 1> Xmean = X.colwise().mean();
	const Eigen::Matrix<typename DerivedY::Scalar, Eigen::Dynamic, 1> Ymean = Y.colwise().mean();
	Eigen::Matrix<typename DerivedX::Scalar, Eigen::Dynamic, Eigen::Dynamic> XC = X.rowwise() - Xmean.transpose();
	Eigen::Matrix<typename DerivedY::Scalar, Eigen::Dynamic, Eigen::Dynamic> YC = Y.rowwise() - Ymean.transpose();

	// Rotation
	Eigen::Matrix<typename DerivedX::Scalar, Eigen::Dynamic, Eigen::Dynamic> S = XC.transpose() * YC;
	Eigen::Matrix<typename DerivedT::Scalar, Eigen::Dynamic, Eigen::Dynamic> T;
	polar_dec(S, includeReflections, R, T);

	// Scale
	scale = 1.;
	if (includeScaling)
	{
		scale = (R.transpose() * S).trace() / (XC.array() * XC.array()).sum();
	}

	// Translation
	t = Ymean - scale * R.transpose() * Xmean;
	return true;
}

template <
	typename DerivedX,
	typename DerivedY,
	typename Scalar,
	typename DerivedR,
	typename DerivedT>
bool Procrustes::procrustesIgl(
	const Eigen::MatrixBase<DerivedX> &X,
	const Eigen::MatrixBase<DerivedY> &Y,
	const bool includeScaling,
	const bool includeReflections,
	Eigen::Affine3f &transformation)
{
	Scalar &scale,
	Eigen::PlainObjectBase<DerivedR> &R;
	Eigen::PlainObjectBase<DerivedT> &t;

	if (!procrustesIgl(X, Y, includeScaling, includeReflections, scale, R, t))
	{
		std::cerr << "Error in procrustesIgl" << std::endl;
		return false;
	}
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
	std::cout << "vector procrustes" << std::endl;
	// assert(X_vec.size() == Y_vec.size() && "The number of source- and target-points must match.");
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
	std::cout << "matrix procrustes" << std::endl;
	// assert(X.rows() == X.rows() && X.cols() == Y.cols()  && "The number of source- and target-points must match.");
	if (X.rows() != Y.rows() || X.cols() != Y.cols())
	{
		return false;
	}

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

	transformation = transform;

	return true;
}

// MatrixXf Procrustes::transformPoints(MatrixXf &points, const Eigen::Affine3f &transformation)
// {
// 	points = transformation * points;
// }