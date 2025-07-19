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

// template <
// 	typename DerivedA,
// 	typename DerivedR,
// 	typename DerivedT>
// void polar_dec(
// 	const Eigen::MatrixBase<DerivedA> &A,
// 	const bool includeReflections,
// 	Eigen::PlainObjectBase<DerivedR> &R,
// 	Eigen::PlainObjectBase<DerivedT> &T)
// {
// 	PlainMatrix<DerivedA> U;
// 	PlainMatrix<DerivedA> V;
// 	Eigen::Matrix<typename DerivedA::Scalar, DerivedA::RowsAtCompileTime, 1> S;
// 	return igl::polar_dec(A, includeReflections, R, T, U, S, V);
// }

// template <
// 	typename DerivedA,
// 	typename DerivedR,
// 	typename DerivedT,
// 	typename DerivedU,
// 	typename DerivedS,
// 	typename DerivedV>
// void polar_dec(
// 	const Eigen::MatrixBase<DerivedA> &A,
// 	const bool includeReflections,
// 	Eigen::PlainObjectBase<DerivedR> &R,
// 	Eigen::PlainObjectBase<DerivedT> &T,
// 	Eigen::PlainObjectBase<DerivedU> &U,
// 	Eigen::PlainObjectBase<DerivedS> &S,
// 	Eigen::PlainObjectBase<DerivedV> &V)
// {
// 	typedef typename DerivedA::Scalar Scalar;

// 	const Scalar th = std::sqrt(Eigen::NumTraits<Scalar>::dummy_precision());

// 	Eigen::SelfAdjointEigenSolver<DerivedA> eig;
// 	feclearexcept(FE_UNDERFLOW);
// 	eig.computeDirect(A.transpose() * A);
// 	if (fetestexcept(FE_UNDERFLOW) || eig.eigenvalues()(0) / eig.eigenvalues()(2) < th)
// 	{
// 		std::cout << "resorting to svd 1..." << std::endl;
// 		return polar_svd(A, includeReflections, R, T, U, S, V);
// 	}

// 	S = eig.eigenvalues().cwiseSqrt();

// 	V = eig.eigenvectors();
// 	U = A * V;
// 	R = U * S.asDiagonal().inverse() * V.transpose();
// 	T = V * S.asDiagonal() * V.transpose();

// 	S = S.reverse().eval();
// 	V = V.rowwise().reverse().eval();
// 	U = U.rowwise().reverse().eval() * S.asDiagonal().inverse();

// 	if (!includeReflections && R.determinant() < 0)
// 	{
// 		// Annoyingly the .eval() is necessary
// 		auto W = V.eval();
// 		const auto &SVT = S.asDiagonal() * V.adjoint();
// 		W.col(V.cols() - 1) *= -1.;
// 		R = U * W.transpose();
// 		T = W * SVT;
// 	}

// 	if (std::fabs(R.squaredNorm() - 3.) > th)
// 	{
// 		std::cout << "resorting to svd 2..." << std::endl;
// 		return polar_svd(A, includeReflections, R, T, U, S, V);
// 	}
// }

// template <
//   typename DerivedX,
//   typename DerivedY,
//   typename Scalar,
//   typename DerivedR,
//   typename DerivedT>
// bool Procrustes::procrustesIgl(
//     const Eigen::MatrixBase<DerivedX>& X,
//     const Eigen::MatrixBase<DerivedY>& Y,
//     const bool includeScaling,
//     const bool includeReflections,
//     Scalar& scale,
//     Eigen::PlainObjectBase<DerivedR>& R,
//     Eigen::PlainObjectBase<DerivedT>& t)
// {
//   assert (X.rows() == Y.rows() && "Same number of points");
//   assert(X.cols() == Y.cols() && "Points have same dimensions");

//   // Center data
//   const Eigen::Matrix<typename DerivedX::Scalar, Eigen::Dynamic, 1> Xmean = X.colwise().mean();
//   const Eigen::Matrix<typename DerivedY::Scalar, Eigen::Dynamic, 1> Ymean = Y.colwise().mean();
//   Eigen::Matrix<typename DerivedX::Scalar, Eigen::Dynamic, Eigen::Dynamic> XC
//       = X.rowwise() - Xmean.transpose();
//   Eigen::Matrix<typename DerivedY::Scalar, Eigen::Dynamic, Eigen::Dynamic> YC
//       = Y.rowwise() - Ymean.transpose();

//   // Rotation
//   Eigen::Matrix<typename DerivedX::Scalar, Eigen::Dynamic, Eigen::Dynamic> S = XC.transpose() * YC;
//   Eigen::Matrix<typename DerivedT::Scalar, Eigen::Dynamic, Eigen::Dynamic> T;
//   polar_dec(S, includeReflections, R, T);

//   // Scale
//   scale = 1.;
//   if (includeScaling)
//   {
//       scale = (R.transpose() * S).trace() / (XC.array() * XC.array()).sum();
//   }

//   // Translation
//   t = Ymean - scale*R.transpose()*Xmean;
// 	return true;
// }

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
	transformation.prescale(scale);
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

	std::cout << "X_centered: " << X_centered << std::endl;
	std::cout << "Y_centered: " << Y_centered << std::endl;

	float X_avg_dist = X_centered.norm();
	float Y_avg_dist = Y_centered.norm();
	float scale = Y_avg_dist / X_avg_dist;

	std::cout << "X_avg_dist: " << X_avg_dist << std::endl;
	std::cout << "Y_avg_dist: " << Y_avg_dist << std::endl;
	std::cout << "scale: " << scale << std::endl;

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

	std::cout << "rotation: " << rotation << std::endl;
	std::cout << "translation: " << translation.transpose() << std::endl;

	Eigen::Affine3f transform;
	transform.linear() = rotation;
	transform.translation() = translation;
	transform.prescale(scale);

	transformation = transform;

	return true;
}

// MatrixXf Procrustes::transformPoints(MatrixXf &points, const Eigen::Affine3f &transformation)
// {
// 	points = transformation * points;
// }