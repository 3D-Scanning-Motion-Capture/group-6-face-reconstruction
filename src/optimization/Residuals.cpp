#include "Residuals.h"

// --- PointToPointConstraint ---
PointToPointConstraint::PointToPointConstraint(const Vector3f& sourcePoint, const Vector3f& targetPoint, float weight)
    : m_sourcePoint(sourcePoint), m_targetPoint(targetPoint), m_weight(weight) {}

ceres::CostFunction* PointToPointConstraint::create(const Vector3f& sourcePoint, const Vector3f& targetPoint, float weight) {
    return new ceres::AutoDiffCostFunction<PointToPointConstraint, 3, 6>(
        new PointToPointConstraint(sourcePoint, targetPoint, weight));
}

// --- PointToPlaneConstraint ---
PointToPlaneConstraint::PointToPlaneConstraint(const Vector3f& sourcePoint, const Vector3f& targetPoint,
                                               const Vector3f& targetNormal, float weight)
    : m_sourcePoint(sourcePoint), m_targetPoint(targetPoint), m_targetNormal(targetNormal), m_weight(weight) {}

ceres::CostFunction* PointToPlaneConstraint::create(const Vector3f& sourcePoint, const Vector3f& targetPoint,
                                                    const Vector3f& targetNormal, float weight) {
    return new ceres::AutoDiffCostFunction<PointToPlaneConstraint, 1, 6>(
        new PointToPlaneConstraint(sourcePoint, targetPoint, targetNormal, weight));
}

// --- ResidualPriorIdentity ---
ResidualPriorIdentity::ResidualPriorIdentity(float sigma)
    : m_sigma(sigma) {}

ceres::CostFunction* ResidualPriorIdentity::create(float sigma) {
    return new ceres::AutoDiffCostFunction<ResidualPriorIdentity, 1, 1>(
        new ResidualPriorIdentity(sigma));
}

// --- ResidualPriorExpression ---
ResidualPriorExpression::ResidualPriorExpression(float sigma)
    : m_sigma(sigma) {}

ceres::CostFunction* ResidualPriorExpression::create(float sigma) {
    return new ceres::AutoDiffCostFunction<ResidualPriorExpression, 1, 1>(
        new ResidualPriorExpression(sigma));
}
