#pragma once

#include <ceres/ceres.h>
#include <ceres/rotation.h>   // <-- Required for AngleAxisRotatePoint
#include <Eigen/Core>

using Vector3f = Eigen::Vector3f;

// Utility to fill T[3] from Eigen::Vector3f
template <typename T>
void fillVector(const Vector3f& vec, T* out) {
    out[0] = T(vec[0]);
    out[1] = T(vec[1]);
    out[2] = T(vec[2]);
}

// PoseIncrement class
template <typename T>
class PoseIncrement {
public:
    PoseIncrement(T* data) : m_data(data) {}

    void apply(const T* point, T* transformed) const {
        const T* rotation = m_data;
        const T* translation = m_data + 3;

        T temp[3];
        ceres::AngleAxisRotatePoint(rotation, point, temp);

        transformed[0] = temp[0] + translation[0];
        transformed[1] = temp[1] + translation[1];
        transformed[2] = temp[2] + translation[2];
    }

private:
    T* m_data;
};

// --- Point-to-Point ---
class PointToPointConstraint {
public:
    PointToPointConstraint(const Vector3f& sourcePoint, const Vector3f& targetPoint, float weight);
    
    template <typename T>
    bool operator()(const T* const pose, T* residuals) const;

    static ceres::CostFunction* create(const Vector3f& sourcePoint, const Vector3f& targetPoint, float weight);

protected:
    const Vector3f m_sourcePoint;
    const Vector3f m_targetPoint;
    const float m_weight;
};

template <typename T>
bool PointToPointConstraint::operator()(const T* const pose, T* residuals) const {
    T source[3], transformed[3];
    fillVector(m_sourcePoint, source);
    PoseIncrement<T>(const_cast<T*>(pose)).apply(source, transformed);

    residuals[0] = T(m_weight) * (transformed[0] - T(m_targetPoint[0]));
    residuals[1] = T(m_weight) * (transformed[1] - T(m_targetPoint[1]));
    residuals[2] = T(m_weight) * (transformed[2] - T(m_targetPoint[2]));

    return true;
}

// --- Point-to-Plane ---
class PointToPlaneConstraint {
public:
    PointToPlaneConstraint(const Vector3f& sourcePoint, const Vector3f& targetPoint, const Vector3f& targetNormal, float weight);

    template <typename T>
    bool operator()(const T* const pose, T* residuals) const;

    static ceres::CostFunction* create(const Vector3f& sourcePoint, const Vector3f& targetPoint, const Vector3f& targetNormal, float weight);

protected:
    const Vector3f m_sourcePoint;
    const Vector3f m_targetPoint;
    const Vector3f m_targetNormal;
    const float m_weight;
};

template <typename T>
bool PointToPlaneConstraint::operator()(const T* const pose, T* residuals) const {
    T source[3], transformed[3];
    fillVector(m_sourcePoint, source);
    PoseIncrement<T>(const_cast<T*>(pose)).apply(source, transformed);

    T normal[3];
    fillVector(m_targetNormal, normal);

    residuals[0] = T(m_weight) * (
        (transformed[0] - T(m_targetPoint[0])) * normal[0] +
        (transformed[1] - T(m_targetPoint[1])) * normal[1] +
        (transformed[2] - T(m_targetPoint[2])) * normal[2]);

    return true;
}

// --- Identity Prior (elementwise) ---
class ResidualPriorIdentity {
public:
    ResidualPriorIdentity(float sigma);
    
    template <typename T>
    bool operator()(const T* const param, T* residual) const {
        residual[0] = param[0] / T(m_sigma);
        return true;
    }

    static ceres::CostFunction* create(float sigma);

protected:
    const float m_sigma;
};

// --- Expression Prior (elementwise) ---
class ResidualPriorExpression {
public:
    ResidualPriorExpression(float sigma);
    
    template <typename T>
    bool operator()(const T* const param, T* residual) const {
        residual[0] = param[0] / T(m_sigma);
        return true;
    }

    static ceres::CostFunction* create(float sigma);

protected:
    const float m_sigma;
};
