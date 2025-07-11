#include "camera_model.h"
#include <cmath>

CameraModel::CameraModel(const CameraParameters& params) : params_(params) {
    updateIntrinsicMatrix();
}

void CameraModel::updateIntrinsicMatrix() {
    K_ << params_.fx, 0, params_.cx,
          0, params_.fy, params_.cy,
          0, 0, 1;
}
