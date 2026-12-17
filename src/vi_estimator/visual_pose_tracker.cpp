/**
BSD 3-Clause License

This file is part of the Basalt project.
https://gitlab.com/VladyslavUsenko/basalt.git

Copyright (c) 2019, Vladyslav Usenko and Nikolaus Demmel.
All rights reserved.
*/
// =====================================================================================
// VisualPoseTracker 实现 —— 见 visual_pose_tracker.h 顶部的算法说明
// -------------------------------------------------------------------------------------
//   核心点:
//     - stereo 三角化走 Basalt 现成的 BundleAdjustmentBase::triangulate
//     - PnP 的残差是 reprojection error (像素), Jacobian 来自 GenericCamera::project
//     - Huber loss + 迭代即可, 不上 RANSAC (opt flow 入口已带 epipolar 过滤)
// =====================================================================================
#include <basalt/vi_estimator/visual_pose_tracker.h>

#include <algorithm>
#include <cmath>

#include <basalt/vi_estimator/ba_base.h>

namespace basalt {

template <class Scalar>
VisualPoseTracker<Scalar>::VisualPoseTracker(const Calibration<Scalar>& calib, const Options& opts)
    : calib_(calib), opts_(opts) {
  BASALT_ASSERT(calib_.T_i_c.size() > static_cast<size_t>(opts_.cam1_idx));
  // T_cam0_cam1 = T_cam0_imu · T_imu_cam1 = T_i_c[0]^-1 · T_i_c[1]
  T_cam0_cam1_ = calib_.T_i_c[opts_.cam0_idx].template cast<Scalar>().inverse() *
                 calib_.T_i_c[opts_.cam1_idx].template cast<Scalar>();
}

template <class Scalar>
void VisualPoseTracker<Scalar>::reset() {
  landmarks_c0_.clear();
  T_c0_prev_ = SE3();
  first_ = true;
}

template <class Scalar>
typename VisualPoseTracker<Scalar>::FrameOutput
VisualPoseTracker<Scalar>::addFrame(const OpticalFlowResult::Ptr& ofr) {
  FrameOutput out;
  if (!ofr) return out;
  if (ofr->keypoints.size() <= static_cast<size_t>(opts_.cam1_idx)) return out;

  const auto& kps_cam0 = ofr->keypoints[opts_.cam0_idx];
  const auto& kps_cam1 = ofr->keypoints[opts_.cam1_idx];
  const auto& cam0 = calib_.intrinsics[opts_.cam0_idx];
  const auto& cam1 = calib_.intrinsics[opts_.cam1_idx];

  if (first_) {
    // Phase: stereo 三角化初始 map
    landmarks_c0_.clear();
    for (const auto& [id, kp0] : kps_cam0) {
      auto it1 = kps_cam1.find(id);
      if (it1 == kps_cam1.end()) continue;

      const Vec2 px0 = kp0.translation().template cast<Scalar>();
      const Vec2 px1 = it1->second.translation().template cast<Scalar>();

      Vec4 f0_h, f1_h;
      if (!cam0.unproject(px0, f0_h)) continue;
      if (!cam1.unproject(px1, f1_h)) continue;

      Vec3 f0 = f0_h.template head<3>().normalized();
      Vec3 f1 = f1_h.template head<3>().normalized();

      // 用 Basalt 的 ba_base 三角化: 输入 bearing + T_0_1, 返回 [dir, inv_depth]
      Eigen::Matrix<Scalar, 4, 1> p_h =
          BundleAdjustmentBase<Scalar>::template triangulate<Vec3>(f0, f1, T_cam0_cam1_);

      // 转为 3D 点: p = dir / inv_depth
      if (!std::isfinite(p_h[3]) || std::abs(p_h[3]) < Scalar(1e-6)) continue;
      Vec3 p_c0 = p_h.template head<3>() / p_h[3];
      Scalar depth = p_c0.norm();
      if (depth < opts_.min_depth || depth > opts_.max_depth) continue;

      // Cheirality check: 点必须在两个相机前方
      if (p_c0.z() <= Scalar(0)) continue;
      Vec3 p_c1 = T_cam0_cam1_.inverse() * p_c0;
      if (p_c1.z() <= Scalar(0)) continue;

      LandmarkEntry lm;
      lm.p_c0 = p_c0;
      lm.px_cam0_prev = px0;
      lm.seen_this_frame = true;
      landmarks_c0_.emplace(id, lm);
    }

    if (static_cast<int>(landmarks_c0_.size()) < opts_.min_stereo_landmarks) {
      landmarks_c0_.clear();
      return out;
    }

    first_ = false;
    out.ok = true;
    out.T_c0_curr = SE3();  // Identity
    out.num_tracked = static_cast<int>(landmarks_c0_.size());
    out.num_inliers = out.num_tracked;
    out.avg_parallax_px = Scalar(0);
    return out;
  }

  // Phase: PnP 对后续帧
  std::vector<Vec2> px_obs;
  std::vector<Vec3> p_c0_vec;
  std::vector<KeypointId> ids;
  std::vector<Scalar> parallax_vec;
  px_obs.reserve(kps_cam0.size());
  p_c0_vec.reserve(kps_cam0.size());
  ids.reserve(kps_cam0.size());

  // 标记未见
  for (auto& [_, lm] : landmarks_c0_) lm.seen_this_frame = false;

  for (const auto& [id, kp0] : kps_cam0) {
    auto it = landmarks_c0_.find(id);
    if (it == landmarks_c0_.end()) continue;
    const Vec2 px = kp0.translation().template cast<Scalar>();
    px_obs.push_back(px);
    p_c0_vec.push_back(it->second.p_c0);
    ids.push_back(id);
    // 视差: 用 cam0 像素差 (更稳的做法是和投影比, 但这里只需粗略判据)
    parallax_vec.push_back((px - it->second.px_cam0_prev).norm());
    it->second.seen_this_frame = true;
  }

  out.num_tracked = static_cast<int>(px_obs.size());
  if (out.num_tracked < opts_.min_pnp_landmarks) {
    out.ok = false;
    return out;
  }

  SE3 T_c0_curr = T_c0_prev_;   // warm start from previous
  int inliers = 0;
  bool ok = solvePnP(px_obs, p_c0_vec, T_c0_curr, inliers);
  if (!ok || inliers < opts_.min_pnp_landmarks) {
    out.ok = false;
    out.num_inliers = inliers;
    return out;
  }

  // 算视差 (只对 inlier 平均)
  Scalar sum_par = 0;
  int cnt = 0;
  for (Scalar p : parallax_vec) {
    sum_par += p;
    ++cnt;
  }
  if (cnt > 0) out.avg_parallax_px = sum_par / Scalar(cnt);

  // 更新 landmark 上一帧像素, 删掉这帧没看到的
  for (size_t i = 0; i < ids.size(); ++i) {
    auto it = landmarks_c0_.find(ids[i]);
    if (it != landmarks_c0_.end()) it->second.px_cam0_prev = px_obs[i];
  }
  // 清理长期未见
  for (auto it = landmarks_c0_.begin(); it != landmarks_c0_.end();) {
    if (!it->second.seen_this_frame) it = landmarks_c0_.erase(it);
    else ++it;
  }

  out.ok = true;
  out.T_c0_curr = T_c0_curr;
  out.num_inliers = inliers;
  T_c0_prev_ = T_c0_curr;
  return out;
}

// -----------------------------------------------------------------------------
// Gauss-Newton PnP:
//   残差 r_i = project(T_c0_curr^-1 · p_c0_i) - px_obs_i    (2-vec per landmark)
//   更新量 T_new = T · Exp(δ) 其中 δ = [ω; υ] (6-dim, 左扰动)
//
//   project 的 Jacobian 来自 GenericCamera::project (d_proj_d_p3d).
// -----------------------------------------------------------------------------
template <class Scalar>
bool VisualPoseTracker<Scalar>::solvePnP(const std::vector<Vec2>& px_obs,
                                          const std::vector<Vec3>& p_c0,
                                          SE3& T_out, int& inliers) const {
  const auto& cam = calib_.intrinsics[opts_.cam0_idx];

  // 初值: identity (若不是远场基本能收敛;后续帧可以用上帧的 pose 作初值,
  // 这里保持简单).
  SE3 T = T_out;  // 允许外部传入warm-start
  const int N = static_cast<int>(px_obs.size());

  for (int it = 0; it < opts_.pnp_max_iters; ++it) {
    Eigen::Matrix<Scalar, 6, 6> H = Eigen::Matrix<Scalar, 6, 6>::Zero();
    Eigen::Matrix<Scalar, 6, 1> b = Eigen::Matrix<Scalar, 6, 1>::Zero();
    Scalar sum_sq_res = 0;
    int n_valid = 0;

    SE3 T_inv = T.inverse();
    for (int i = 0; i < N; ++i) {
      Vec3 p_cam = T_inv * p_c0[i];
      if (p_cam.z() <= Scalar(1e-3)) continue;  // cheirality

      // project with Jacobian w.r.t. p_cam (2x3)
      Vec4 p_cam_h;
      p_cam_h.template head<3>() = p_cam;
      p_cam_h[3] = Scalar(1);
      Vec2 px_proj;
      Eigen::Matrix<Scalar, 2, 4> d_proj_d_p3d_h;
      if (!cam.project(p_cam_h, px_proj, &d_proj_d_p3d_h)) continue;
      Eigen::Matrix<Scalar, 2, 3> d_proj_d_p3d = d_proj_d_p3d_h.template leftCols<3>();

      // 残差
      Vec2 r = px_proj - px_obs[i];
      Scalar r_norm = r.norm();
      if (r_norm > opts_.outlier_px_thresh) continue;

      // Huber 权重
      Scalar w = Scalar(1);
      if (r_norm > opts_.huber_px_thresh) {
        w = opts_.huber_px_thresh / r_norm;
      }

      // d p_cam / d δ   其中 T_new = T · Exp(δ),
      //   Sophus se3 顺序: δ = [υ(trans 3); ω(rot 3)]
      //   T_new^-1 · p_c0 = Exp(-δ) · T^-1 · p_c0 = Exp(-δ) · p_cam
      //   一阶展开: Exp(-δ)·p ≈ p - υ + [p]_× · ω
      //   所以 d p_cam / d υ = -I, d p_cam / d ω = [p_cam]_× = hat(p_cam)
      Eigen::Matrix<Scalar, 3, 6> dpcam_dxi;
      dpcam_dxi.template leftCols<3>() = -Mat3::Identity();
      dpcam_dxi.template rightCols<3>() = Sophus::SO3<Scalar>::hat(p_cam);

      Eigen::Matrix<Scalar, 2, 6> J = d_proj_d_p3d * dpcam_dxi;

      H.noalias() += w * J.transpose() * J;
      b.noalias() += w * J.transpose() * r;
      sum_sq_res += w * r.squaredNorm();
      ++n_valid;
    }

    if (n_valid < opts_.min_pnp_landmarks) return false;

    // LM damping (轻, 主要为了数值稳定)
    H.diagonal() += Eigen::Matrix<Scalar, 6, 1>::Constant(Scalar(1e-6));

    Eigen::LDLT<Eigen::Matrix<Scalar, 6, 6>> ldlt(H);
    if (ldlt.info() != Eigen::Success) return false;

    Eigen::Matrix<Scalar, 6, 1> dxi = -ldlt.solve(b);
    if (!dxi.allFinite()) return false;

    T = T * SE3::exp(dxi);

    if (dxi.norm() < opts_.pnp_step_tol) break;
  }

  // 最终统计 inlier
  inliers = 0;
  SE3 T_inv = T.inverse();
  for (int i = 0; i < N; ++i) {
    Vec3 p_cam = T_inv * p_c0[i];
    if (p_cam.z() <= Scalar(1e-3)) continue;
    Vec4 p_cam_h;
    p_cam_h.template head<3>() = p_cam;
    p_cam_h[3] = Scalar(1);
    Vec2 px_proj;
    if (!cam.project(p_cam_h, px_proj)) continue;
    if ((px_proj - px_obs[i]).norm() < opts_.outlier_px_thresh) ++inliers;
  }
  T_out = T;
  return true;
}

template class VisualPoseTracker<float>;
template class VisualPoseTracker<double>;

}  // namespace basalt
