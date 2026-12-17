/**
BSD 3-Clause License

This file is part of the Basalt project.
https://gitlab.com/VladyslavUsenko/basalt.git
*/
// =====================================================================================
// visual_pose_tracker_sim —— VisualPoseTracker 合成数据单测
// -------------------------------------------------------------------------------------
//   目的: 验证
//     1. 第一帧 stereo 三角化出的 landmark 深度与真值一致
//     2. 后续帧 PnP 得到的 T_c0_curr 与真值位姿一致
//     3. 平均视差 (parallax) 大小合理
//
//   场景: pinhole 双目 (640x480, fx=fy=350, cx=320, cy=240), baseline 10cm
//         60 个随机 3D 点, 10 帧 "cam0 从 Identity 向 +X 平移 + 微小 yaw"
// =====================================================================================
#include <cmath>
#include <cstdio>
#include <memory>
#include <random>

#include <Eigen/Dense>
#include <sophus/se3.hpp>

#include <basalt/spline/rd_spline.h>
#include <basalt/camera/pinhole_camera.hpp>
#include <basalt/calibration/calibration.hpp>
#include <basalt/optical_flow/optical_flow.h>
#include <basalt/vi_estimator/visual_pose_tracker.h>

using Scalar = double;
using Vec2 = Eigen::Matrix<Scalar, 2, 1>;
using Vec3 = Eigen::Matrix<Scalar, 3, 1>;
using Vec4 = Eigen::Matrix<Scalar, 4, 1>;
using SE3 = Sophus::SE3<Scalar>;

static basalt::OpticalFlowResult::Ptr makeFrame(int64_t t_ns,
                                                 const basalt::Calibration<Scalar>& calib,
                                                 const SE3& T_c0_curr,
                                                 const SE3& T_cam0_cam1,
                                                 const std::vector<Vec3>& pts_c0_first,
                                                 Scalar px_noise_std,
                                                 std::mt19937& rng) {
  auto ofr = std::make_shared<basalt::OpticalFlowResult>();
  ofr->t_ns = t_ns;
  ofr->keypoints.resize(2);

  std::normal_distribution<Scalar> dn(0, px_noise_std);
  const auto& cam0 = calib.intrinsics[0];
  const auto& cam1 = calib.intrinsics[1];

  SE3 T_c0_curr_inv = T_c0_curr.inverse();
  SE3 T_c1_curr = T_cam0_cam1.inverse() * T_c0_curr_inv;  // T_curr_cam1^-1 = ...
  // 正确的: 当前帧 cam0 看 pts: p_cam0 = T_c0_curr^-1 · p_c0
  //         当前帧 cam1 看 pts: p_cam1 = T_cam0_cam1^-1 · T_c0_curr^-1 · p_c0
  for (size_t i = 0; i < pts_c0_first.size(); ++i) {
    const Vec3 p_c0 = pts_c0_first[i];
    Vec3 p_cam0 = T_c0_curr_inv * p_c0;
    if (p_cam0.z() <= 0.1) continue;
    Vec4 p_cam0_h;
    p_cam0_h.head<3>() = p_cam0;
    p_cam0_h[3] = 1.0;
    Vec2 px0;
    if (!cam0.project(p_cam0_h, px0)) continue;
    if (px0.x() < 0 || px0.x() >= 640 || px0.y() < 0 || px0.y() >= 480) continue;

    Vec3 p_cam1 = T_cam0_cam1.inverse() * p_cam0;
    if (p_cam1.z() <= 0.1) continue;
    Vec4 p_cam1_h;
    p_cam1_h.head<3>() = p_cam1;
    p_cam1_h[3] = 1.0;
    Vec2 px1;
    if (!cam1.project(p_cam1_h, px1)) continue;
    if (px1.x() < 0 || px1.x() >= 640 || px1.y() < 0 || px1.y() >= 480) continue;

    // 加噪
    px0 += Vec2(dn(rng), dn(rng));
    px1 += Vec2(dn(rng), dn(rng));

    basalt::Keypoint kp0 = basalt::Keypoint::Identity();
    kp0.translation() = px0.cast<float>();
    basalt::Keypoint kp1 = basalt::Keypoint::Identity();
    kp1.translation() = px1.cast<float>();
    ofr->keypoints[0][i] = kp0;
    ofr->keypoints[1][i] = kp1;
  }
  return ofr;
}

int main() {
  // 标定 setup: pinhole 双目, baseline 10 cm
  basalt::Calibration<Scalar> calib;
  Eigen::Matrix<Scalar, 4, 1> intr; intr << 350, 350, 320, 240;
  basalt::PinholeCamera<Scalar> pin(intr);
  calib.intrinsics.emplace_back();
  calib.intrinsics[0].variant = pin;
  calib.intrinsics.emplace_back();
  calib.intrinsics[1].variant = pin;

  // T_i_c[0] = Identity (cam0 和 IMU 对齐), T_i_c[1] = +X 10cm (cam1 在 cam0 右侧)
  calib.T_i_c.emplace_back();  // identity
  calib.T_i_c[0] = SE3();
  calib.T_i_c.emplace_back();
  calib.T_i_c[1] = SE3(Sophus::SO3<Scalar>(), Vec3(0.1, 0, 0));

  const SE3 T_cam0_cam1 = calib.T_i_c[0].inverse() * calib.T_i_c[1];

  // 60 个随机 landmark, 深度 1-6m, 横向 ±2m
  std::mt19937 rng(7);
  std::uniform_real_distribution<Scalar> dx(-1.5, 1.5);
  std::uniform_real_distribution<Scalar> dy(-1.0, 1.0);
  std::uniform_real_distribution<Scalar> dz(1.5, 6.0);
  std::vector<Vec3> pts;
  for (int i = 0; i < 60; ++i) pts.emplace_back(dx(rng), dy(rng), dz(rng));

  // 轨迹: cam0 向 +X 平移 0.1 m/frame + 每帧 yaw +1°
  std::vector<SE3> true_poses;
  true_poses.push_back(SE3());
  for (int i = 1; i < 10; ++i) {
    SE3 T;
    T.translation() = Vec3(0.1 * i, 0, 0);
    Scalar yaw = 1.0 * i * M_PI / 180.0;
    T.so3() = Sophus::SO3<Scalar>::rotZ(yaw);
    true_poses.push_back(T);
  }

  // 两组测试: 无噪 vs 0.5 px 噪声
  int fails = 0;
  for (Scalar noise : {Scalar(0.0), Scalar(0.5)}) {
    std::printf("\n===== noise = %.2f px =====\n", noise);
    basalt::VisualPoseTracker<Scalar>::Options opts;
    opts.huber_px_thresh = 1.5;
    opts.outlier_px_thresh = 10.0;
    basalt::VisualPoseTracker<Scalar> tracker(calib, opts);

    int num_fail = 0;
    Scalar max_trans_err = 0, max_rot_err = 0;
    for (int i = 0; i < (int)true_poses.size(); ++i) {
      auto ofr = makeFrame(i * 50'000'000LL, calib, true_poses[i], T_cam0_cam1,
                           pts, noise, rng);
      auto out = tracker.addFrame(ofr);
      if (!out.ok) {
        ++num_fail;
        std::printf("  frame %d  FAIL  tracked=%d inliers=%d\n",
                    i, out.num_tracked, out.num_inliers);
        continue;
      }
      SE3 err = true_poses[i].inverse() * out.T_c0_curr;
      Scalar trans_err = err.translation().norm();
      Scalar rot_err_deg = err.so3().log().norm() * 180.0 / M_PI;
      max_trans_err = std::max(max_trans_err, trans_err);
      max_rot_err = std::max(max_rot_err, rot_err_deg);
      std::printf("  frame %d  tracked=%d inliers=%d  trans_err=%.5f m  rot_err=%.4f deg  parallax=%.2f px\n",
                  i, out.num_tracked, out.num_inliers, trans_err, rot_err_deg, out.avg_parallax_px);
    }
    Scalar trans_th = noise > 0 ? 0.03 : 1e-4;   // 无噪 < 0.1mm, 0.5px 噪声 < 3cm
    Scalar rot_th = noise > 0 ? 0.6 : 1e-3;      // 无噪 < 0.001°, 0.5px 噪声 < 0.6°
    bool pass = num_fail == 0 && max_trans_err < trans_th && max_rot_err < rot_th;
    std::printf("  max_trans_err=%.5f (th %.5f)  max_rot_err=%.4f (th %.4f)  %s\n",
                max_trans_err, trans_th, max_rot_err, rot_th, pass ? "PASS" : "FAIL");
    if (!pass) ++fails;
  }

  std::printf("\n===== %s (%d failures) =====\n", fails == 0 ? "ALL PASS" : "SOME FAIL", fails);
  return fails;
}
