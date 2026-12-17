/**
BSD 3-Clause License

This file is part of the Basalt project.
https://gitlab.com/VladyslavUsenko/basalt.git

Copyright (c) 2019, Vladyslav Usenko and Nikolaus Demmel.
All rights reserved.
*/
// =====================================================================================
// VisualPoseTracker —— 轻量视觉 pose 前端 (为 VioInitializer 提供 T_c0_curr)
// -------------------------------------------------------------------------------------
//   目的: Basalt 在 BA 启动前 frame_state 的 pose 都是 IMU 积分来的, 若直接喂
//         VioInitializer 会循环依赖 (估到的 bg 恒 0). 这里提供一个
//         **完全不依赖 IMU** 的视觉 pose 估计, 作为 VINS 式初始化的 "视觉半边".
//
//   算法:
//     - 第一帧: 利用 Basalt 已知的 T_cam0_cam1 对 stereo 共视点做三角化,
//              在 cam0 第一帧坐标系里建立 landmark map (倒数距离形式).
//              T_c0_curr = Identity.
//     - 后续帧: 对当前 cam0 帧里仍可见的 landmark 做 3D-2D 迭代 PnP
//              (Gauss-Newton + Huber loss, ~6-8 iters 收敛),
//              得到 T_c0_curr.
//     - 平均视差: 当前帧 landmark 投影 vs 上一帧像素, 用于判断运动充分性.
//
//   为什么不上 opengv P3P RANSAC:
//     - Basalt 的光流本身带 epipolar 外点过滤, 入口数据已经相对干净
//     - Huber loss + 多迭代能吸收剩余噪声
//     - 保持头文件轻量, 编译快
//     如实际 EuRoC 数据需要 RANSAC, 后续可扩展 (opengv 已链接).
//
//   数值精度: 迭代 PnP 用 double; 外层返回 Scalar (= float for Basalt 主流程).
// =====================================================================================
#pragma once

#include <cstdint>
#include <memory>
#include <unordered_map>
#include <vector>

#include <Eigen/Dense>
#include <sophus/se3.hpp>

#include <basalt/calibration/calibration.hpp>
#include <basalt/optical_flow/optical_flow.h>

namespace basalt {

template <class Scalar_>
class VisualPoseTracker {
 public:
  using Scalar = Scalar_;
  using Vec2 = Eigen::Matrix<Scalar, 2, 1>;
  using Vec3 = Eigen::Matrix<Scalar, 3, 1>;
  using Vec4 = Eigen::Matrix<Scalar, 4, 1>;
  using Mat3 = Eigen::Matrix<Scalar, 3, 3>;
  using SE3 = Sophus::SE3<Scalar>;

  struct Options {
    int min_stereo_landmarks = 20;      // 第一帧 stereo 三角化出的 landmark 最低数
    int min_pnp_landmarks = 15;         // 后续帧 PnP 可用 landmark 最低数
    Scalar max_depth = Scalar(50);      // 远景剔除 (鱼眼边缘畸变大)
    Scalar min_depth = Scalar(0.1);     // 近景剔除 (三角化不稳)
    Scalar huber_px_thresh = Scalar(2); // PnP 残差 Huber 阈值 (像素)
    Scalar outlier_px_thresh = Scalar(8); // 完全扔掉的残差阈值
    int pnp_max_iters = 10;
    Scalar pnp_step_tol = Scalar(1e-5); // 步长 < 这个就收敛
    int cam0_idx = 0;                   // 哪一个相机做 c0 参考
    int cam1_idx = 1;
  };

  struct FrameOutput {
    bool ok = false;
    SE3 T_c0_curr;           // 当前左相机 pose, 第一帧 = Identity
    Scalar avg_parallax_px = Scalar(0);
    int num_tracked = 0;     // 参与 PnP 的 landmark 数
    int num_inliers = 0;     // 残差 < outlier_thresh 的
  };

  VisualPoseTracker(const Calibration<Scalar>& calib, const Options& opts = Options());

  /// 第一帧调用: stereo 三角化初始化.  后续帧: PnP 估 T_c0_curr.
  /// 失败 (landmark 不足或 PnP 发散) 则 ok = false.
  FrameOutput addFrame(const OpticalFlowResult::Ptr& ofr);

  void reset();
  bool initialized() const { return !landmarks_c0_.empty(); }
  size_t numActiveLandmarks() const { return landmarks_c0_.size(); }

 private:
  struct LandmarkEntry {
    Vec3 p_c0;                   // c0 系 3D 位置
    Vec2 px_cam0_prev{Vec2::Zero()}; // 上一帧在 cam0 上的像素, 用于视差
    bool seen_this_frame = false;
  };

  /// 用 sophus Gauss-Newton 求 T_c0_curr.
  /// obs: (px, bearing_c0_landmark) 对.  返回是否收敛.
  bool solvePnP(const std::vector<Vec2>& px_obs,
                const std::vector<Vec3>& p_c0,
                SE3& T_out, int& inliers) const;

  const Calibration<Scalar>& calib_;
  Options opts_;
  SE3 T_cam0_cam1_;

  std::unordered_map<KeypointId, LandmarkEntry> landmarks_c0_;
  SE3 T_c0_prev_;           // 上一帧 pose, PnP warm start
  bool first_ = true;
};

extern template class VisualPoseTracker<float>;
extern template class VisualPoseTracker<double>;

}  // namespace basalt
