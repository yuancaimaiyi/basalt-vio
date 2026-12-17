/**
BSD 3-Clause License

This file is part of the Basalt project.
https://gitlab.com/VladyslavUsenko/basalt.git

Copyright (c) 2019, Vladyslav Usenko and Nikolaus Demmel.
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

* Neither the name of the copyright holder nor the names of its
  contributors may be used to endorse or promote products derived from
  this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
*/
// =====================================================================================
// VioInitializer —— VINS-Mono 式动态初始化 (双目简化版)
// -------------------------------------------------------------------------------------
//   目的:替掉 Basalt 原始的 "单帧 accel 对重力 + v=0" 静态初始化,
//         让系统在 **运动中启动** 时也能收敛,并一次性估准 bg / g_w / v_0。
//
//   由于 Basalt 是双目,视觉侧天然有 scale,比单目 VINS-Mono 简化很多:
//     - 省掉 scale 变量
//     - 省掉纯视觉 SfM 的 up-to-scale 对齐
//     - Phase 3 的线性方程组维度 (3N+3) 而非 (3N+4)
//
//   流程 (调用者每帧调用 addFrame):
//     Phase 1   攒 N 帧 (10 默认),缓存:
//                 - T_c0_curr  左相机相对第一帧的视觉 pose (由外部 BA / SfM 提供)
//                 - IMU 预积分 (前一帧到本帧)
//                 - 本帧 landmark 平均视差 (用于判断运动够不够)
//
//     Phase 2   Gyro bias LSQ (一次解析解)
//                 min_δbg Σ || Log( (ΔR_imu·Exp(J_bg·δbg))^-1 · R_body_vis ) ||²
//               视觉 R_body_vis = T_i_c · R_c0_ij · T_c_i
//
//     Phase 3   Gravity + 速度 LSQ (双目线性)
//                 对每相邻帧 i,i+1:
//                   p_j - p_i = v_i·dt + 0.5·g·dt² + R_wi · Δp_imu(bg修正)
//                 未知: v_0..v_{N-1}, g_w     共 3N+3 维
//                 Ax = b 一步解
//
//     Phase 4   |g|=9.81 约束下切平面 refinement (2 自由度,迭代 3-5 次)
//
//     Phase 5   产出 Result:
//                 { T_w_i_0, v_w_0, bg, ba=0, g_w, 每帧 T_w_i / v_w }
//
//   数值约束 (针对 XR2 Gen1 + 640×480 双目 target):
//     - Scalar = float32 (和 Basalt 主流程一致)
//     - 全程使用 Eigen HouseholderQR / LDLT,避免 BDCSVD 这类重 solver
//     - 预算 < 50 ms (10 帧攒完后一次性求解)
//
//   与 Basalt 主流程解耦:本模块只依赖 Calibration + IntegratedImuMeasurement。
//   可单独编译 + 合成数据单测 (见 test/test_vio_initializer.cpp)。
// =====================================================================================
#pragma once

#include <cstdint>
#include <deque>
#include <memory>
#include <vector>

#include <Eigen/Dense>
#include <sophus/se3.hpp>

#include <basalt/imu/preintegration.h>
#include <basalt/calibration/calibration.hpp>

namespace basalt {

struct VioInitializerOptions {
  // 攒帧
  int min_frames = 10;              // 够这么多帧且满足运动条件 -> 尝试求解
  int max_frames = 20;              // 超过还没收敛 -> FAILED_NO_CONVERGE

  // 运动充分性判据
  float min_avg_parallax_px = 12.f; // 平均光流视差阈值
  float min_translation_m = 0.08f;  // 视觉累积平移阈值 (米)

  // 重力校验
  float gravity_norm = 9.81f;
  float gravity_tol = 0.5f;         // ||g| - 9.81| 容差

  // Refinement
  int gravity_refine_iters = 4;
};

template <class Scalar_>
class VioInitializer {
 public:
  using Scalar = Scalar_;
  using Vec2 = Eigen::Matrix<Scalar, 2, 1>;
  using Vec3 = Eigen::Matrix<Scalar, 3, 1>;
  using VecX = Eigen::Matrix<Scalar, Eigen::Dynamic, 1>;
  using Mat3 = Eigen::Matrix<Scalar, 3, 3>;
  using MatX = Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>;
  using SE3 = Sophus::SE3<Scalar>;
  using SO3 = Sophus::SO3<Scalar>;
  using Imu = IntegratedImuMeasurement<Scalar>;

  enum class Status {
    NEED_MORE_FRAMES,     // 还没攒够 min_frames,继续喂
    SUCCESS,              // 成功
    FAILED_TOO_STATIC,    // 攒够了但视差/平移不够 -> 回退静态初始化
    FAILED_NO_CONVERGE,   // 超过 max_frames 还没求解成功
    FAILED_BAD_GRAVITY,   // 估出的 |g| 偏离 9.81 过大
    FAILED_BAD_BG,        // Gyro bias 估计异常 (|bg| 过大)
    FAILED_LSQ_SINGULAR,  // 线性方程组奇异
  };

  struct Result {
    int64_t t_ns_0 = 0;              // 第一帧时间戳 (作为 world 原点)
    SE3 T_w_i_0;                     // 第一帧 IMU 在 world (重力对齐,yaw 任意=0)
    Vec3 v_w_0 = Vec3::Zero();       // 第一帧速度 (world)
    Vec3 bg = Vec3::Zero();          // gyro bias
    Vec3 ba = Vec3::Zero();          // acc bias (本模块不估,留给主 BA)
    Vec3 g_w = Vec3::Zero();         // world 系重力向量

    // 每帧(含第一帧)在 world 系下的 IMU pose 和速度
    std::vector<int64_t> frame_ts;
    std::vector<SE3> T_w_i;
    std::vector<Vec3> v_w;
  };

  VioInitializer(const Calibration<Scalar>& calib, const VioInitializerOptions& opts);

  /// 添加一帧观测. 调用者必须保证:
  ///   - 第一帧的 T_c0_curr == Identity (以第一帧左相机坐标系为视觉参考系)
  ///   - imu_meas 是 *前一帧时间戳 -> 本帧时间戳* 的预积分;第一帧传 nullptr
  ///   - avg_parallax_px 是本帧相对前一帧的平均光流视差;第一帧传 0
  ///
  /// @return 当前状态.收到 SUCCESS 后可通过 getResult() 取结果.
  Status addFrame(int64_t t_ns,
                  const SE3& T_c0_curr,
                  float avg_parallax_px,
                  std::shared_ptr<Imu> imu_meas);

  Status getStatus() const { return status_; }
  bool hasResult() const { return status_ == Status::SUCCESS; }
  const Result& getResult() const { return result_; }

  /// 清空内部缓存,回到 NEED_MORE_FRAMES.
  void reset();

  // ---- 以下为可测试的内部步骤,作为 public 方便单测,正常使用不要直接调用 ----

  /// Phase 2: 解 gyro bias. 失败返回 false.
  bool solveGyroBias(Vec3& bg_out) const;

  /// Phase 3: 用 bg 修正后的 IMU 预积分 + 视觉 pose,线性求解 (v_i, g_w).
  bool solveGravityAndVel(const Vec3& bg, Vec3& g_out, std::vector<Vec3>& v_out) const;

  /// Phase 4: 在 |g|=norm 约束下切平面细化 g,并同步更新 v.
  bool refineGravity(const Vec3& bg, Vec3& g, std::vector<Vec3>& v) const;

 private:
  struct FrameBuf {
    int64_t t_ns = 0;
    SE3 T_c0_curr;                    // 本帧左相机在"第一帧左相机"系下的 pose
    float avg_parallax_px = 0.f;
    std::shared_ptr<Imu> imu_meas;    // 前一帧 -> 本帧
  };

  /// 用 δbg 修正 IMU 预积分的 ΔR / Δv / Δp (一阶近似).
  /// 不修改 imu_meas 本身,只给出修正后的 delta.
  void applyBgCorrection(const Imu& m, const Vec3& dbg, SO3& dR, Vec3& dv, Vec3& dp) const;

  /// 检查 min_frames + 视差 + 平移 三个条件.
  bool motionSufficient() const;

  /// 把结果填进 result_ (world 系对齐到重力,第一帧 yaw=0).
  bool composeResult(const Vec3& bg, const Vec3& g_w, const std::vector<Vec3>& v_per_frame);

  const Calibration<Scalar>& calib_;
  VioInitializerOptions opts_;

  // T_imu_cam0 (左相机),预存便于 Phase 2 旋转对齐
  SE3 T_i_c_;
  SE3 T_c_i_;

  std::deque<FrameBuf> frames_;
  Status status_ = Status::NEED_MORE_FRAMES;
  Result result_;
};

// 显式实例化在 .cpp 中: float / double
extern template class VioInitializer<float>;
extern template class VioInitializer<double>;

}  // namespace basalt
