/**
BSD 3-Clause License

This file is part of the Basalt project.
https://gitlab.com/VladyslavUsenko/basalt.git

Copyright (c) 2019, Vladyslav Usenko and Nikolaus Demmel.
All rights reserved.
*/
// =====================================================================================
// VioInitializer 实现 —— 见 vio_initializer.h 顶部的流程说明
// -------------------------------------------------------------------------------------
// 关键数学参考 VINS-Mono/InitialAlignment:
//   - Gyro bias:    IMU 预积分旋转 Jacobian 一次 LSQ
//   - 重力+速度:    双目 scale 已知,直接线性方程 Ax=b
//   - 重力细化:     |g|=9.81 球面约束下切平面迭代 (Qin & Shen 2018, Sec. V-C)
// =====================================================================================
#include <basalt/vi_estimator/vio_initializer.h>

#include <algorithm>
#include <iostream>

namespace basalt {

template <class Scalar>
VioInitializer<Scalar>::VioInitializer(const Calibration<Scalar>& calib,
                                        const VioInitializerOptions& opts)
    : calib_(calib), opts_(opts) {
  // 用左相机 (cam0) 作为视觉参考系
  BASALT_ASSERT(!calib_.T_i_c.empty());
  T_i_c_ = calib_.T_i_c[0].template cast<Scalar>();
  T_c_i_ = T_i_c_.inverse();
}

template <class Scalar>
void VioInitializer<Scalar>::reset() {
  frames_.clear();
  status_ = Status::NEED_MORE_FRAMES;
  result_ = Result();
}

template <class Scalar>
typename VioInitializer<Scalar>::Status VioInitializer<Scalar>::addFrame(
    int64_t t_ns, const SE3& T_c0_curr, float avg_parallax_px,
    std::shared_ptr<Imu> imu_meas) {
  if (status_ == Status::SUCCESS) return status_;

  FrameBuf fb;
  fb.t_ns = t_ns;
  fb.T_c0_curr = T_c0_curr;
  fb.avg_parallax_px = avg_parallax_px;
  fb.imu_meas = imu_meas;
  frames_.push_back(std::move(fb));

  // 第一帧只是攒,不求解
  if (frames_.size() < static_cast<size_t>(opts_.min_frames)) {
    status_ = Status::NEED_MORE_FRAMES;
    return status_;
  }

  // 运动充分性
  if (!motionSufficient()) {
    if (frames_.size() >= static_cast<size_t>(opts_.max_frames)) {
      status_ = Status::FAILED_TOO_STATIC;
    } else {
      status_ = Status::NEED_MORE_FRAMES;
    }
    return status_;
  }

  // Phase 2: gyro bias
  Vec3 bg;
  if (!solveGyroBias(bg)) {
    if (frames_.size() >= static_cast<size_t>(opts_.max_frames)) {
      status_ = Status::FAILED_NO_CONVERGE;
    } else {
      status_ = Status::NEED_MORE_FRAMES;
    }
    return status_;
  }
  // bg sanity: |bg| < 1 rad/s 是极宽的工业级上限 (正常 bg < 0.05)
  if (bg.norm() > Scalar(1.0)) {
    status_ = Status::FAILED_BAD_BG;
    return status_;
  }

  // Phase 3: gravity + velocities
  Vec3 g_w;
  std::vector<Vec3> v_per_frame;
  if (!solveGravityAndVel(bg, g_w, v_per_frame)) {
    if (frames_.size() >= static_cast<size_t>(opts_.max_frames)) {
      status_ = Status::FAILED_LSQ_SINGULAR;
    } else {
      status_ = Status::NEED_MORE_FRAMES;
    }
    return status_;
  }

  // Phase 4: refine gravity on |g|=norm sphere
  if (!refineGravity(bg, g_w, v_per_frame)) {
    status_ = Status::FAILED_BAD_GRAVITY;
    return status_;
  }
  if (std::abs(g_w.norm() - opts_.gravity_norm) > opts_.gravity_tol) {
    status_ = Status::FAILED_BAD_GRAVITY;
    return status_;
  }

  // Phase 5: 组装结果 (把 world 对齐到 g_w,yaw=0)
  if (!composeResult(bg, g_w, v_per_frame)) {
    status_ = Status::FAILED_NO_CONVERGE;
    return status_;
  }

  status_ = Status::SUCCESS;
  return status_;
}

// -----------------------------------------------------------------------------
// 内部工具
// -----------------------------------------------------------------------------
template <class Scalar>
void VioInitializer<Scalar>::applyBgCorrection(const Imu& m, const Vec3& dbg,
                                                SO3& dR, Vec3& dv,
                                                Vec3& dp) const {
  // d_state_d_bg 行序 [p(3), R(3), v(3)]  —  参考 preintegration.h:208
  const auto& Jbg = m.get_d_state_d_bg();
  const auto& delta = m.getDeltaState();

  // 注意 Basalt 里 preintegration 内部已减去 bias_gyro_lin_,
  // 这里要求调用者初始化预积分时 bg_lin = Vec3::Zero(),
  // 所以 (curr_bg - bias_gyro_lin_) = dbg.
  Eigen::Matrix<Scalar, 9, 1> bg_diff = Jbg * dbg;

  dp = delta.T_w_i.translation() + bg_diff.template segment<3>(0);
  dR = SO3::exp(bg_diff.template segment<3>(3)) * delta.T_w_i.so3();
  dv = delta.vel_w_i + bg_diff.template segment<3>(6);
}

template <class Scalar>
bool VioInitializer<Scalar>::motionSufficient() const {
  // 平均视差
  Scalar sum_par = 0;
  int cnt = 0;
  for (size_t i = 1; i < frames_.size(); ++i) {
    sum_par += Scalar(frames_[i].avg_parallax_px);
    ++cnt;
  }
  if (cnt == 0) return false;
  Scalar mean_par = sum_par / Scalar(cnt);
  if (mean_par < Scalar(opts_.min_avg_parallax_px)) return false;

  // 视觉累积平移 (第一帧 vs 最后一帧,左相机平移)
  const Vec3 dp_c0 = frames_.back().T_c0_curr.translation() -
                     frames_.front().T_c0_curr.translation();
  if (dp_c0.norm() < Scalar(opts_.min_translation_m)) return false;

  return true;
}

// -----------------------------------------------------------------------------
// Phase 2: Gyro bias
//   视觉相对旋转 R_body_vis = T_i_c · R_c0_ij · T_c_i
//   IMU 预积分旋转 ΔR_imu(bg_lin=0)
//   校正后旋转 ΔR_imu·Exp(J·dbg) ≈ R_body_vis  (但 Basalt 的校正是左乘形式)
//   实际上 Basalt 用:  Exp(J_rot · dbg) * ΔR_imu  ≈  R_body_vis
//   -> J_rot · dbg ≈ Log( R_body_vis · ΔR_imu^T )
// -----------------------------------------------------------------------------
template <class Scalar>
bool VioInitializer<Scalar>::solveGyroBias(Vec3& bg_out) const {
  const int M = static_cast<int>(frames_.size()) - 1;
  if (M < 2) return false;

  Mat3 AtA = Mat3::Zero();
  Vec3 Atb = Vec3::Zero();

  for (int i = 0; i < M; ++i) {
    const auto& fi = frames_[i];
    const auto& fj = frames_[i + 1];
    if (!fj.imu_meas) return false;

    // 视觉旋转 (body frame): R_bi_bj = T_i_c · R_c0_i^T · R_c0_j · T_c_i
    const SO3 R_bi_bj_vis = T_i_c_.so3() * fi.T_c0_curr.so3().inverse() *
                            fj.T_c0_curr.so3() * T_c_i_.so3();

    const auto& Jbg = fj.imu_meas->get_d_state_d_bg();
    // 旋转对 bg 的 Jacobian 是中间 3 行
    Eigen::Matrix<Scalar, 3, 3> J_rot = Jbg.template block<3, 3>(3, 0);

    const SO3 dR_imu = fj.imu_meas->getDeltaState().T_w_i.so3();
    // b = Log( R_vis * ΔR_imu^T )
    Vec3 b = (R_bi_bj_vis * dR_imu.inverse()).log();

    AtA.noalias() += J_rot.transpose() * J_rot;
    Atb.noalias() += J_rot.transpose() * b;
  }

  // LDLT 在 ARM 上性能好 + 对正定矩阵稳定
  Eigen::LDLT<Mat3> ldlt(AtA);
  if (ldlt.info() != Eigen::Success) return false;
  if (ldlt.vectorD().minCoeff() < Scalar(1e-10)) return false;  // 奇异

  bg_out = ldlt.solve(Atb);
  return bg_out.allFinite();
}

// -----------------------------------------------------------------------------
// Phase 3: Gravity + velocities (双目线性)
//
//   位置方程 (对相邻帧 i,i+1,在视觉 world 系 = 第一帧左相机系):
//     p_c0_j - p_c0_i = ...
//   转到 IMU body 平移 (都用 cam0 参考):
//     p_i_j^c0 - p_i_i^c0 = R_c0_bi · v_bi · dt + 0.5·g_c0·dt² + R_c0_bi · Δp_bi
//
//   这里取 world 系 = "视觉第一帧 c0 系",未对齐重力 (暂称 g_c0).
//   未知: v_bi (i=0..N-1, 3 维, 身体系),  g_c0 (3 维)
//   总共 3N+3 维.
//
//   注意: v 是 **在 body frame** 下的速度,这跟 VINS-Mono 原版一致 (方便后面做
//   重力切平面细化).  成功后再映射回 world (重力对齐) 系.
// -----------------------------------------------------------------------------
template <class Scalar>
bool VioInitializer<Scalar>::solveGravityAndVel(
    const Vec3& bg, Vec3& g_out, std::vector<Vec3>& v_out) const {
  const int N = static_cast<int>(frames_.size());
  if (N < 3) return false;

  const int n_vars = 3 * N + 3;
  MatX H = MatX::Zero(n_vars, n_vars);
  VecX b = VecX::Zero(n_vars);

  // 每相邻对 i,i+1 两组方程 (位置 + 速度),共 6 维残差;
  // 每组涉及 v_i, v_{i+1}, g_c0 (位置方程 v_{i+1} 系数为 0,速度方程非 0).
  //
  //   position: p_j-p_i - R_c0_bi·Δp - R_c0_bi·v_bi·dt - 0.5·g·dt² = 0
  //   velocity:        R_c0_bi·v_bi - R_c0_bj·v_bj + g·dt + R_c0_bi·Δv = 0
  //                      (注: 两边都是 c0 系的量)
  //
  // 对 N 帧共 6(N-1) 行,未知量 3N+3,N≥3 时超定.
  for (int i = 0; i < N - 1; ++i) {
    const auto& fi = frames_[i];
    const auto& fj = frames_[i + 1];
    if (!fj.imu_meas) return false;

    const Scalar dt = Scalar(fj.imu_meas->get_dt_ns()) * Scalar(1e-9);
    if (dt <= Scalar(0)) return false;

    // Bias-校正后的预积分
    SO3 dR_ignored;
    Vec3 dv_corrected, dp_corrected;
    applyBgCorrection(*fj.imu_meas, bg, dR_ignored, dv_corrected, dp_corrected);

    const SO3 R_c0_bi = fi.T_c0_curr.so3() * T_c_i_.so3();
    const SO3 R_c0_bj = fj.T_c0_curr.so3() * T_c_i_.so3();
    const Vec3 t_b_c = T_i_c_.translation();
    const Vec3 p_c0_bi = fi.T_c0_curr.translation() - R_c0_bi * t_b_c;
    const Vec3 p_c0_bj = fj.T_c0_curr.translation() - R_c0_bj * t_b_c;

    // 组 6x(3N+3) 的局部 Jacobian 行
    //   列布局: [v_0 v_1 ... v_{N-1}  g_c0]
    //   涉及的列: v_i (idx 3i..3i+2), v_j (idx 3(i+1)..3(i+1)+2), g (3N..3N+2)
    Eigen::Matrix<Scalar, 6, 9> Jl;  // 9 = 3+3+3
    Jl.setZero();
    // 把方程写成 "J*x ≈ z" 形式:
    //   R_c0_bi·v_bi·dt + 0.5·g·dt² ≈ p_j - p_i - R_c0_bi·Δp    (位置)
    //   -R_c0_bi·v_bi + R_c0_bj·v_bj + g·dt ≈ R_c0_bi·Δv_corr  (速度:
    //     这里 Δv_corr 是 body-frame 的速度变化,需要用两端 R 把 body v 转到 c0)
    Vec3 r_pos = p_c0_bj - p_c0_bi - R_c0_bi * dp_corrected;
    Jl.template block<3, 3>(0, 0) = R_c0_bi.matrix() * dt;
    Jl.template block<3, 3>(0, 6) = Scalar(0.5) * Mat3::Identity() * dt * dt;

    // 速度方程推导:
    //   v_bj_c0 = R_c0_bj·v_bj  = R_c0_bi·v_bi + g·dt + R_c0_bi·Δv_body
    //   -> R_c0_bi·v_bi - R_c0_bj·v_bj + g·dt = -R_c0_bi·Δv_body
    //   搬到右边正号:
    //   -R_c0_bi·v_bi + R_c0_bj·v_bj - g·dt = R_c0_bi·Δv_body
    //   选 J 系数使得 J*[v_bi; v_bj; g] = z 时 z = R_c0_bi·Δv_body
    Vec3 r_vel = R_c0_bi * dv_corrected;
    Jl.template block<3, 3>(3, 0) = -R_c0_bi.matrix();
    Jl.template block<3, 3>(3, 3) =  R_c0_bj.matrix();
    Jl.template block<3, 3>(3, 6) = -Mat3::Identity() * dt;

    Eigen::Matrix<Scalar, 6, 1> rl;
    rl.template segment<3>(0) = r_pos;
    rl.template segment<3>(3) = r_vel;

    // 稀疏装配到全局法方程
    const int idx_vi = 3 * i;
    const int idx_vj = 3 * (i + 1);
    const int idx_g  = 3 * N;

    auto A_vi = Jl.template block<6, 3>(0, 0);
    auto A_vj = Jl.template block<6, 3>(0, 3);
    auto A_g  = Jl.template block<6, 3>(0, 6);

    H.template block<3, 3>(idx_vi, idx_vi) += A_vi.transpose() * A_vi;
    H.template block<3, 3>(idx_vi, idx_vj) += A_vi.transpose() * A_vj;
    H.template block<3, 3>(idx_vi, idx_g)  += A_vi.transpose() * A_g;
    H.template block<3, 3>(idx_vj, idx_vi) += A_vj.transpose() * A_vi;
    H.template block<3, 3>(idx_vj, idx_vj) += A_vj.transpose() * A_vj;
    H.template block<3, 3>(idx_vj, idx_g)  += A_vj.transpose() * A_g;
    H.template block<3, 3>(idx_g,  idx_vi) += A_g.transpose()  * A_vi;
    H.template block<3, 3>(idx_g,  idx_vj) += A_g.transpose()  * A_vj;
    H.template block<3, 3>(idx_g,  idx_g)  += A_g.transpose()  * A_g;

    b.template segment<3>(idx_vi) += A_vi.transpose() * rl;
    b.template segment<3>(idx_vj) += A_vj.transpose() * rl;
    b.template segment<3>(idx_g)  += A_g.transpose()  * rl;
  }


  Eigen::LDLT<MatX> ldlt(H);
  if (ldlt.info() != Eigen::Success) return false;
  if (ldlt.vectorD().minCoeff() < Scalar(1e-10)) return false;

  VecX x = ldlt.solve(b);
  if (!x.allFinite()) return false;

  g_out = x.template segment<3>(3 * N);
  v_out.resize(N);
  for (int i = 0; i < N; ++i) {
    v_out[i] = x.template segment<3>(3 * i);
  }
  return true;
}

// -----------------------------------------------------------------------------
// Phase 4: 重力球面细化
//   |g| = norm 约束下,在当前 g 的切空间迭代 (2 自由度).
//   参考 VINS-Mono/InitialAlignment.cpp: RefineGravity
// -----------------------------------------------------------------------------
namespace {
template <class Scalar>
Eigen::Matrix<Scalar, 3, 2> tangentBasis(const Eigen::Matrix<Scalar, 3, 1>& g) {
  using Vec3 = Eigen::Matrix<Scalar, 3, 1>;
  using Mat32 = Eigen::Matrix<Scalar, 3, 2>;
  Vec3 a = g.normalized();
  Vec3 tmp(Scalar(0), Scalar(0), Scalar(1));
  if (std::abs(a.dot(tmp)) > Scalar(0.999)) tmp = Vec3(Scalar(1), Scalar(0), Scalar(0));
  Vec3 b = (tmp - a * (a.dot(tmp))).normalized();
  Vec3 c = a.cross(b);
  Mat32 M;
  M.template leftCols<1>() = b;
  M.template rightCols<1>() = c;
  return M;
}
}  // namespace

template <class Scalar>
bool VioInitializer<Scalar>::refineGravity(const Vec3& bg, Vec3& g,
                                            std::vector<Vec3>& v) const {
  const int N = static_cast<int>(frames_.size());
  if (N < 3) return false;

  Vec3 g_cur = g.normalized() * opts_.gravity_norm;

  for (int it = 0; it < opts_.gravity_refine_iters; ++it) {
    Eigen::Matrix<Scalar, 3, 2> lxly = tangentBasis<Scalar>(g_cur);

    // 现在未知: v_bi (3N) + δg_tangent (2)  共 3N+2
    const int n_vars = 3 * N + 2;
    MatX H = MatX::Zero(n_vars, n_vars);
    VecX b = VecX::Zero(n_vars);

    // 位置 + 速度双约束, g 用 (g_cur + lxly·δ) 替代
    for (int i = 0; i < N - 1; ++i) {
      const auto& fi = frames_[i];
      const auto& fj = frames_[i + 1];
      if (!fj.imu_meas) return false;

      const Scalar dt = Scalar(fj.imu_meas->get_dt_ns()) * Scalar(1e-9);
      if (dt <= Scalar(0)) return false;

      SO3 dR_ignored;
      Vec3 dv_corrected, dp_corrected;
      applyBgCorrection(*fj.imu_meas, bg, dR_ignored, dv_corrected, dp_corrected);

      const SO3 R_c0_bi = fi.T_c0_curr.so3() * T_c_i_.so3();
      const SO3 R_c0_bj = fj.T_c0_curr.so3() * T_c_i_.so3();
      const Vec3 t_b_c = T_i_c_.translation();
      const Vec3 p_c0_bi = fi.T_c0_curr.translation() - R_c0_bi * t_b_c;
      const Vec3 p_c0_bj = fj.T_c0_curr.translation() - R_c0_bj * t_b_c;

      // 列布局: [v_i (3), v_j (3), δ (2)]
      Eigen::Matrix<Scalar, 6, 8> Jl;
      Jl.setZero();
      // 位置: R·v_i·dt + 0.5·(g_cur + lxly·δ)·dt² ≈ p_j - p_i - R·Δp
      Vec3 r_pos = p_c0_bj - p_c0_bi - R_c0_bi * dp_corrected -
                   Scalar(0.5) * g_cur * dt * dt;
      Jl.template block<3, 3>(0, 0) = R_c0_bi.matrix() * dt;
      Jl.template block<3, 2>(0, 6) = Scalar(0.5) * lxly * dt * dt;
      // 速度: -R_bi·v_i + R_bj·v_j - (g_cur + lxly·δ)·dt ≈ R_bi·Δv
      Vec3 r_vel = R_c0_bi * dv_corrected + g_cur * dt;
      Jl.template block<3, 3>(3, 0) = -R_c0_bi.matrix();
      Jl.template block<3, 3>(3, 3) =  R_c0_bj.matrix();
      Jl.template block<3, 2>(3, 6) = -lxly * dt;

      Eigen::Matrix<Scalar, 6, 1> rl;
      rl.template segment<3>(0) = r_pos;
      rl.template segment<3>(3) = r_vel;

      const int idx_vi = 3 * i;
      const int idx_vj = 3 * (i + 1);
      const int idx_dg = 3 * N;

      auto A_vi = Jl.template block<6, 3>(0, 0);
      auto A_vj = Jl.template block<6, 3>(0, 3);
      auto A_dg = Jl.template block<6, 2>(0, 6);

      H.template block<3, 3>(idx_vi, idx_vi) += A_vi.transpose() * A_vi;
      H.template block<3, 3>(idx_vi, idx_vj) += A_vi.transpose() * A_vj;
      H.template block<3, 2>(idx_vi, idx_dg) += A_vi.transpose() * A_dg;
      H.template block<3, 3>(idx_vj, idx_vi) += A_vj.transpose() * A_vi;
      H.template block<3, 3>(idx_vj, idx_vj) += A_vj.transpose() * A_vj;
      H.template block<3, 2>(idx_vj, idx_dg) += A_vj.transpose() * A_dg;
      H.template block<2, 3>(idx_dg, idx_vi) += A_dg.transpose() * A_vi;
      H.template block<2, 3>(idx_dg, idx_vj) += A_dg.transpose() * A_vj;
      H.template block<2, 2>(idx_dg, idx_dg) += A_dg.transpose() * A_dg;

      b.template segment<3>(idx_vi) += A_vi.transpose() * rl;
      b.template segment<3>(idx_vj) += A_vj.transpose() * rl;
      b.template segment<2>(idx_dg) += A_dg.transpose() * rl;
    }

    Eigen::LDLT<MatX> ldlt(H);
    if (ldlt.info() != Eigen::Success) return false;
    VecX x = ldlt.solve(b);
    if (!x.allFinite()) return false;

    // 更新 g
    Vec3 dg = lxly * x.template segment<2>(3 * N);
    g_cur = (g_cur + dg).normalized() * opts_.gravity_norm;

    // 更新 v
    for (int i = 0; i < N; ++i) v[i] = x.template segment<3>(3 * i);
  }

  g = g_cur;
  return true;
}

// -----------------------------------------------------------------------------
// Phase 5: 组装 Result (把 world 从 "c0 系" 旋到 "重力对齐 + yaw=0" 系)
// -----------------------------------------------------------------------------
template <class Scalar>
bool VioInitializer<Scalar>::composeResult(const Vec3& bg, const Vec3& g_c0,
                                            const std::vector<Vec3>& v_per_frame) {
  if (v_per_frame.size() != frames_.size()) return false;

  // Basalt 约定: 第一帧 **IMU/body** 在 world 原点 (translation=0), 重力对齐
  //   (对比 Basalt 原生 init line 381-382: T_w_i_init.translation().setZero())
  //
  // 推导 T_w_C (C = cam0 at first frame):
  //   先算一个仅旋转的 R_w_C_tmp, 让 g_c0 转到 world 的 (-Z) 方向
  //   T_w_b0_tmp = R_w_C_tmp · T_c_i_  →  平移是 R_w_C_tmp · t_c_i
  //   把 world 原点平移这个量,使得 T_w_b0 平移归零:
  //     T_w_C = SE3(R_w_C_tmp, -R_w_C_tmp · t_c_i)
  //
  // 验证: T_w_b0 = T_w_C · T_c_i_
  //              = SE3(R_w_C_tmp · R_c_i, R_w_C_tmp · t_c_i - R_w_C_tmp · t_c_i)
  //              = SE3(R_w_C_tmp · R_c_i, 0)   ← 平移=0 ✓
  const Vec3 ng = -g_c0.normalized();
  const SO3 R_w_C_tmp = SO3(Eigen::Quaternion<Scalar>::FromTwoVectors(
      ng, Vec3::UnitZ()));
  const Vec3 t_w_C = -(R_w_C_tmp * T_c_i_.translation());
  const SE3 T_w_C(R_w_C_tmp, t_w_C);
  const SE3 T_w_b0 = T_w_C * T_c_i_;  // 应得 translation=0

  result_.t_ns_0 = frames_.front().t_ns;
  result_.T_w_i_0 = T_w_b0;
  result_.bg = bg;
  result_.ba.setZero();
  result_.g_w = R_w_C_tmp * g_c0;                 // world 系重力 ≈ [0,0,-|g|]
  result_.v_w_0 = T_w_b0.so3() * v_per_frame[0];  // body → world 速度

  result_.frame_ts.clear();
  result_.T_w_i.clear();
  result_.v_w.clear();
  result_.frame_ts.reserve(frames_.size());
  result_.T_w_i.reserve(frames_.size());
  result_.v_w.reserve(frames_.size());

  for (size_t i = 0; i < frames_.size(); ++i) {
    // T_w_bi = T_w_C · T_C_bi = T_w_C · (T_c0_ci · T_c_i_)
    const SE3 T_w_bi = T_w_C * frames_[i].T_c0_curr * T_c_i_;
    result_.frame_ts.push_back(frames_[i].t_ns);
    result_.T_w_i.push_back(T_w_bi);
    result_.v_w.push_back(T_w_bi.so3() * v_per_frame[i]);
  }

  return true;
}

// -----------------------------------------------------------------------------
// 显式实例化
// -----------------------------------------------------------------------------
template class VioInitializer<float>;
template class VioInitializer<double>;

}  // namespace basalt
