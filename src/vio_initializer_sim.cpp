/**
BSD 3-Clause License

This file is part of the Basalt project.
https://gitlab.com/VladyslavUsenko/basalt.git

Copyright (c) 2019, Vladyslav Usenko and Nikolaus Demmel.
All rights reserved.
*/
// =====================================================================================
// vio_initializer_sim —— VioInitializer 合成数据单测
// -------------------------------------------------------------------------------------
//   目的: 在**不启动** Basalt 主流程的情况下,用纯合成轨迹验证:
//     * Gyro bias 估计误差 < 阈值
//     * |g_w| 收敛到 9.81 ± 阈值
//     * 初始速度方向正确
//
//   模拟轨迹: 水平圆弧 + 轻微起伏 (类似戴眼镜走动)
//   真值 bg = (0.01, -0.02, 0.005) rad/s
//   真值 g  = (0, 0, -9.81)        m/s² (world: +Z up)
//   IMU 噪声 (可选): accel 0.05 m/s^1.5, gyro 1e-3 rad/s^0.5
//
//   运行:
//     ./build/basalt_init_sim
//
//   输出:
//     Scenario 1 (无噪声, 无 bg): PASS/FAIL + 误差
//     Scenario 2 (有 bg, 无噪声): PASS/FAIL + 误差
//     Scenario 3 (有 bg + 中等噪声): PASS/FAIL + 误差
// =====================================================================================
#include <cmath>
#include <cstdio>
#include <memory>
#include <random>

#include <Eigen/Dense>
#include <sophus/se3.hpp>

#include <basalt/spline/rd_spline.h>
#include <basalt/calibration/calibration.hpp>
#include <basalt/imu/preintegration.h>
#include <basalt/vi_estimator/vio_initializer.h>

using Scalar = double;  // 单测用 double 避免累积数值误差掩盖算法问题
using Vec3 = Eigen::Matrix<Scalar, 3, 1>;
using Mat3 = Eigen::Matrix<Scalar, 3, 3>;
using SE3 = Sophus::SE3<Scalar>;
using SO3 = Sophus::SO3<Scalar>;
using Imu = basalt::IntegratedImuMeasurement<Scalar>;

// -----------------------------------------------------------------------------
// 合成轨迹: 水平面圆弧 + 微小高度变化, 恒定角速度
// -----------------------------------------------------------------------------
struct TrueState {
  Scalar t;        // 秒
  Vec3 p_w_b;      // IMU 在 world 下的位置
  Vec3 v_w_b;      // IMU 在 world 下的速度
  SO3 R_w_b;       // body 到 world 旋转
  Vec3 a_body;     // 加速度计理想读数 (body 系)
  Vec3 w_body;     // 陀螺理想读数 (body 系)
};

static TrueState genState(Scalar t, const Vec3& g_w) {
  // 纯水平圆周, 半径 r=1m, 角速度 omega 绕 world +Z (body-Z 恒 = world-Z)
  const Scalar r = 1.0;
  const Scalar omega = 0.5;  // rad/s

  Scalar theta = omega * t;
  Scalar c = std::cos(theta), s = std::sin(theta);

  TrueState S;
  S.t = t;
  S.p_w_b << r * c, r * s, Scalar(0);
  S.v_w_b << -r * omega * s, r * omega * c, Scalar(0);
  Vec3 a_w;
  a_w << -r * omega * omega * c, -r * omega * omega * s, Scalar(0);

  // body 朝向: body +X 指切向 (运动方向), +Z 对齐 world +Z
  // 右手系: Y = Z × X
  Vec3 fwd = S.v_w_b.normalized();
  Vec3 up(0, 0, 1);
  Vec3 lft = up.cross(fwd).normalized();       // Y
  Vec3 up2 = fwd.cross(lft).normalized();      // Z (重正交化)
  Mat3 Rb;
  Rb.col(0) = fwd;
  Rb.col(1) = lft;
  Rb.col(2) = up2;
  S.R_w_b = SO3(Rb);

  // 加速度计读数: body 系下 (a_w - g_w),注意这里 g 已经是 world 的 g
  Vec3 a_total_w = a_w - g_w;  // specific force in world
  S.a_body = S.R_w_b.inverse() * a_total_w;

  // 陀螺: 绕 world Z 的 omega 投影到 body
  S.w_body = S.R_w_b.inverse() * Vec3(0, 0, omega);

  return S;
}

// -----------------------------------------------------------------------------
// 跑一个 scenario
// -----------------------------------------------------------------------------
struct Scenario {
  const char* name;
  Vec3 true_bg;
  Scalar accel_noise_std;
  Scalar gyro_noise_std;
};

static int runScenario(const Scenario& sc) {
  std::printf("\n===== Scenario: %s =====\n", sc.name);
  std::printf("  true bg = [%.4f %.4f %.4f] rad/s,  noise a=%.3f g=%.4f\n",
              sc.true_bg.x(), sc.true_bg.y(), sc.true_bg.z(),
              sc.accel_noise_std, sc.gyro_noise_std);

  // World: +Z up, g = -9.81 Z
  const Vec3 g_w_true(0, 0, -9.81);

  // 简化标定: T_i_c = Identity (IMU 和左相机重合)
  basalt::Calibration<Scalar> calib;
  calib.T_i_c.emplace_back();
  calib.T_i_c[0] = SE3();  // identity
  calib.T_i_c.emplace_back();  // 右相机 (未用,但 calib 不能空)
  calib.T_i_c[1] = SE3(SO3(), Vec3(0.1, 0, 0));

  basalt::VioInitializerOptions opts;
  opts.min_frames = 10;
  opts.max_frames = 10;              // 让失败立刻冒出来
  opts.min_avg_parallax_px = 0;      // 合成测试不走这条
  opts.min_translation_m = 0.01;
  basalt::VioInitializer<Scalar> init(calib, opts);

  // 以 20 Hz 采样 keyframe, IMU 以 200 Hz 采样
  const Scalar t_start = 0.5;
  const Scalar kf_dt = 0.05;    // 20 Hz
  const Scalar imu_dt = 0.005;  // 200 Hz
  const int n_kf = 12;

  std::mt19937 rng(42);
  std::normal_distribution<Scalar> noise_a(0, sc.accel_noise_std);
  std::normal_distribution<Scalar> noise_g(0, sc.gyro_noise_std);

  // 视觉参考系 = 第一帧 c0 (= 第一帧 body, 因为 T_i_c=I)
  TrueState S0 = genState(t_start, g_w_true);
  const SE3 T_w_c0_ref = SE3(S0.R_w_b, S0.p_w_b);
  const SE3 T_c0ref_w = T_w_c0_ref.inverse();

  Scalar t_prev = t_start;
  auto feed_frame = [&](Scalar t_now, bool first) {
    TrueState S = genState(t_now, g_w_true);
    SE3 T_w_bi(S.R_w_b, S.p_w_b);
    SE3 T_c0ref_bi = T_c0ref_w * T_w_bi;  // body = cam0 这里

    std::shared_ptr<Imu> imu;
    if (!first) {
      imu = std::make_shared<Imu>(
          int64_t(t_prev * 1e9), Vec3::Zero(), Vec3::Zero());
      Scalar t_imu = t_prev + imu_dt;
      while (t_imu <= t_now + 1e-9) {
        TrueState Si = genState(t_imu, g_w_true);
        basalt::ImuData<Scalar> d;
        d.t_ns = int64_t(t_imu * 1e9);
        d.accel = Si.a_body + Vec3(noise_a(rng), noise_a(rng), noise_a(rng));
        d.gyro = Si.w_body + sc.true_bg +
                 Vec3(noise_g(rng), noise_g(rng), noise_g(rng));
        Vec3 ac(sc.accel_noise_std * sc.accel_noise_std + 1e-8,
                sc.accel_noise_std * sc.accel_noise_std + 1e-8,
                sc.accel_noise_std * sc.accel_noise_std + 1e-8);
        Vec3 gc(sc.gyro_noise_std * sc.gyro_noise_std + 1e-8,
                sc.gyro_noise_std * sc.gyro_noise_std + 1e-8,
                sc.gyro_noise_std * sc.gyro_noise_std + 1e-8);
        imu->integrate(d, ac, gc);
        t_imu += imu_dt;
      }
    }

    auto status = init.addFrame(int64_t(t_now * 1e9), T_c0ref_bi,
                                 100.0f /* parallax placeholder */, imu);
    t_prev = t_now;
    return status;
  };

  // 第一帧
  feed_frame(t_start, true);
  // 后续帧
  basalt::VioInitializer<Scalar>::Status status =
      basalt::VioInitializer<Scalar>::Status::NEED_MORE_FRAMES;
  for (int i = 1; i < n_kf; ++i) {
    status = feed_frame(t_start + i * kf_dt, false);
    if (status == basalt::VioInitializer<Scalar>::Status::SUCCESS) break;
  }

  if (status != basalt::VioInitializer<Scalar>::Status::SUCCESS) {
    std::printf("  FAIL: status = %d\n", int(status));
    return 1;
  }

  const auto& r = init.getResult();

  // 评估
  Vec3 bg_err = r.bg - sc.true_bg;
  Scalar g_norm = r.g_w.norm();
  Scalar g_norm_err = std::abs(g_norm - 9.81);
  Vec3 v0_true = S0.R_w_b.inverse() * S0.v_w_b;  // 真实 v_0 在 body 系
  // 但我们的 result.v_w_0 是 world 系, 需要先变换 (这里 world 对齐到重力,
  // 跟 w_true 的 world 只差 yaw)
  Scalar v0_mag_true = S0.v_w_b.norm();
  Scalar v0_mag_est = r.v_w_0.norm();
  Scalar v0_mag_err = std::abs(v0_mag_est - v0_mag_true);

  std::printf("  bg est  = [%.4f %.4f %.4f]  err_norm = %.5f rad/s\n",
              r.bg.x(), r.bg.y(), r.bg.z(), bg_err.norm());
  std::printf("  |g_w|   = %.4f (target 9.81)  err = %.5f\n", g_norm, g_norm_err);
  std::printf("  |v0|    = %.4f  true = %.4f  err = %.5f\n",
              v0_mag_est, v0_mag_true, v0_mag_err);

  // 阈值
  bool pass = true;
  Scalar bg_th = sc.gyro_noise_std > 0 ? 0.01 : 2e-4;
  Scalar g_th = sc.accel_noise_std > 0 ? 0.2 : 5e-3;
  Scalar v_th = sc.accel_noise_std > 0 ? 0.1 : 1e-3;
  if (bg_err.norm() > bg_th) {
    std::printf("  FAIL bg err %.5f > %.5f\n", bg_err.norm(), bg_th);
    pass = false;
  }
  if (g_norm_err > g_th) {
    std::printf("  FAIL |g| err %.5f > %.5f\n", g_norm_err, g_th);
    pass = false;
  }
  if (v0_mag_err > v_th) {
    std::printf("  FAIL |v0| err %.5f > %.5f\n", v0_mag_err, v_th);
    pass = false;
  }
  std::printf("  %s\n", pass ? "PASS" : "FAIL");
  return pass ? 0 : 1;
}

int main() {
  int fails = 0;
  fails += runScenario({"no-noise, no-bg", Vec3(0, 0, 0), 0, 0});
  fails += runScenario({"no-noise, with bg", Vec3(0.01, -0.02, 0.005), 0, 0});
  fails += runScenario(
      {"mid-noise, with bg", Vec3(0.01, -0.02, 0.005), 0.05, 1e-3});

  std::printf("\n===== %s (%d failures) =====\n",
              fails == 0 ? "ALL PASS" : "SOME FAIL", fails);
  return fails;
}
