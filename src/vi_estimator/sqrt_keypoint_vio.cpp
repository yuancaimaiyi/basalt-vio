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
// SqrtKeypointVioEstimator 的实现 —— Basalt 后端 1700 行核心
// -------------------------------------------------------------------------------------
//   最大、最密、最关键的文件。接口说明在 .h，这里是实现。
//
//   阅读顺序建议：
//     1. 构造函数 (~L58)              — 读参数、启动 processing_thread
//     2. initialize (~L199/221)       — 两种启动模式
//     3. addIMUToQueue/addVisionToQueue (L372/377) — 入口队列 push
//     4. measure() (L399, ~280行)     — 每帧核心流程 ★ 重点
//     5. optimize() (L1213, ~450行)   — LM 求解主循环 ★★ 核心的核心
//     6. marginalize() (L716, ~500行) — FEJ 边缘化 ★
//     7. optimize_and_marg (L1664)    — 串起 optimize + marg
//     8. checkNullspace/checkEigenvalues (L692/697) — 调试辅助，正常不触发
//
//   关键不变量：
//     - frame_states.size() ≤ max_states + 1 (滑窗状态数)
//     - frame_poses.size()  ≤ max_kfs       (关键帧 pose 数)
//     - 每次 measure 后 take_kf 决定是否把当前帧升级成 kf
//     - marg_data (L, b) 永远是 sqrt-form 信息矩阵，不构造 H = L^T L
//     - FEJ: marg prior 的 Jacobian 用 _lin 后缀的"固定线性化点"算（见 marg_helper.cpp）
//
//   数值技巧（见 reference_basalt_fp32_numerical_tricks.md）：
//     * √BA   : 不构造 H，直接在 J 上 QR 消 landmark
//     * FEJ   : marg prior 固定线性化点，保持可观测性
//     * 逆深度: landmark 用 1/Z 参数化（见 LandmarkDatabase）
// =====================================================================================

#include <basalt/vi_estimator/marg_helper.h>
#ifdef BASALT_WITH_MAPPER
#include <basalt/vi_estimator/online_sparse_mapper.h>
#endif
#include <basalt/vi_estimator/sqrt_keypoint_vio.h>

#include <basalt/optical_flow/optical_flow.h>
#include <basalt/optimization/accumulator.h>
#include <basalt/utils/assert.h>
#include <basalt/utils/system_utils.h>
#include <basalt/vi_estimator/sc_ba_base.h>
#include <basalt/utils/cast_utils.hpp>
#include <basalt/utils/format.hpp>
#include <basalt/utils/time_utils.hpp>

#include <basalt/linearization/linearization_base.hpp>
#include <memory>

#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>
#include <tbb/parallel_reduce.h>

namespace basalt {

template <class Scalar_>
SqrtKeypointVioEstimator<Scalar_>::SqrtKeypointVioEstimator(const Eigen::Vector3d& g_,
                                                            const basalt::Calibration<double>& calib_,
                                                            const VioConfig& config_)
    : take_kf(true),
      frames_after_kf(0),
      g(g_.cast<Scalar>()),
      initialized(false),
      schedule_reset(false),
      config(config_),
      lambda(config_.vio_lm_lambda_initial),
      min_lambda(config_.vio_lm_lambda_min),
      max_lambda(config_.vio_lm_lambda_max),
      lambda_vee(2) {
  obs_std_dev = Scalar(config.vio_obs_std_dev);
  huber_thresh = Scalar(config.vio_obs_huber_thresh);
  calib = calib_.cast<Scalar>();

  // Setup marginalization
  marg_data.is_sqrt = config.vio_sqrt_marg;
  marg_data.H.setZero(POSE_VEL_BIAS_SIZE, POSE_VEL_BIAS_SIZE);
  marg_data.b.setZero(POSE_VEL_BIAS_SIZE);

  // Version without prior
  nullspace_marg_data.is_sqrt = marg_data.is_sqrt;
  nullspace_marg_data.H.setZero(POSE_VEL_BIAS_SIZE, POSE_VEL_BIAS_SIZE);
  nullspace_marg_data.b.setZero(POSE_VEL_BIAS_SIZE);

  if (marg_data.is_sqrt) {
    // prior on position
    marg_data.H.diagonal().template head<3>().setConstant(std::sqrt(Scalar(config.vio_init_pose_weight)));
    // prior on yaw
    marg_data.H(5, 5) = std::sqrt(Scalar(config.vio_init_pose_weight));

    // small prior to avoid jumps in bias
    marg_data.H.diagonal().template segment<3>(9).array() = std::sqrt(Scalar(config.vio_init_ba_weight));
    marg_data.H.diagonal().template segment<3>(12).array() = std::sqrt(Scalar(config.vio_init_bg_weight));
  } else {
    // prior on position
    marg_data.H.diagonal().template head<3>().setConstant(Scalar(config.vio_init_pose_weight));
    // prior on yaw
    marg_data.H(5, 5) = Scalar(config.vio_init_pose_weight);

    // small prior to avoid jumps in bias
    marg_data.H.diagonal().template segment<3>(9).array() = Scalar(config.vio_init_ba_weight);
    marg_data.H.diagonal().template segment<3>(12).array() = Scalar(config.vio_init_bg_weight);
  }

  std::cout << "SqrtKeypointVioEstimator initialized" << std::endl;

  gyro_bias_sqrt_weight = calib.gyro_bias_std.array().inverse();
  accel_bias_sqrt_weight = calib.accel_bias_std.array().inverse();

  max_states = config.vio_max_states;
  max_kfs = config.vio_max_kfs;

  opt_started = false;

  // VINS 动态初始化 (阈值全部从 VioConfig 读;config.vinit_enable=false 则不装)
  if (config.vinit_enable) {
    max_init_frames_ = config.vinit_max_frames;

    VioInitializerOptions init_opts;
    init_opts.min_frames = config.vinit_min_frames;
    init_opts.max_frames = config.vinit_max_frames;
    init_opts.min_avg_parallax_px = static_cast<float>(config.vinit_min_avg_parallax_px);
    init_opts.min_translation_m = static_cast<float>(config.vinit_min_translation_m);
    vins_init_.reset(new VioInitializer<Scalar>(calib, init_opts));

    typename VisualPoseTracker<Scalar>::Options tr_opts;
    tr_opts.huber_px_thresh = static_cast<Scalar>(config.vinit_tracker_huber_px);
    tr_opts.outlier_px_thresh = static_cast<Scalar>(config.vinit_tracker_outlier_px);
    tr_opts.min_pnp_landmarks = config.vinit_tracker_min_pnp_landmarks;
    tr_opts.min_stereo_landmarks = config.vinit_tracker_min_stereo_landmarks;
    tr_opts.max_depth = static_cast<Scalar>(config.vinit_tracker_max_depth_m);
    vis_tracker_.reset(new VisualPoseTracker<Scalar>(calib, tr_opts));
  }

  vision_data_queue.set_capacity(10);
  imu_data_queue.set_capacity(300);
}

template <class Scalar>
void SqrtKeypointVioEstimator<Scalar>::scheduleResetState() {
  schedule_reset = true;
}

template <class Scalar>
void SqrtKeypointVioEstimator<Scalar>::takeLongTermKeyframe() {
  take_ltkf = true;
}

// 软复位：丢弃当前滑窗/landmark/marg prior，等下一帧视觉数据重新 initialize。
//   触发源：measure() 失败、外部 scheduleResetState()、initial_align 后回到未初始化态。
//   注意：队列不清（video/imu 继续进），所以必须拿到一拍 IMU 来对齐时间轴；拿不到就 return true 让外层退出。
template <class Scalar>
bool SqrtKeypointVioEstimator<Scalar>::resetState(typename IntegratedImuMeasurement<Scalar>::Ptr& meas) {
  meas = nullptr;
  curr_frame = nullptr;
  prev_frame = nullptr;

  typename ImuData<Scalar>::Ptr data = popFromImuDataQueue();
  if (data == nullptr) return true;
  data->accel = calib.calib_accel_bias.getCalibrated(data->accel);
  data->gyro = calib.calib_gyro_bias.getCalibrated(data->gyro);

  initialized = false;
  last_processed_t_ns = 0;
  // drain_input_queues();
  frame_states.clear();
  frame_poses.clear();
  lmdb.clear();

  take_kf = true;
  frames_after_kf = 0;
  kf_ids.clear();
  ltkfs.clear();
  imu_meas.clear();
  prev_opt_flow_res.clear();
  num_points_kf.clear();

  // Setup marginalization
  marg_data.is_sqrt = config.vio_sqrt_marg;
  marg_data.order.abs_order_map.clear();
  marg_data.order.items = 0;
  marg_data.order.total_size = 0;
  marg_data.H.setZero(POSE_VEL_BIAS_SIZE, POSE_VEL_BIAS_SIZE);
  marg_data.b.setZero(POSE_VEL_BIAS_SIZE);

  // Version without prior
  nullspace_marg_data.is_sqrt = marg_data.is_sqrt;
  nullspace_marg_data.order.abs_order_map.clear();
  nullspace_marg_data.order.items = 0;
  nullspace_marg_data.order.total_size = 0;
  nullspace_marg_data.H.setZero(POSE_VEL_BIAS_SIZE, POSE_VEL_BIAS_SIZE);
  nullspace_marg_data.b.setZero(POSE_VEL_BIAS_SIZE);

  if (marg_data.is_sqrt) {
    // prior on position
    marg_data.H.diagonal().template head<3>().setConstant(std::sqrt(Scalar(config.vio_init_pose_weight)));
    // prior on yaw
    marg_data.H(5, 5) = std::sqrt(Scalar(config.vio_init_pose_weight));

    // small prior to avoid jumps in bias
    marg_data.H.diagonal().template segment<3>(9).array() = std::sqrt(Scalar(config.vio_init_ba_weight));
    marg_data.H.diagonal().template segment<3>(12).array() = std::sqrt(Scalar(config.vio_init_bg_weight));
  } else {
    // prior on position
    marg_data.H.diagonal().template head<3>().setConstant(Scalar(config.vio_init_pose_weight));
    // prior on yaw
    marg_data.H(5, 5) = Scalar(config.vio_init_pose_weight);

    // small prior to avoid jumps in bias
    marg_data.H.diagonal().template segment<3>(9).array() = Scalar(config.vio_init_ba_weight);
    marg_data.H.diagonal().template segment<3>(12).array() = Scalar(config.vio_init_bg_weight);
  }

  std::cout << "SqrtKeypointVioEstimator restarted" << std::endl;

  opt_started = false;
  schedule_reset = false;

  // Reset VINS 动态初始化状态
  init_state_ = InitState::COLLECTING;
  frames_since_init_start_ = 0;
  if (vins_init_) vins_init_->reset();
  if (vis_tracker_) vis_tracker_->reset();

  return false;
}

// -----------------------------------------------------------------------------
// performVinsReplay —— P2.3 终极版: 清空状态, 用 VINS result 重塞, 重放 buffer
//
// 步骤:
//   1. 保留一份 buffer 的拷贝 (self-member 在 caller 清空)
//   2. 清空: frame_states, frame_poses, imu_meas, lmdb, prev_opt_flow_res, marg_data...
//      (相当于把 resetState() 里面的清理动作 inline 跑一遍, 但不丢队列)
//   3. 用 r.T_w_i_0, v_w_0, bg, ba 塞第一帧 (代替 line 378-402 的 single-accel init)
//   4. 遍历 buffer 剩余帧, 调 measure() 重放
//      - 期间 in_replay_ = true, 避免再触发 VINS branch
//      - meas 对象已含 d_state_d_bg 一阶修正, 对 BA 足够
// -----------------------------------------------------------------------------
template <class Scalar_>
bool SqrtKeypointVioEstimator<Scalar_>::performVinsReplay(
    const typename VioInitializer<Scalar>::Result& r) {
  if (vinit_replay_buffer_.empty()) return false;

  // --- 1. 保留 buffer 拷贝 (deque 自身会在 return 后被 caller clear)
  std::deque<VinitReplayEntry> buf = vinit_replay_buffer_;

  // --- 2. 清空状态 (对齐 resetState 的内部清理, 但不碰队列/线程)
  last_processed_t_ns = 0;
  frame_states.clear();
  frame_poses.clear();
  lmdb.clear();
  take_kf = true;
  frames_after_kf = 0;
  kf_ids.clear();
  ltkfs.clear();
  imu_meas.clear();
  prev_opt_flow_res.clear();
  num_points_kf.clear();

  // marg_data 重置为 reset() 里一样的初始先验
  marg_data.is_sqrt = config.vio_sqrt_marg;
  marg_data.order.abs_order_map.clear();
  marg_data.order.items = 0;
  marg_data.order.total_size = 0;
  marg_data.H.setZero(POSE_VEL_BIAS_SIZE, POSE_VEL_BIAS_SIZE);
  marg_data.b.setZero(POSE_VEL_BIAS_SIZE);

  nullspace_marg_data.is_sqrt = marg_data.is_sqrt;
  nullspace_marg_data.order.abs_order_map.clear();
  nullspace_marg_data.order.items = 0;
  nullspace_marg_data.order.total_size = 0;
  nullspace_marg_data.H.setZero(POSE_VEL_BIAS_SIZE, POSE_VEL_BIAS_SIZE);
  nullspace_marg_data.b.setZero(POSE_VEL_BIAS_SIZE);

  if (marg_data.is_sqrt) {
    marg_data.H.diagonal().template head<3>().setConstant(std::sqrt(Scalar(config.vio_init_pose_weight)));
    marg_data.H(5, 5) = std::sqrt(Scalar(config.vio_init_pose_weight));
    marg_data.H.diagonal().template segment<3>(9).array() = std::sqrt(Scalar(config.vio_init_ba_weight));
    marg_data.H.diagonal().template segment<3>(12).array() = std::sqrt(Scalar(config.vio_init_bg_weight));
  } else {
    marg_data.H.diagonal().template head<3>().setConstant(Scalar(config.vio_init_pose_weight));
    marg_data.H(5, 5) = Scalar(config.vio_init_pose_weight);
    marg_data.H.diagonal().template segment<3>(9).array() = Scalar(config.vio_init_ba_weight);
    marg_data.H.diagonal().template segment<3>(12).array() = Scalar(config.vio_init_bg_weight);
  }

  opt_started = false;
  // 重置 frame_count 让重放后的 frame_idx 从 0 重新开始
  frame_count = 0;

  // --- 3. 塞第一帧: 用 r.T_w_i_0 / v_w_0 / bg / ba
  const VinitReplayEntry& first = buf.front();
  last_state_t_ns = first.opt_flow->t_ns;

  imu_meas[last_state_t_ns] = IntegratedImuMeasurement<Scalar>(last_state_t_ns, r.bg, r.ba);
  frame_states[last_state_t_ns] = PoseVelBiasStateWithLin<Scalar>(
      last_state_t_ns, r.T_w_i_0, r.v_w_0, r.bg, r.ba, true);
  frame_idx[last_state_t_ns] = frame_count++;

  marg_data.order.abs_order_map[last_state_t_ns] = std::make_pair(0, POSE_VEL_BIAS_SIZE);
  marg_data.order.total_size = POSE_VEL_BIAS_SIZE;
  marg_data.order.items = 1;

  initialized = true;

  std::cout << "[VINS init] replay t_0: T_w_i.t=" << r.T_w_i_0.translation().transpose()
            << " v=" << r.v_w_0.transpose() << std::endl;

  // --- 4. 重放第一帧的 observation (走 measure 的正常流程, 但 meas=null)
  //       以及后续所有帧
  in_replay_ = true;
  bool replay_ok = true;
  // 第一帧: 需要处理它自己的 landmark 观测 (初始化静态 init 里没做这个)
  // 调 measure(first.opt_flow, nullptr) 让它走正常 keypoint/triangulation 路径
  if (!measure(first.opt_flow, nullptr)) {
    std::cout << "[VINS init] replay failed at first frame" << std::endl;
    replay_ok = false;
  }

  // 后续帧
  for (size_t i = 1; i < buf.size() && replay_ok; ++i) {
    const auto& e = buf[i];
    if (!measure(e.opt_flow, e.meas)) {
      std::cout << "[VINS init] replay failed at frame " << i << std::endl;
      replay_ok = false;
      break;
    }
  }
  in_replay_ = false;

  return replay_ok;
}

// -----------------------------------------------------------------------------
// applyVinsInitResult —— VINS 初始化成功后把 bg 注入最新的 frame_state
//
// 核心约束:
//   - 已被 BA 线性化 (isLinearized=true) 的 state 是 FEJ marg prior 的锚点,
//     不能换构造,也不能用 applyInc 改 bg (会破坏 marg prior 一致性)
//   - **只改最新 frame_state (非 linearized) 的 bg**,通过 applyInc(0..0, δbg, 0)
//     这是最安全的注入方式. 下一帧的预积分会用这个新 bg 做 bias 线性化点.
//
// 为什么不强推 pose/velocity?
//   VINS 收敛时 BA 已经跑了 25+ 帧,pose/vel 已经收敛到很好的值
//   强推会跟 marg prior 冲突,得不偿失. bg 是 bias prior 最弱的那维,安全.
// -----------------------------------------------------------------------------
template <class Scalar_>
void SqrtKeypointVioEstimator<Scalar_>::applyVinsInitResult(
    const typename VioInitializer<Scalar>::Result& r) {
  if (frame_states.empty()) return;

  // 找最新未 linearized 的 state
  auto it = frame_states.rbegin();
  for (; it != frame_states.rend(); ++it) {
    if (!it->second.isLinearized()) break;
  }
  if (it == frame_states.rend()) {
    std::cout << "[VINS init] all states linearized, skip bg inject" << std::endl;
    return;
  }

  // 构造 15 维增量, 只在 bg 槽 (index 9-11) 填差值
  //   state inc 顺序: [trans(3), rot(3), vel(3), bg(3), ba(3)]
  using VecNBias = Eigen::Matrix<Scalar, POSE_VEL_BIAS_SIZE, 1>;
  VecNBias inc = VecNBias::Zero();
  const Vec3 curr_bg = it->second.getState().bias_gyro;
  inc.template segment<3>(9) = r.bg - curr_bg;

  it->second.applyInc(inc);
  std::cout << "[VINS init] bg injected at frame t_ns=" << it->first
            << "  δbg=" << inc.template segment<3>(9).transpose() << std::endl;
}

template <class Scalar_>
void SqrtKeypointVioEstimator<Scalar_>::initialize(int64_t t_ns, const Sophus::SE3d& T_w_i,
                                                   const Eigen::Vector3d& vel_w_i, const Eigen::Vector3d& bg,
                                                   const Eigen::Vector3d& ba) {
  initialized = true;
  T_w_i_init = T_w_i.cast<Scalar>();

  last_state_t_ns = t_ns;
  imu_meas[t_ns] = IntegratedImuMeasurement<Scalar>(t_ns, bg.cast<Scalar>(), ba.cast<Scalar>());
  frame_states[t_ns] = PoseVelBiasStateWithLin<Scalar>(t_ns, T_w_i_init, vel_w_i.cast<Scalar>(), bg.cast<Scalar>(),
                                                       ba.cast<Scalar>(), true);
  frame_idx[t_ns] = frame_count++;

  marg_data.order.abs_order_map[t_ns] = std::make_pair(0, POSE_VEL_BIAS_SIZE);
  marg_data.order.total_size = POSE_VEL_BIAS_SIZE;
  marg_data.order.items = 1;

  nullspace_marg_data.order = marg_data.order;

  initialize(bg, ba);
}

// 零初值版 initialize：起一个 processing_thread 消费 vision/imu 队列。
//        这个 lambda 就是 **后端处理线程的主体**：
//          1. 阻塞 pop vision_data_queue 拿一帧光流结果
//          2. 累积 IMU 预积分到这一帧时刻
//          3. 调 measure() 跑完整的 VIO 流水线
//        收到 nullptr (sentinel) 退出。schedule_reset 为 true 时先 resetState。
template <class Scalar_>
void SqrtKeypointVioEstimator<Scalar_>::initialize(const Eigen::Vector3d& bg_, const Eigen::Vector3d& ba_) {
  Vec3 bg_init = bg_.cast<Scalar>();
  Vec3 ba_init = ba_.cast<Scalar>();

  auto proc_func = [&, bg = bg_init, ba = ba_init] {
    typename IntegratedImuMeasurement<Scalar>::Ptr meas;

    const Vec3 accel_cov = calib.dicrete_time_accel_noise_std().array().square();
    const Vec3 gyro_cov = calib.dicrete_time_gyro_noise_std().array().square();

    typename ImuData<Scalar>::Ptr data = popFromImuDataQueue();

    bool run = data != nullptr;  // End VIO otherwise
    if (run) {
      data->accel = calib.calib_accel_bias.getCalibrated(data->accel);
      data->gyro = calib.calib_gyro_bias.getCalibrated(data->gyro);
    }

    while (run) {
      bool reset_performed = schedule_reset;
      if (reset_performed) {
        bool exit_requested = resetState(meas);
        if (exit_requested) break;
      }

      vision_data_queue.pop(curr_frame);

      if (config.vio_enforce_realtime) {
        // drop current frame if another frame is already in the queue.
        while (!vision_data_queue.empty()) vision_data_queue.pop(curr_frame);
      }

      if (curr_frame == nullptr) break;
      curr_frame->input_images->addTime("backend_keypoints_received");
      curr_frame->input_images->state_reset = reset_performed;

      // Correct camera time offset
      // curr_frame->t_ns += calib.cam_time_offset_ns;

      if (out_vis_queue) {
        visual_data = std::make_shared<VioVisualizationData>();
        visual_data->t_ns = curr_frame->t_ns;
      }

      if (!initialized) {
        while (data->t_ns < curr_frame->t_ns) {
          data = popFromImuDataQueue();
          if (!data) break;
          data->accel = calib.calib_accel_bias.getCalibrated(data->accel);
          data->gyro = calib.calib_gyro_bias.getCalibrated(data->gyro);
          // std::cout << "Skipping IMU data.." << std::endl;
        }

        Vec3 vel_w_i_init;
        vel_w_i_init.setZero();

        T_w_i_init.translation().setZero();
        T_w_i_init.setQuaternion(Eigen::Quaternion<Scalar>::FromTwoVectors(data->accel, Vec3::UnitZ()));

        last_state_t_ns = curr_frame->t_ns;
        imu_meas[last_state_t_ns] = IntegratedImuMeasurement<Scalar>(last_state_t_ns, bg, ba);
        frame_states[last_state_t_ns] =
            PoseVelBiasStateWithLin<Scalar>(last_state_t_ns, T_w_i_init, vel_w_i_init, bg, ba, true);
        frame_idx[last_state_t_ns] = frame_count++;

        marg_data.order.abs_order_map[last_state_t_ns] = std::make_pair(0, POSE_VEL_BIAS_SIZE);
        marg_data.order.total_size = POSE_VEL_BIAS_SIZE;
        marg_data.order.items = 1;

        std::cout << "Setting up filter: t_ns " << last_state_t_ns << std::endl;
        std::cout << "T_w_i\n" << T_w_i_init.matrix() << std::endl;
        std::cout << "vel_w_i " << vel_w_i_init.transpose() << std::endl;

        if (config.vio_debug || config.vio_extended_logging) {
          logMargNullspace();
        }

        initialized = true;
      }

      if (prev_frame) {
        // preintegrate measurements

        auto last_state = frame_states.at(last_state_t_ns);

        meas = std::make_shared<IntegratedImuMeasurement<Scalar>>(prev_frame->t_ns, last_state.getState().bias_gyro,
                                                                  last_state.getState().bias_accel);

        BASALT_ASSERT_MSG(prev_frame->t_ns != curr_frame->t_ns,
                          "duplicate frame timestamps?! zero time delta leads "
                          "to invalid IMU integration.");

        BASALT_ASSERT_MSG(prev_frame->t_ns < curr_frame->t_ns,
                          "frame timestamps not monotonically increasing?! "
                          "are we going 88mph and inside a delorean?");

        while (data->t_ns <= prev_frame->t_ns) {
          data = popFromImuDataQueue();
          if (!data) break;
          data->accel = calib.calib_accel_bias.getCalibrated(data->accel);
          data->gyro = calib.calib_gyro_bias.getCalibrated(data->gyro);
        }

        while (data->t_ns <= curr_frame->t_ns) {
          meas->integrate(*data, accel_cov, gyro_cov);
          data = popFromImuDataQueue();
          if (!data) break;
          data->accel = calib.calib_accel_bias.getCalibrated(data->accel);
          data->gyro = calib.calib_gyro_bias.getCalibrated(data->gyro);
        }

        if (meas->get_start_t_ns() + meas->get_dt_ns() < curr_frame->t_ns) {
          if (!data.get()) break;
          int64_t tmp = data->t_ns;
          data->t_ns = curr_frame->t_ns;
          meas->integrate(*data, accel_cov, gyro_cov);
          data->t_ns = tmp;
        }
      }

      bool success = measure(curr_frame, meas);
      if (!success) {
        std::cerr << "Fatal failure in optimization, resetting state" << std::endl;
        std::cerr << "Please report this issue with a reproducible example" << std::endl;
        schedule_reset = true;
        if (out_state_queue) {  // If optimization fails, push an empty state to the output queue
          auto data = std::make_shared<PoseVelBiasState<double>>();
          data->t_ns = curr_frame->t_ns;
          data->input_images = curr_frame->input_images;
          data->input_images->addTime("backend_state_pushed");
          out_state_queue->push(data);
        }
        continue;
      }

      prev_frame = curr_frame;
    }

    if (out_vis_queue) out_vis_queue->push(nullptr);
    if (out_marg_queue) out_marg_queue->push(nullptr);
    if (out_state_queue) out_state_queue->push(nullptr);

    finished = true;

    std::cout << "Finished VIOFilter " << std::endl;
  };

  processing_thread = std::make_shared<std::thread>(proc_func);
}

// 外部喂数据入口（线程安全，tbb concurrent queue）
//   - addIMUToQueue : 由 IMU 线程调用（vio.cpp::feed_imu_thread 或 ROS 回调）。始终 double 精度进入。
//   - addVisionToQueue: 由前端 OpticalFlow 调用 (opt_flow->output_queue = &vio->vision_data_queue)。
//   消费侧：processing_thread 里的 proc_func 通过 popFromImuDataQueue / vision_data_queue.pop 取出。
template <class Scalar_>
void SqrtKeypointVioEstimator<Scalar_>::addIMUToQueue(const ImuData<double>::Ptr& data) {
  imu_data_queue.emplace(data);
}

template <class Scalar_>
void SqrtKeypointVioEstimator<Scalar_>::addVisionToQueue(const OpticalFlowResult::Ptr& data) {
  vision_data_queue.push(data);
}

template <class Scalar_>
typename ImuData<Scalar_>::Ptr SqrtKeypointVioEstimator<Scalar_>::popFromImuDataQueue() {
  ImuData<double>::Ptr data;
  imu_data_queue.pop(data);

  if constexpr (std::is_same_v<Scalar, double>) {
    return data;
  } else {
    typename ImuData<Scalar>::Ptr data2;
    if (data) {
      data2.reset(new ImuData<Scalar>);
      *data2 = data->cast<Scalar>();
    }
    return data2;
  }
}

// ★ 每帧核心流程 ★（~280 行）
//        这个函数是"每来一帧图像/IMU 对，后端做的全部事情"。调用顺序：
//          1. 用 IMU 预积分预测当前帧的 state（T_w_i / v / bias）→ frame_states
//          2. 把前端追踪到的 observation 挂到 LandmarkDatabase 里对应的 landmark
//          3. 对未追踪到 host kf 的 obs，尝试 triangulate 补 landmark
//          4. 判断是否升级成关键帧（kf 判据：追踪点数比例、位移、旋转角等）
//          5. 调 optimize_and_marg() 跑 LM + 边缘化
//          6. 把当前 pose push 到 out_state_queue（给外部 UI/consumer）
//
//        返回 false 表示 pipeline 要终止（sentinel 或失败）。
template <class Scalar_>
bool SqrtKeypointVioEstimator<Scalar_>::measure(const OpticalFlowResult::Ptr& opt_flow_meas,
                                                const typename IntegratedImuMeasurement<Scalar>::Ptr& meas) {
  stats_sums_.add("frame_id", opt_flow_meas->t_ns).format("none");
  Timer t_total;

  if (meas.get()) {
    BASALT_ASSERT(frame_states[last_state_t_ns].getState().t_ns == meas->get_start_t_ns());
    BASALT_ASSERT(opt_flow_meas->t_ns == meas->get_dt_ns() + meas->get_start_t_ns());
    BASALT_ASSERT(meas->get_dt_ns() > 0);

    PoseVelBiasState<Scalar> next_state = frame_states.at(last_state_t_ns).getState();

    meas->predictState(frame_states.at(last_state_t_ns).getState(), g, next_state);

    last_state_t_ns = opt_flow_meas->t_ns;
    next_state.t_ns = opt_flow_meas->t_ns;

    frame_states[last_state_t_ns] = PoseVelBiasStateWithLin<Scalar>(next_state);
    frame_idx[last_state_t_ns] = frame_count++;

    imu_meas[meas->get_start_t_ns()] = *meas;
  }

  // save results
  prev_opt_flow_res[opt_flow_meas->t_ns] = opt_flow_meas;

  // Make new residual for existing keypoints
  int NUM_CAMS = opt_flow_meas->keypoints.size();
  std::vector<int> connected(NUM_CAMS, 0);
  std::map<int64_t, int> num_points_connected;
  std::vector<std::unordered_set<int>> unconnected_obs(NUM_CAMS);
  for (int i = 0; i < NUM_CAMS; i++) {
    TimeCamId tcid_target(opt_flow_meas->t_ns, i);

    for (const auto& kv_obs : opt_flow_meas->keypoints[i]) {
      int kpt_id = kv_obs.first;

      if (lmdb.landmarkExists(kpt_id)) {
        const TimeCamId& tcid_host = lmdb.getLandmark(kpt_id).host_kf_id;

        KeypointObservation<Scalar> kobs;
        kobs.kpt_id = kpt_id;
        kobs.pos = kv_obs.second.translation().cast<Scalar>();

        lmdb.addObservation(tcid_target, kobs);
        // obs[tcid_host][tcid_target].push_back(kobs);

        if (num_points_connected.count(tcid_host.frame_id) == 0) {
          num_points_connected[tcid_host.frame_id] = 0;
        }
        num_points_connected[tcid_host.frame_id]++;

        connected[i]++;
      } else {
        unconnected_obs[i].emplace(kpt_id);
      }
    }
  }

  // -------- KF 插入判据 --------
  // 1. 共视比 (Basalt 原, 捕捉视角变化)
  const Scalar feat_ratio =
      Scalar(connected[0]) / (connected[0] + unconnected_obs[0].size());
  bool want_kf = (feat_ratio < Scalar(config.vio_new_kf_keypoints_thresh));

  // 2-4. 新增 OR 判据 (阈值 > 0 启用)
  //   任一满足即标 want_kf, 最终还要通过 min_frames_after_kf 冷却
  if (!kf_ids.empty()) {
    int64_t last_kf_t = *kf_ids.rbegin();
    SE3 T_w_i_last = getPoseStateWithLin(last_kf_t).getPose();
    SE3 T_w_i_curr = getPoseStateWithLin(last_state_t_ns).getPose();
    SE3 T_rel = T_w_i_last.inverse() * T_w_i_curr;

    // 2. IMU 累积 rotation (文旅: 抬头看壁画; 户外: 快速甩头)
    if (config.vio_kf_imu_rot_thresh_deg > 0) {
      double rot_deg = T_rel.so3().log().norm() * 180.0 / M_PI;
      if (rot_deg > config.vio_kf_imu_rot_thresh_deg) want_kf = true;
    }
    // 3. IMU 累积 translation (文旅: 凑近看展品; 户外: 远景走直线)
    if (config.vio_kf_imu_trans_thresh_m > 0) {
      if (T_rel.translation().norm() > config.vio_kf_imu_trans_thresh_m) want_kf = true;
    }

    // 4. 平均 feature 视差 (VINS-Mono 启发, 捕捉三角化精度需求)
    if (config.vio_kf_parallax_thresh_px > 0) {
      auto it_last_kf = prev_opt_flow_res.find(last_kf_t);
      if (it_last_kf != prev_opt_flow_res.end()) {
        const auto& last_kps = it_last_kf->second->keypoints[0];
        const auto& curr_kps = opt_flow_meas->keypoints[0];
        double sum_parallax = 0;
        int n = 0;
        for (const auto& [kp_id, curr_kp] : curr_kps) {
          auto itlk = last_kps.find(kp_id);
          if (itlk == last_kps.end()) continue;
          Eigen::Vector2f d = curr_kp.translation() - itlk->second.translation();
          sum_parallax += d.norm();
          n++;
        }
        if (n > 0 && (sum_parallax / n) > config.vio_kf_parallax_thresh_px) want_kf = true;
      }
    }
  }

  // 冷却门: 距上个 KF 至少 min_frames_after_kf 帧
  if (want_kf && frames_after_kf > config.vio_min_frames_after_kf) take_kf = true;

  if (config.vio_debug) {
    for (int i = 0; i < NUM_CAMS; i++) {
      std::cout << "connected[" << i << "] = " << connected[i] << ", "
                << "unconnected[" << i << "] =" << unconnected_obs[i].size() << std::endl;
    }
  }

  if (take_ltkf) {
    if (!kf_ids.empty()) {  // Move newest kf to ltkfs
      auto last_kf_it = std::prev(kf_ids.end());
      ltkfs.emplace(*last_kf_it);
      kf_ids.erase(last_kf_it);
    }
    take_ltkf = false;
  }

  if (take_kf) {
    // Triangulate new points from one of the observations (with sufficient
    // baseline) and make keyframe
    take_kf = false;
    frames_after_kf = 0;
    kf_ids.emplace(last_state_t_ns);
    if (visual_data) visual_data->keyframed_idx[last_state_t_ns] = frame_idx.at(last_state_t_ns);

    int num_points_added = 0;
    for (int i = 0; i < NUM_CAMS; i++) {
      TimeCamId tcidl(opt_flow_meas->t_ns, i);

      for (int lm_id : unconnected_obs[i]) {
        if (lmdb.landmarkExists(lm_id)) continue;
        // Find all observations
        std::map<TimeCamId, KeypointObservation<Scalar>> kp_obs;

        for (const auto& kv : prev_opt_flow_res) {
          for (size_t k = 0; k < kv.second->keypoints.size(); k++) {
            auto it = kv.second->keypoints[k].find(lm_id);
            if (it != kv.second->keypoints[k].end()) {
              TimeCamId tcido(kv.first, k);

              KeypointObservation<Scalar> kobs;
              kobs.kpt_id = lm_id;
              kobs.pos = it->second.translation().template cast<Scalar>();

              // obs[tcidl][tcido].push_back(kobs);
              kp_obs[tcido] = kobs;
            }
          }
        }

        // triangulate
        bool valid_kp = false;
        const Scalar min_triang_distance2 = config.vio_min_triangulation_dist * config.vio_min_triangulation_dist;
        for (const auto& kv_obs : kp_obs) {
          if (valid_kp) break;
          TimeCamId tcido = kv_obs.first;

          const Vec2 p0 = opt_flow_meas->keypoints.at(i).at(lm_id).translation().cast<Scalar>();
          const Vec2 p1 = prev_opt_flow_res[tcido.frame_id]
                              ->keypoints[tcido.cam_id]
                              .at(lm_id)
                              .translation()
                              .template cast<Scalar>();

          Vec4 p0_3d, p1_3d;
          bool valid1 = calib.intrinsics[i].unproject(p0, p0_3d);
          bool valid2 = calib.intrinsics[tcido.cam_id].unproject(p1, p1_3d);
          if (!valid1 || !valid2) continue;

          SE3 T_i0_i1 =
              getPoseStateWithLin(tcidl.frame_id).getPose().inverse() * getPoseStateWithLin(tcido.frame_id).getPose();
          SE3 T_0_1 = calib.T_i_c[i].inverse() * T_i0_i1 * calib.T_i_c[tcido.cam_id];

          if (T_0_1.translation().squaredNorm() < min_triang_distance2) continue;

          Vec4 p0_triangulated = triangulate(p0_3d.template head<3>(), p1_3d.template head<3>(), T_0_1);

          if (p0_triangulated.array().isFinite().all() && p0_triangulated[3] > 0 && p0_triangulated[3] < 3.0) {
            Landmark<Scalar> lm_pos;
            lm_pos.host_kf_id = tcidl;
            lm_pos.direction = StereographicParam<Scalar>::project(p0_triangulated);
            lm_pos.inv_dist = p0_triangulated[3];
            lmdb.addLandmark(lm_id, lm_pos);

            num_points_added++;
            valid_kp = true;
          }
        }

        if (valid_kp) {
          for (const auto& kv_obs : kp_obs) {
            lmdb.addObservation(kv_obs.first, kv_obs.second);
          }
        }
      }
    }

    num_points_kf[opt_flow_meas->t_ns] = num_points_added;
  } else {
    frames_after_kf++;
  }

  std::unordered_set<KeypointId> lost_landmaks;
  if (config.vio_marg_lost_landmarks) {
    for (const auto& kv : lmdb.getLandmarks()) {
      bool connected = false;
      for (auto& keypoint : opt_flow_meas->keypoints) {
        if (keypoint.count(kv.first) > 0) connected = true;
      }
      if (!connected) {
        lost_landmaks.emplace(kv.first);
      }
    }
  }
  opt_flow_meas->input_images->addTime("backend_observations_processed");

  // ============================================================================
  // VINS-Mono 式动态初始化 (P2.3 终极版) — 缓冲 + 重置 + 重放
  // ----------------------------------------------------------------------------
  //   流程:
  //     COLLECTING: BA 照常跑 (保 marg invariant), 同时 buffer (opt_flow, meas)
  //                 tracker 跑视觉 pose, VioInitializer 收集
  //     SUCCESS   : 触发 performVinsReplay:
  //                   1) 清空全部状态 (frame_states/poses, imu_meas, lmdb, marg_data)
  //                   2) 用 r.T_w_i_0, r.v_w_0, r.bg 塞 t_0
  //                   3) 遍历 buffer 调 measure() 重放 (此时 ALIGNED, 走正常路径)
  //                 相当于把 Basalt 从头 "按正确 bg/g/v 重跑一遍"
  //     超时      : STATIC_FALLBACK, 清 buffer, 让 Basalt 原生流程继续
  //
  //   与 P2.2 (非阻塞 bg-only) 的本质差别:
  //     - P2.2: 丢掉 r.T_w_i_0 / r.v_0 / r.g_w, 只注入 bg
  //     - P2.3: 五个量全用,等价于 VINS-Mono 本家的做法 (重放成本换完整修正)
  // ============================================================================
  if (!in_replay_ && init_state_ == InitState::COLLECTING && vins_init_ && vis_tracker_) {
    ++frames_since_init_start_;
    if (frames_since_init_start_ == 1) {
      vinit_wall_start_ns_ =
          std::chrono::steady_clock::now().time_since_epoch().count();
      vinit_data_start_ns_ = opt_flow_meas->t_ns;
    }

    // Buffer 当前帧 (meas 可能为 null — 第一帧)
    VinitReplayEntry entry;
    entry.opt_flow = opt_flow_meas;
    entry.meas = meas ? std::make_shared<IntegratedImuMeasurement<Scalar>>(*meas) : nullptr;
    vinit_replay_buffer_.push_back(entry);

    auto tr_out = vis_tracker_->addFrame(opt_flow_meas);
    if (tr_out.ok && meas) {
      auto imu_copy = std::make_shared<IntegratedImuMeasurement<Scalar>>(*meas);
      auto st = vins_init_->addFrame(opt_flow_meas->t_ns, tr_out.T_c0_curr,
                                      tr_out.avg_parallax_px, imu_copy);
      if (st == VioInitializer<Scalar>::Status::SUCCESS) {
        const auto& r = vins_init_->getResult();
        const double data_s = double(opt_flow_meas->t_ns - vinit_data_start_ns_) * 1e-9;
        std::cout << "[VINS init] aligned at frame " << frames_since_init_start_
                  << "  data_time=" << data_s << "s"
                  << "  bg=[" << r.bg.transpose() << "]  |g|=" << r.g_w.norm()
                  << "  replaying " << vinit_replay_buffer_.size() << " frames..."
                  << std::endl;
        const int64_t t_replay_start =
            std::chrono::steady_clock::now().time_since_epoch().count();
        bool ok = performVinsReplay(r);
        if (ok) {
          init_state_ = InitState::ALIGNED;
          vinit_replay_buffer_.clear();
          const int64_t t_end =
              std::chrono::steady_clock::now().time_since_epoch().count();
          const double wall_total_ms = double(t_end - vinit_wall_start_ns_) * 1e-6;
          const double replay_ms = double(t_end - t_replay_start) * 1e-6;
          std::cout << "[VINS init] replay complete, state ALIGNED"
                    << "  (wall_total=" << wall_total_ms << "ms, "
                    << "replay=" << replay_ms << "ms, "
                    << "data_time=" << data_s << "s)" << std::endl;
          return true;  // 本帧已在 replay 中处理
        } else {
          std::cout << "[VINS init] replay FAILED, fallback to static" << std::endl;
          init_state_ = InitState::STATIC_FALLBACK;
          vinit_replay_buffer_.clear();
          // 不 return: 本帧已经被普通路径跑过 BA, 已经在 state 里, 继续后续流程
        }
      }
    }

    if (init_state_ == InitState::COLLECTING &&
        frames_since_init_start_ >= max_init_frames_) {
      init_state_ = InitState::STATIC_FALLBACK;
      vinit_replay_buffer_.clear();
      const int64_t t_end =
          std::chrono::steady_clock::now().time_since_epoch().count();
      const double wall_ms = double(t_end - vinit_wall_start_ns_) * 1e-6;
      const double data_s =
          double(opt_flow_meas->t_ns - vinit_data_start_ns_) * 1e-9;
      std::cout << "[VINS init] fallback to static init after "
                << frames_since_init_start_ << " frames"
                << "  (wall=" << wall_ms << "ms, data_time=" << data_s << "s)"
                << std::endl;
    }
  }

  bool success = optimize_and_marg(num_points_connected, lost_landmaks);
  if (!success) return false;

  size_t num_cams = opt_flow_meas->keypoints.size();
  bool features_ext = opt_flow_meas->input_images->stats.enabled_exts.has_pose_features;
  bool avg_depth_needed =
      opt_flow_depth_guess_queue && config.optical_flow_matching_guess_type == MatchingGuessType::REPROJ_AVG_DEPTH;

  using Projections = std::vector<Eigen::aligned_vector<Eigen::Vector4d>>;
  std::shared_ptr<Projections> projections = nullptr;
  if (features_ext || out_vis_queue || avg_depth_needed) {
    projections = std::make_shared<Projections>(num_cams);
    computeProjections(*projections, last_state_t_ns);
  }

  if (out_state_queue) {
    PoseVelBiasStateWithLin p = frame_states.at(last_state_t_ns);

    typename PoseVelBiasState<double>::Ptr data(new PoseVelBiasState<double>(p.getState().template cast<double>()));

    data->input_images = opt_flow_meas->input_images;

    if (avg_depth_needed) {
      double avg_invdepth = 0;
      double num_features = 0;
      for (const auto& cam_projs : *projections) {
        for (const Eigen::Vector4d& v : cam_projs) avg_invdepth += v.z();
        num_features += cam_projs.size();
      }

      bool valid = avg_invdepth > 0 && num_features > 0;
      float default_depth = config.optical_flow_matching_default_depth;
      double avg_depth = valid ? num_features / avg_invdepth : default_depth;

      if (opt_flow_depth_guess_queue) opt_flow_depth_guess_queue->push(avg_depth);
    }

    if (features_ext) {
      for (size_t i = 0; i < num_cams; i++) {
        for (const Eigen::Vector4d& v : projections->at(i)) {
          vit::PoseFeature lm = {};
          lm.id = v.w();
          lm.u = v.x();
          lm.v = v.y();
          lm.depth = v.z();
          data->input_images->stats.addFeature(i, lm);
        }
      }
    }
    curr_frame->input_images->addTime("backend_state_pushed");
    if (out_state_queue) out_state_queue->push(data);
    if (opt_flow_state_queue) opt_flow_state_queue->push(data);
  }

  bool lm_bundle_needed = opt_flow_lm_bundle_queue && config.optical_flow_recall_enable;
  if (lm_bundle_needed) {
    LandmarkBundle::Ptr lmb = std::make_shared<LandmarkBundle>();
    lmb->ts = last_state_t_ns;
    for (const auto& [lmid, lm] : lmdb.getLandmarks()) {
      if (frame_poses.count(lm.host_kf_id.frame_id) == 0) continue;
      SE3 T_w_i = frame_poses.at(lm.host_kf_id.frame_id).getPose();
      SE3 T_i_c = calib.T_i_c[lm.host_kf_id.cam_id];
      SE3 T_w_c = T_w_i * T_i_c;

      Vec4 pt_c = StereographicParam<Scalar>::unproject(lm.direction);
      pt_c *= 1 / lm.inv_dist;  // scale by depth
      pt_c[3] = 1;

      Vec4 pt_w = T_w_c * pt_c;
      lmb->lmids.emplace_back(lmid);
      lmb->lms.emplace_back(pt_w.template cast<float>());
    }
    opt_flow_lm_bundle_queue->push(lmb);
  }

  if (out_vis_queue) {
    for (const auto& [ts, p] : frame_states) visual_data->states[ts] = p.getState().T_w_i.template cast<double>();

    for (const auto& [ts, pstate] : frame_poses) {
      auto& frames = kf_ids.count(ts) ? visual_data->frames : visual_data->ltframes;
      frames[ts] = pstate.getPose().template cast<double>();
    }

    visual_data->frame_idx = frame_idx;

    get_current_points(visual_data->points, visual_data->point_ids);

    visual_data->projections = projections;

    visual_data->opt_flow_res = prev_opt_flow_res[last_state_t_ns];

    out_vis_queue->push(visual_data);
  }

  last_processed_t_ns = last_state_t_ns;

  stats_sums_.add("measure", t_total.elapsed()).format("ms");

  return true;
}

template <class Scalar_>
void SqrtKeypointVioEstimator<Scalar_>::logMargNullspace() {
  nullspace_marg_data.order = marg_data.order;
  if (config.vio_debug) {
    std::cout << "======== Marg nullspace ==========" << std::endl;
    stats_sums_.add("marg_ns", checkMargNullspace());
    std::cout << "=================================" << std::endl;
  } else {
    stats_sums_.add("marg_ns", checkMargNullspace());
  }
  stats_sums_.add("marg_ev", checkMargEigenvalues());
}

// 调试辅助：验证边缘化先验是否保留了应有的 gauge freedom (不可观方向)。
//   VIO 的 4 维零空间 = 全局 xyz 平移 + yaw（重力使 roll/pitch 可观）。
//   - checkMargNullspace : 在构造的 "单位零空间扰动" 上评估 marg_data 的能量，应接近 0。
//   - checkMargEigenvalues: 直接算 marg Hessian 最小特征值，诊断 FEJ 是否把零空间锁对了。
//   二者都写进 stats_sums_，调参/回归时看曲线，不参与优化本身。
template <class Scalar_>
Eigen::VectorXd SqrtKeypointVioEstimator<Scalar_>::checkMargNullspace() const {
  return checkNullspace(nullspace_marg_data, frame_states, frame_poses, config.vio_debug);
}

template <class Scalar_>
Eigen::VectorXd SqrtKeypointVioEstimator<Scalar_>::checkMargEigenvalues() const {
  return checkEigenvalues(nullspace_marg_data, false);
}

template <class Scalar>
bool SqrtKeypointVioEstimator<Scalar>::show_uimat(UIMAT m) const {
  UIMAT showed = prev_opt_flow_res.at(last_state_t_ns)->input_images->show_uimat;

  bool show_none = showed == UIMAT::NONE;
  if (show_none) return false;

  bool ui_enabled = out_vis_queue != nullptr;
  bool show_all = showed == UIMAT::ALL;
  bool show_this = showed == m;
  bool res = ui_enabled && (show_all || show_this);
  return res;
}

// ★ 边缘化（~500 行）
//        滑窗溢出时把老的 frame_states / frame_poses 从活跃变量移到 marg prior。
//        不丢信息：被 marg 的状态的残差贡献被累积到 marg_data (L, b, sqrt-form)。
//        FEJ 关键：哪些变量参与 marg prior 的 Jacobian 计算？必须用它们**第一次被 marg 时**
//        的估计值作线性化点，不能用当前迭代值 —— 否则污染不可观测方向（见 marg_helper.cpp）。
//
//        具体步骤：
//          1. 挑要 marg 的 state 和 pose (states_to_remove / poses_to_marg)
//          2. 把它们相关的 landmarks 分类：
//             - 还能被其他活跃 kf 看到的：保留，host_kf 迁移到活跃 kf
//             - 失去 host 或观测太少：一起 marg
//          3. 构建 marg system (L_pre, b_pre) ⊕ 当前残差 → 调 MargHelper 做 QR 消元
//          4. 更新 marg_data (L, b) 为新的 sqrt-form 信息
//          5. 从 frame_states / frame_poses / lmdb 里移除被 marg 的变量
//
//        Long-term keyframes (ltkfs) 机制：少数老 kf 不被 marg 掉，长时间锚定防 drift。
template <class Scalar_>
bool SqrtKeypointVioEstimator<Scalar_>::marginalize(const std::map<int64_t, int>& num_points_connected,
                                                    const std::unordered_set<KeypointId>& lost_landmaks) {
  if (!opt_started) {
    curr_frame->input_images->addTime("backend_marginalization_ended");
    return true;
  }

  Timer t_total;

  if (frame_poses.size() > ltkfs.size() + max_kfs || frame_states.size() >= max_states) {
    // Marginalize

    const int states_to_remove = frame_states.size() - max_states + 1;

    auto it = frame_states.cbegin();
    for (int i = 0; i < states_to_remove; i++) it++;
    int64_t last_state_to_marg = it->first;

    AbsOrderMap aom;

    // remove all frame_poses that are not kfs
    std::set<int64_t> poses_to_marg;
    for (const auto& kv : frame_poses) {
      aom.abs_order_map[kv.first] = std::make_pair(aom.total_size, POSE_SIZE);

      if (kf_ids.count(kv.first) == 0 && ltkfs.count(kv.first) == 0) poses_to_marg.emplace(kv.first);

      // Check that we have the same order as marginalization
      BASALT_ASSERT(marg_data.order.abs_order_map.at(kv.first) == aom.abs_order_map.at(kv.first));

      aom.total_size += POSE_SIZE;
      aom.items++;
    }

    std::set<int64_t> states_to_marg_vel_bias;
    std::set<int64_t> states_to_marg_all;
    for (const auto& kv : frame_states) {
      if (kv.first > last_state_to_marg) break;

      if (kv.first != last_state_to_marg) {
        if (kf_ids.count(kv.first) > 0 || ltkfs.count(kv.first) > 0) {
          states_to_marg_vel_bias.emplace(kv.first);
        } else {
          states_to_marg_all.emplace(kv.first);
        }
      }

      aom.abs_order_map[kv.first] = std::make_pair(aom.total_size, POSE_VEL_BIAS_SIZE);

      // Check that we have the same order as marginalization
      if (aom.items < marg_data.order.abs_order_map.size())
        BASALT_ASSERT(marg_data.order.abs_order_map.at(kv.first) == aom.abs_order_map.at(kv.first));

      aom.total_size += POSE_VEL_BIAS_SIZE;
      aom.items++;
    }

    auto kf_ids_all = kf_ids;
    std::set<int64_t> kfs_to_marg;
    while (kf_ids.size() > max_kfs && !states_to_marg_vel_bias.empty()) {
      int64_t id_to_marg = -1;

      if (config.vio_kf_marg_criteria == KeyframeMargCriteria::KF_MARG_FORWARD_VECTOR) {
        // TODO: With feature recall enabled, we needed a better marginalization
        // criteria since "unconnected observations" is now not always something
        // bad because they can be reconnected. The KF_MARG_FORWARD_VECTOR
        // criteria tries to keep keyframes with forward vectors as spread as
        // possible but it is just a basic approach. A more complete approach
        // should also prioritize keyframes that: are older, have more features,
        // have better quality features.
        if (kf_ids.size() > 2 && id_to_marg < 0) {
          std::set<int64_t> all_kfs = ltkfs;
          all_kfs.insert(kf_ids.begin(), kf_ids.end());

          // Do not account for the two most recent frames
          auto last1 = std::prev(kf_ids.end(), 2);
          auto last2 = std::prev(all_kfs.end(), 2);
          Scalar min_score = std::numeric_limits<Scalar>::max();
          int64_t min_score_id = -1;

          auto get_forward_vector2d = [&](int64_t ts) -> Vec2 {
            SE3 T_w_i = frame_poses.at(ts).getPose();
            SE3 T_w_c0 = T_w_i * calib.T_i_c[0];
            Vec3 fwd3d = T_w_c0.so3() * Vec3{0, 0, 1};
            Vec2 fwd2d = fwd3d.template head<2>();
            return fwd2d;
          };

          for (auto it1 = kf_ids.begin(); it1 != last1; ++it1) {
            Vec2 fwd1 = get_forward_vector2d(*it1);
            Scalar score = 0;
            for (auto it2 = all_kfs.begin(); it2 != last2; ++it2) {
              Vec2 fwd2 = get_forward_vector2d(*it2);
              Scalar dot = std::clamp(fwd1.dot(fwd2), Scalar(-1), Scalar(1));  // clamp needed, otherwise acos can fail
              Scalar angle = acos(dot);
              score += angle;
            }

            if (score < min_score) {
              min_score_id = *it1;
              min_score = score;
            }
          }

          id_to_marg = min_score_id;
        }
      } else if (config.vio_kf_marg_criteria == KeyframeMargCriteria::KF_MARG_DEFAULT) {
        // starting from the oldest kf (and skipping the newest 2 kfs), try to
        // find a kf that has less than a small percentage of it's landmarks
        // tracked by the current frame
        if (kf_ids.size() > 2) {
          // Note: size > 2 check is to ensure prev(kf_ids.end(), 2) is valid
          auto end_minus_2 = std::prev(kf_ids.end(), 2);

          for (auto it = kf_ids.begin(); it != end_minus_2; ++it) {
            if (num_points_connected.count(*it) == 0 ||
                (num_points_connected.at(*it) / static_cast<float>(num_points_kf.at(*it)) <
                 config.vio_kf_marg_feature_ratio)) {
              id_to_marg = *it;
              break;
            }
          }
        }

        // Note: This score function is taken from DSO, but it seems to mostly
        // marginalize the oldest keyframe. This may be due to the fact that
        // we don't have as long-lived landmarks, which may change if we ever
        // implement "rediscovering" of lost feature tracks by projecting
        // untracked landmarks into the localized frame.
        if (kf_ids.size() > 2 && id_to_marg < 0) {
          // Note: size > 2 check is to ensure prev(kf_ids.end(), 2) is valid
          auto end_minus_2 = std::prev(kf_ids.end(), 2);

          int64_t last_kf = *kf_ids.crbegin();
          Scalar min_score = std::numeric_limits<Scalar>::max();
          int64_t min_score_id = -1;

          for (auto it1 = kf_ids.begin(); it1 != end_minus_2; ++it1) {
            // small distance to other keyframes --> higher score
            Scalar denom = 0;
            for (auto it2 = kf_ids.begin(); it2 != end_minus_2; ++it2) {
              denom +=
                  1 / ((frame_poses.at(*it1).getPose().translation() - frame_poses.at(*it2).getPose().translation())
                           .norm() +
                       Scalar(1e-5));
            }

            // small distance to latest kf --> lower score
            Scalar score = std::sqrt((frame_poses.at(*it1).getPose().translation() -
                                      frame_states.at(last_kf).getState().T_w_i.translation())
                                         .norm()) *
                           denom;

            if (score < min_score) {
              min_score_id = *it1;
              min_score = score;
            }
          }

          id_to_marg = min_score_id;
        }
      } else {
        BASALT_LOG_FATAL("Unexpected marginalization criteria");
      }

      // if no frame was selected, the logic above is faulty
      BASALT_ASSERT(id_to_marg >= 0);

      kfs_to_marg.emplace(id_to_marg);
      poses_to_marg.emplace(id_to_marg);

      kf_ids.erase(id_to_marg);
    }

    //    std::cout << "marg order" << std::endl;
    //    aom.print_order();

    //    std::cout << "marg prior order" << std::endl;
    //    marg_order.print_order();

    if (config.vio_debug) {
      std::cout << "states_to_remove " << states_to_remove << std::endl;
      std::cout << "poses_to_marg.size() " << poses_to_marg.size() << std::endl;
      std::cout << "states_to_marg.size() " << states_to_marg_all.size() << std::endl;
      std::cout << "state_to_marg_vel_bias.size() " << states_to_marg_vel_bias.size() << std::endl;
      std::cout << "kfs_to_marg.size() " << kfs_to_marg.size() << std::endl;
    }

    Timer t_actual_marg;

    size_t asize = aom.total_size;

    bool is_lin_sqrt = isLinearizationSqrt(config.vio_linearization_type);

    MatX Q2Jp_or_H;
    VecX Q2r_or_b;

    {
      Timer t_linearize;

      typename LinearizationBase<Scalar, POSE_SIZE>::Options lqr_options;
      lqr_options.lb_options.huber_parameter = huber_thresh;
      lqr_options.lb_options.obs_std_dev = obs_std_dev;
      lqr_options.linearization_type = config.vio_linearization_type;

      ImuLinData<Scalar> ild = {g, gyro_bias_sqrt_weight, accel_bias_sqrt_weight, {}};

      for (const auto& kv : imu_meas) {
        int64_t start_t = kv.second.get_start_t_ns();
        int64_t end_t = kv.second.get_start_t_ns() + kv.second.get_dt_ns();

        if (aom.abs_order_map.count(start_t) == 0 || aom.abs_order_map.count(end_t) == 0) continue;

        ild.imu_meas[kv.first] = &kv.second;
      }

      std::set<FrameId> fixed_kfs = config.vio_fix_long_term_keyframes ? ltkfs : std::set<FrameId>{};
      auto lqr = LinearizationBase<Scalar, POSE_SIZE>::create(this, aom, lqr_options, &marg_data, &ild, &kfs_to_marg,
                                                              &lost_landmaks, last_state_to_marg, &fixed_kfs);

      lqr->linearizeProblem();

      if (show_uimat(UIMAT::JR_M)) visual_data->getj(UIMAT::JR_M).Jr = lqr->getUILandmarkBlocks();

      lqr->performQR();
      if (show_uimat(UIMAT::JR_M_QR)) visual_data->getj(UIMAT::JR_M_QR).Jr = lqr->getUILandmarkBlocks();

      if (is_lin_sqrt && marg_data.is_sqrt) {
        lqr->get_dense_Q2Jp_Q2r(Q2Jp_or_H, Q2r_or_b);
      } else {
        lqr->get_dense_H_b(Q2Jp_or_H, Q2r_or_b);
      }

      stats_sums_.add("marg_linearize", t_linearize.elapsed()).format("ms");
    }

    //    KeypointVioEstimator::linearizeAbsIMU(
    //        aom, accum.getH(), accum.getB(), imu_error, bg_error, ba_error,
    //        frame_states, imu_meas, gyro_bias_weight, accel_bias_weight, g);
    //    linearizeMargPrior(marg_order, marg_sqrt_H, marg_sqrt_b, aom,
    //    accum.getH(),
    //                       accum.getB(), marg_prior_error);

    // Save marginalization prior.
    //   原逻辑: 仅当 out_marg_queue 非空时构造 MargData 并落盘.
    //   新增: 若 online_mapper 活着, 也要构造 MargData 推给 mapper. 所以条件改成
    //        "需要构造 marg data 的任一下游存在 && kfs_to_marg 非空".
    bool want_marg_data = false;
    bool online_mapper_running = false;
#ifdef BASALT_WITH_MAPPER
    // Android build 跳过 OnlineSparseMapper (NfrMapper 依赖重, 和 Pangolin/apriltag 一样
    // 走 desktop-only). sqrt_keypoint_vio.cpp 本身在 Android build 里, 此处必须 guard.
    if (auto om = online_mapper_.lock()) {
      online_mapper_running = om->is_running();
    }
#endif
    if (out_marg_queue && !kfs_to_marg.empty()) want_marg_data = true;
    if (online_mapper_running && !kfs_to_marg.empty()) want_marg_data = true;

    if (want_marg_data) {
      MargData::Ptr m(new MargData);
      m->aom = aom;

      if (is_lin_sqrt && marg_data.is_sqrt) {
        m->abs_H = (Q2Jp_or_H.transpose() * Q2Jp_or_H).template cast<double>();
        m->abs_b = (Q2Jp_or_H.transpose() * Q2r_or_b).template cast<double>();
      } else {
        m->abs_H = Q2Jp_or_H.template cast<double>();
        m->abs_b = Q2r_or_b.template cast<double>();
      }

      assign_cast_map_values(m->frame_poses, frame_poses);
      assign_cast_map_values(m->frame_states, frame_states);
      m->kfs_all = kf_ids_all;
      m->kfs_to_marg = kfs_to_marg;
      m->use_imu = true;

      for (int64_t t : m->kfs_all) {
        m->opt_flow_res.emplace_back(prev_opt_flow_res.at(t));
      }

      // 下游 1: 磁盘 saver (若配置)
      if (out_marg_queue) out_marg_queue->push(m);

#ifdef BASALT_WITH_MAPPER
      // 下游 2: Online sparse mapper (SLAM 模式). 深拷贝避免和 saver 的 NfrMapper
      //   处理路径冲突 (NfrMapper::addMargData 会 move/mutate 输入).
      //   Android build 下 OnlineSparseMapper 整体不存在, 此块编译掉.
      if (online_mapper_running) {
        if (auto om = online_mapper_.lock()) {
          MargData::Ptr d_copy = std::make_shared<MargData>(*m);
          om->push_marg_data(std::move(d_copy));
        }
      }
#endif
    }

    std::set<int> idx_to_keep, idx_to_marg;
    for (const auto& kv : aom.abs_order_map) {
      if (kv.second.second == POSE_SIZE) {
        int start_idx = kv.second.first;
        if (poses_to_marg.count(kv.first) == 0) {
          for (size_t i = 0; i < POSE_SIZE; i++) idx_to_keep.emplace(start_idx + i);
        } else {
          for (size_t i = 0; i < POSE_SIZE; i++) idx_to_marg.emplace(start_idx + i);
        }
      } else {
        BASALT_ASSERT(kv.second.second == POSE_VEL_BIAS_SIZE);
        // state
        int start_idx = kv.second.first;
        if (states_to_marg_all.count(kv.first) > 0) {
          for (size_t i = 0; i < POSE_VEL_BIAS_SIZE; i++) idx_to_marg.emplace(start_idx + i);
        } else if (states_to_marg_vel_bias.count(kv.first) > 0) {
          for (size_t i = 0; i < POSE_SIZE; i++) idx_to_keep.emplace(start_idx + i);
          for (size_t i = POSE_SIZE; i < POSE_VEL_BIAS_SIZE; i++) idx_to_marg.emplace(start_idx + i);
        } else {
          BASALT_ASSERT(kv.first == last_state_to_marg);
          for (size_t i = 0; i < POSE_VEL_BIAS_SIZE; i++) idx_to_keep.emplace(start_idx + i);
        }
      }
    }

    if (config.vio_debug) {
      std::cout << "keeping " << idx_to_keep.size() << " marg " << idx_to_marg.size() << " total " << asize
                << std::endl;
      std::cout << "last_state_to_marg " << last_state_to_marg << " frame_poses " << frame_poses.size()
                << " frame_states " << frame_states.size() << std::endl;
    }

    if (config.vio_debug || config.vio_extended_logging) {
      MatX Q2Jp_or_H_nullspace;
      VecX Q2r_or_b_nullspace;

      typename LinearizationBase<Scalar, POSE_SIZE>::Options lqr_options;
      lqr_options.lb_options.huber_parameter = huber_thresh;
      lqr_options.lb_options.obs_std_dev = obs_std_dev;
      lqr_options.linearization_type = config.vio_linearization_type;

      nullspace_marg_data.order = marg_data.order;

      ImuLinData<Scalar> ild = {g, gyro_bias_sqrt_weight, accel_bias_sqrt_weight, {}};

      for (const auto& kv : imu_meas) {
        int64_t start_t = kv.second.get_start_t_ns();
        int64_t end_t = kv.second.get_start_t_ns() + kv.second.get_dt_ns();

        if (aom.abs_order_map.count(start_t) == 0 || aom.abs_order_map.count(end_t) == 0) continue;

        ild.imu_meas[kv.first] = &kv.second;
      }

      std::set<FrameId> fixed_kfs = config.vio_fix_long_term_keyframes ? ltkfs : std::set<FrameId>{};
      auto lqr =
          LinearizationBase<Scalar, POSE_SIZE>::create(this, aom, lqr_options, &nullspace_marg_data, &ild, &kfs_to_marg,
                                                       &lost_landmaks, last_state_to_marg, &fixed_kfs);

      lqr->linearizeProblem();
      lqr->performQR();

      if (is_lin_sqrt && marg_data.is_sqrt) {
        lqr->get_dense_Q2Jp_Q2r(Q2Jp_or_H_nullspace, Q2r_or_b_nullspace);
      } else {
        lqr->get_dense_H_b(Q2Jp_or_H_nullspace, Q2r_or_b_nullspace);
      }

      MatX nullspace_sqrt_H_new;
      VecX nullspace_sqrt_b_new;

      if (is_lin_sqrt && marg_data.is_sqrt) {
        MargHelper<Scalar>::marginalizeHelperSqrtToSqrt(Q2Jp_or_H_nullspace, Q2r_or_b_nullspace, idx_to_keep,
                                                        idx_to_marg, nullspace_sqrt_H_new, nullspace_sqrt_b_new);
      } else if (marg_data.is_sqrt) {
        MargHelper<Scalar>::marginalizeHelperSqToSqrt(Q2Jp_or_H_nullspace, Q2r_or_b_nullspace, idx_to_keep, idx_to_marg,
                                                      nullspace_sqrt_H_new, nullspace_sqrt_b_new);
      } else {
        MargHelper<Scalar>::marginalizeHelperSqToSq(Q2Jp_or_H_nullspace, Q2r_or_b_nullspace, idx_to_keep, idx_to_marg,
                                                    nullspace_sqrt_H_new, nullspace_sqrt_b_new);
      }

      nullspace_marg_data.H = nullspace_sqrt_H_new;
      nullspace_marg_data.b = nullspace_sqrt_b_new;
    }

    MatX marg_H_new;
    VecX marg_b_new;

    {
      Timer t;
      if (is_lin_sqrt && marg_data.is_sqrt) {
        MargHelper<Scalar>::marginalizeHelperSqrtToSqrt(Q2Jp_or_H, Q2r_or_b, idx_to_keep, idx_to_marg, marg_H_new,
                                                        marg_b_new);
      } else if (marg_data.is_sqrt) {
        MargHelper<Scalar>::marginalizeHelperSqToSqrt(Q2Jp_or_H, Q2r_or_b, idx_to_keep, idx_to_marg, marg_H_new,
                                                      marg_b_new);
      } else {
        MargHelper<Scalar>::marginalizeHelperSqToSq(Q2Jp_or_H, Q2r_or_b, idx_to_keep, idx_to_marg, marg_H_new,
                                                    marg_b_new);
      }

      stats_sums_.add("marg_helper", t.elapsed()).format("ms");
    }

    {
      BASALT_ASSERT(frame_states.at(last_state_to_marg).isLinearized() == false);
      frame_states.at(last_state_to_marg).setLinTrue();
    }

    for (const int64_t id : states_to_marg_all) {
      if (visual_data) visual_data->marginalized_idx[id] = frame_idx.at(id);
      frame_states.erase(id);
      frame_idx.erase(id);
      imu_meas.erase(id);
      prev_opt_flow_res.erase(id);
    }

    for (const int64_t id : states_to_marg_vel_bias) {
      const PoseVelBiasStateWithLin<Scalar>& state = frame_states.at(id);
      PoseStateWithLin<Scalar> pose(state);

      frame_poses[id] = pose;
      frame_states.erase(id);
      imu_meas.erase(id);
    }

    for (const int64_t id : poses_to_marg) {
      if (visual_data) visual_data->marginalized_idx[id] = frame_idx.at(id);
      frame_poses.erase(id);
      frame_idx.erase(id);
      prev_opt_flow_res.erase(id);
    }

    lmdb.removeKeyframes(kfs_to_marg, poses_to_marg, states_to_marg_all);

    if (config.vio_marg_lost_landmarks) {
      for (const auto& lm_id : lost_landmaks) lmdb.removeLandmark(lm_id);
    }

    AbsOrderMap marg_order_new;

    for (const auto& kv : frame_poses) {
      marg_order_new.abs_order_map[kv.first] = std::make_pair(marg_order_new.total_size, POSE_SIZE);

      marg_order_new.total_size += POSE_SIZE;
      marg_order_new.items++;
    }

    {
      marg_order_new.abs_order_map[last_state_to_marg] = std::make_pair(marg_order_new.total_size, POSE_VEL_BIAS_SIZE);
      marg_order_new.total_size += POSE_VEL_BIAS_SIZE;
      marg_order_new.items++;
    }

    marg_data.H = marg_H_new;
    marg_data.b = marg_b_new;
    marg_data.order = marg_order_new;

    if (show_uimat(UIMAT::HB_M)) {
      visual_data->geth(UIMAT::HB_M).H = std::make_shared<Eigen::MatrixXf>(marg_H_new.template cast<float>());
      visual_data->geth(UIMAT::HB_M).b = std::make_shared<Eigen::VectorXf>(marg_b_new.template cast<float>());
      visual_data->geth(UIMAT::HB_M).aom = std::make_shared<AbsOrderMap>(marg_order_new);
    }

    BASALT_ASSERT(size_t(marg_data.H.cols()) == marg_data.order.total_size);

    // Quadratic prior and "delta" of the current state to the original
    // linearization point give cost function
    //
    //    P(x) = 0.5 || J*(delta+x) + r ||^2.
    //
    // For marginalization this has been linearized at x=0 to give
    // linearization
    //
    //    P(x) = 0.5 || J*x + (J*delta + r) ||^2,
    //
    // with Jacobian J and residual J*delta + r.
    //
    // After marginalization, we recover the original form of the
    // prior. We are left with linearization (in sqrt form)
    //
    //    Pnew(x) = 0.5 || Jnew*x + res ||^2.
    //
    // To recover the original form with delta-independent r, we set
    //
    //    Pnew(x) = 0.5 || Jnew*(delta+x) + (res - Jnew*delta) ||^2,
    //
    // and thus rnew = (res - Jnew*delta).

    VecX delta;
    computeDelta(marg_data.order, delta);
    marg_data.b -= marg_data.H * delta;

    if (config.vio_debug || config.vio_extended_logging) {
      VecX delta;
      computeDelta(marg_data.order, delta);
      nullspace_marg_data.b -= nullspace_marg_data.H * delta;
    }

    stats_sums_.add("marg", t_actual_marg.elapsed()).format("ms");

    if (config.vio_debug) {
      std::cout << "marginalizaon done!!" << std::endl;
    }

    if (config.vio_debug || config.vio_extended_logging) {
      Timer t;
      logMargNullspace();
      stats_sums_.add("marg_log", t.elapsed()).format("ms");
    }

    //    std::cout << "new marg prior order" << std::endl;
    //    marg_order.print_order();
  }

  stats_sums_.add("marginalize", t_total.elapsed()).format("ms");
  curr_frame->input_images->addTime("backend_marginalization_ended");

  return true;
}

// ★★ 核心的核心 ★★ Levenberg-Marquardt 优化主循环（~450 行）
//        每帧的 BA。流程：
//          for (iter = 0; iter < max_iters; ++iter) {
//            1. linearizeAbsIMU         IMU 残差 + Jacobian（关键帧间预积分 factor）
//            2. linearizeAbsVision      视觉投影残差 + Jacobian
//            3. linearizeMargPrior      marg prior 残差（FEJ：固定线性化点）
//            4. LinearizationAbsQR.performQR()   ★ 逐 landmark Householder QR 消元（√BA）
//            5. 求解消元后的 reduced system → Δx_pose
//            6. backSubLandmarks       反代得到 Δx_landmark
//            7. 回填 pose/landmark，算 new_cost
//            8. if new_cost < old_cost: 接受步长, λ /= scale_down
//               else:                   拒绝回滚, λ *= scale_up
//            9. 收敛判定：相对 cost 变化 < 阈值 或 λ 太大
//          }
//        求解在 Jacobian (J) 层面，从不构造 Hessian (J^T J) —— √BA 的核心保护 fp32。
//        LM 的 lambda 范围、damping 策略从 config.vio_lm_* 读。
template <class Scalar_>
bool SqrtKeypointVioEstimator<Scalar_>::optimize() {
  if (config.vio_debug) {
    std::cout << "=================================" << std::endl;
  }

  int64_t initial_ts = std::chrono::steady_clock::now().time_since_epoch().count();
  std::array<int64_t, 4> times = {0, 0, 0, 0};  // linearize, solver, backsub, error

  if (opt_started || frame_states.size() > 4) {
    opt_started = true;

    // harcoded configs
    // bool scale_Jp = config.vio_scale_jacobian && is_qr_solver();
    // bool scale_Jl = config.vio_scale_jacobian && is_qr_solver();

    // timing
    ExecutionStats stats;
    Timer timer_total;
    Timer timer_iteration;

    // construct order of states in linear system --> sort by ascending
    // timestamp
    AbsOrderMap aom;

    for (const auto& kv : frame_poses) {
      aom.abs_order_map[kv.first] = std::make_pair(aom.total_size, POSE_SIZE);

      // Check that we have the same order as marginalization
      BASALT_ASSERT(marg_data.order.abs_order_map.at(kv.first) == aom.abs_order_map.at(kv.first));

      aom.total_size += POSE_SIZE;
      aom.items++;
    }

    for (const auto& kv : frame_states) {
      aom.abs_order_map[kv.first] = std::make_pair(aom.total_size, POSE_VEL_BIAS_SIZE);

      // Check that we have the same order as marginalization
      if (aom.items < marg_data.order.abs_order_map.size())
        BASALT_ASSERT(marg_data.order.abs_order_map.at(kv.first) == aom.abs_order_map.at(kv.first));

      aom.total_size += POSE_VEL_BIAS_SIZE;
      aom.items++;
    }

    // TODO: Check why we get better accuracy with old SC loop. Possible
    // culprits:
    // - different initial lambda (based on previous iteration)
    // - no landmark damping
    // - outlier removal after 4 iterations?
    lambda = Scalar(config.vio_lm_lambda_initial);

    // record stats
    stats.add("num_cams", this->frame_poses.size()).format("count");
    stats.add("num_lms", this->lmdb.numLandmarks()).format("count");
    stats.add("num_obs", this->lmdb.numObservations()).format("count");

    // setup landmark blocks
    typename LinearizationBase<Scalar, POSE_SIZE>::Options lqr_options;
    lqr_options.lb_options.huber_parameter = huber_thresh;
    lqr_options.lb_options.obs_std_dev = obs_std_dev;
    lqr_options.linearization_type = config.vio_linearization_type;

    std::unique_ptr<LinearizationBase<Scalar, POSE_SIZE>> lqr;

    ImuLinData<Scalar> ild = {g, gyro_bias_sqrt_weight, accel_bias_sqrt_weight, {}};
    for (const auto& kv : imu_meas) {
      ild.imu_meas[kv.first] = &kv.second;
    }

    std::set<FrameId> fixed_kfs = config.vio_fix_long_term_keyframes ? ltkfs : std::set<FrameId>{};

    {
      Timer t;
      lqr = LinearizationBase<Scalar, POSE_SIZE>::create(this, aom, lqr_options, &marg_data, &ild, nullptr, nullptr,
                                                         std::numeric_limits<int64_t>::max(), &fixed_kfs);
      stats.add("allocateLMB", t.reset()).format("ms");
      lqr->log_problem_stats(stats);
    }

    bool terminated = false;
    bool converged = false;
    std::string message;

    int it = 0;
    int it_rejected = 0;
    for (; it <= config.vio_max_iterations && !terminated;) {
      if (it > 0) {
        timer_iteration.reset();
      }

      Scalar error_total = 0;
      VecX Jp_column_norm2;

      {
        // TODO: execution could be done staged

        Timer t;
        Timer tt;  // TODO: Unify timing measurements

        // linearize residuals
        bool numerically_valid;
        error_total = lqr->linearizeProblem(&numerically_valid);
        if (show_uimat(UIMAT::JR)) visual_data->getj(UIMAT::JR).Jr = lqr->getUILandmarkBlocks();

        if (!numerically_valid) {
          std::cerr << "did not expect numerical failure during linearization\n";
          return false;
        }

        stats.add("linearizeProblem", t.reset()).format("ms");

        //        // compute pose jacobian norm squared for Jacobian scaling
        //        if (scale_Jp) {
        //          Jp_column_norm2 = lqr->getJp_diag2();
        //          stats.add("getJp_diag2", t.reset()).format("ms");
        //        }

        //        // scale landmark jacobians
        //        if (scale_Jl) {
        //          lqr->scaleJl_cols();
        //          stats.add("scaleJl_cols", t.reset()).format("ms");
        //        }

        // marginalize points in place
        lqr->performQR();
        if (show_uimat(UIMAT::JR_QR)) visual_data->getj(UIMAT::JR_QR).Jr = lqr->getUILandmarkBlocks();

        stats.add("performQR", t.reset()).format("ms");
        times[0] += tt.elapsed_ns();
      }

      if (config.vio_debug) {
        // TODO: num_points debug output missing
        std::cout << "[LINEARIZE] Error: " << error_total << " num points " << std::endl;
        std::cout << "Iteration " << it << " " << error_total << std::endl;
      }

      // compute pose jacobian scaling
      //      VecX jacobian_scaling;
      //      if (scale_Jp) {
      //        // TODO: what about jacobian scaling for SC solver?

      //        // ceres uses 1.0 / (1.0 + sqrt(SquaredColumnNorm))
      //        // we use 1.0 / (eps + sqrt(SquaredColumnNorm))
      //        jacobian_scaling = (lqr_options.lb_options.jacobi_scaling_eps +
      //                            Jp_column_norm2.array().sqrt())
      //                               .inverse();
      //      }
      // if (config.vio_debug) {
      //   std::cout << "\t[INFO] Stage 1" << std::endl;
      //}

      // inner loop for backtracking in LM (still count as main iteration
      // though)
      for (int j = 0; it <= config.vio_max_iterations && !terminated; j++) {
        if (j > 0) {
          timer_iteration.reset();
          if (config.vio_debug) {
            std::cout << "Iteration " << it << ", backtracking" << std::endl;
          }
        }

        {
          // Timer t;

          // TODO: execution could be done staged

          //          // set (updated) damping for poses
          //          if (config.vio_lm_pose_damping_variant == 0) {
          //            lqr->setPoseDamping(lambda);
          //            stats.add("setPoseDamping", t.reset()).format("ms");
          //          }

          //          // scale landmark Jacobians only on the first inner
          //          iteration. if (scale_Jp && j == 0) {
          //            lqr->scaleJp_cols(jacobian_scaling);
          //            stats.add("scaleJp_cols", t.reset()).format("ms");
          //          }

          //          // set (updated) damping for landmarks
          //          if (config.vio_lm_landmark_damping_variant == 0) {
          //            lqr->setLandmarkDamping(lambda);
          //            stats.add("setLandmarkDamping", t.reset()).format("ms");
          //          }
        }

        // if (config.vio_debug) {
        //   std::cout << "\t[INFO] Stage 2 " << std::endl;
        // }

        VecX inc;
        {
          Timer t;
          Timer tt;  // TODO: Unify timing measurements

          // get dense reduced camera system
          MatX H;
          VecX b;

          lqr->get_dense_H_b(H, b);

          if (config.vio_fix_long_term_keyframes) {
            for (const int64_t& ts : ltkfs) {
              if (aom.abs_order_map.count(ts) == 0) {
                std::cerr << "[UNEXPECTED] ltkfs ts=" << ts << " not in aom" << std::endl;
                continue;
              }
              const auto& [idx, size] = aom.abs_order_map.at(ts);
              H.template block<>(idx, 0, size, H.cols()).setZero();
              H.diagonal().template segment<POSE_SIZE>(idx).array() = 1e20;
              b.template segment<>(idx, size).setZero();
            }
          }

          stats.add("get_dense_H_b", t.reset()).format("ms");

          int iter = 0;
          bool inc_valid = false;
          constexpr int max_num_iter = 3;

          while (iter < max_num_iter && !inc_valid) {
            VecX Hdiag_lambda = (H.diagonal() * lambda).cwiseMax(min_lambda);
            MatX H_copy = H;
            H_copy.diagonal() += Hdiag_lambda;

            Eigen::LDLT<Eigen::Ref<MatX>> ldlt(H_copy);
            inc = ldlt.solve(b);
            stats.add("solve", t.reset()).format("ms");

            if (!inc.array().isFinite().all()) {
              lambda = lambda_vee * lambda;
              lambda_vee *= vee_factor;
            } else {
              inc_valid = true;
            }
            iter++;
          }

          if (!inc_valid) {
            std::cerr << "Still invalid inc after " << max_num_iter << " iterations." << std::endl;
          }

          if (show_uimat(UIMAT::HB)) {
            visual_data->geth(UIMAT::HB).H = std::make_shared<Eigen::MatrixXf>(H.template cast<float>());
            visual_data->geth(UIMAT::HB).b = std::make_shared<Eigen::VectorXf>(b.template cast<float>());
            visual_data->geth(UIMAT::HB).aom = std::make_shared<AbsOrderMap>(aom);
          }

          times[1] += tt.elapsed_ns();
        }

        // backup state (then apply increment and check cost decrease)
        backup();

        // backsubstitute (with scaled pose increment)
        Scalar l_diff = 0;
        {
          // negate pose increment before point update
          inc = -inc;

          Timer t;
          Timer tt;  // TODO: Unify timing measurements
          l_diff = lqr->backSubstitute(inc);
          stats.add("backSubstitute", t.reset()).format("ms");

          times[2] += tt.elapsed_ns();
        }

        // undo jacobian scaling before applying increment to poses
        //        if (scale_Jp) {
        //          inc.array() *= jacobian_scaling.array();
        //        }

        // apply increment to poses
        for (auto& [frame_id, state] : frame_poses) {
          int idx = aom.abs_order_map.at(frame_id).first;
          state.applyInc(inc.template segment<POSE_SIZE>(idx));
        }

        for (auto& [frame_id, state] : frame_states) {
          int idx = aom.abs_order_map.at(frame_id).first;
          state.applyInc(inc.template segment<POSE_VEL_BIAS_SIZE>(idx));
        }

        // compute stepsize
        Scalar step_norminf = inc.array().abs().maxCoeff();

        // compute error update applying increment
        Scalar after_update_marg_prior_error = 0;
        Scalar after_update_vision_and_inertial_error = 0;

        {
          Timer t;
          Timer tt;  // TODO: Unify timing measurements
          computeError(after_update_vision_and_inertial_error);
          computeMargPriorError(marg_data, after_update_marg_prior_error);

          Scalar after_update_imu_error = 0, after_bg_error = 0, after_ba_error = 0;
          ScBundleAdjustmentBase<Scalar>::computeImuError(
              aom, after_update_imu_error, after_bg_error, after_ba_error, frame_states, imu_meas,
              gyro_bias_sqrt_weight.array().square(), accel_bias_sqrt_weight.array().square(), g);

          after_update_vision_and_inertial_error += after_update_imu_error + after_bg_error + after_ba_error;

          stats.add("computerError2", t.reset()).format("ms");
          times[3] += tt.elapsed_ns();
        }

        Scalar after_error_total = after_update_vision_and_inertial_error + after_update_marg_prior_error;

        // check cost decrease compared to quadratic model cost
        Scalar f_diff;
        bool step_is_valid = false;
        bool step_is_successful = false;
        Scalar relative_decrease = 0;
        {
          // compute actual cost decrease
          f_diff = error_total - after_error_total;

          relative_decrease = f_diff / l_diff;

          if (config.vio_debug) {
            std::cout << "\t[EVAL] error: {:.4e}, f_diff {:.4e} l_diff {:.4e} "
                         "step_quality {:.2e} step_size {:.2e}\n"_format(after_error_total, f_diff, l_diff,
                                                                         relative_decrease, step_norminf);
          }

          // TODO: consider to remove assert. For now we want to test if we
          // even run into the l_diff <= 0 case ever in practice
          // BASALT_ASSERT_STREAM(l_diff > 0, "l_diff " << l_diff);

          // l_diff <= 0 is a theoretical possibility if the model cost change
          // is tiny and becomes numerically negative (non-positive). It might
          // not occur since our linear systems are not that big (compared to
          // large scale BA for example) and we also abort optimization quite
          // early and usually don't have large damping (== tiny step size).
          step_is_valid = l_diff > 0;
          step_is_successful = step_is_valid && relative_decrease > 0;
        }

        double iteration_time = timer_iteration.elapsed();
        double cumulative_time = timer_total.elapsed();

        stats.add("iteration", iteration_time).format("ms");
        {
          basalt::MemoryInfo mi;
          if (get_memory_info(mi)) {
            stats.add("resident_memory", mi.resident_memory);
            stats.add("resident_memory_peak", mi.resident_memory_peak);
          }
        }

        if (step_is_successful) {
          BASALT_ASSERT(step_is_valid);

          if (config.vio_debug) {
            //          std::cout << "\t[ACCEPTED] lambda:" << lambda
            //                    << " Error: " << after_error_total <<
            //                    std::endl;

            std::cout << "\t[ACCEPTED] error: {:.4e}, lambda: {:.1e}, it_time: "
                         "{:.3f}s, total_time: {:.3f}s\n"
                         ""_format(after_error_total, lambda, iteration_time, cumulative_time);
          }

          lambda *= std::max<Scalar>(Scalar(1.0) / 3, 1 - std::pow<Scalar>(2 * relative_decrease - 1, 3));
          lambda = std::max(min_lambda, lambda);

          lambda_vee = initial_vee;

          it++;

          // check function and parameter tolerance
          if ((f_diff > 0 && f_diff < Scalar(1e-6)) || step_norminf < Scalar(1e-4)) {
            converged = true;
            terminated = true;
          }

          // stop inner lm loop
          break;
        } else {
          std::string reason = step_is_valid ? "REJECTED" : "INVALID";

          if (config.vio_debug) {
            //          std::cout << "\t[REJECTED] lambda:" << lambda
            //                    << " Error: " << after_error_total <<
            //                    std::endl;

            std::cout << "\t[{}] error: {}, lambda: {:.1e}, it_time:"
                         "{:.3f}s, total_time: {:.3f}s\n"
                         ""_format(reason, after_error_total, lambda, iteration_time, cumulative_time);
          }

          lambda = lambda_vee * lambda;
          lambda_vee *= vee_factor;

          //        lambda = std::max(min_lambda, lambda);
          //        lambda = std::min(max_lambda, lambda);

          restore();
          it++;
          it_rejected++;

          if (lambda > max_lambda) {
            terminated = true;
            message = "Solver did not converge and reached maximum damping lambda";
          }
        }
      }
    }

    stats.add("optimize", timer_total.elapsed()).format("ms");
    stats.add("num_it", it).format("count");
    stats.add("num_it_rejected", it_rejected).format("count");

    // TODO: call filterOutliers at least once (also for CG version)

    stats_all_.merge_all(stats);
    stats_sums_.merge_sums(stats);

    if (config.vio_debug) {
      if (!converged) {
        if (terminated) {
          std::cout << "Solver terminated early after {} iterations: {}"_format(it, message);
        } else {
          std::cout << "Solver did not converge after maximum number of {} iterations"_format(it);
        }
      }

      stats.print();

      std::cout << "=================================" << std::endl;
    }
  }

  times[0] += initial_ts;
  times[1] += times[0];
  times[2] += times[1];
  times[3] += times[2];

  curr_frame->input_images->addTime("backend_cumulative_linearization_ended", times[0]);
  curr_frame->input_images->addTime("backend_cumulative_solver_ended", times[1]);
  curr_frame->input_images->addTime("backend_cumulative_backsubstitution_ended", times[2]);
  curr_frame->input_images->addTime("backend_cumulative_error_computed", times[3]);
  curr_frame->input_images->addTime("backend_optimization_ended");

  return true;
}

// 后端每帧主循环：先 LM 跑 √BA 优化，再做滑窗边缘化。
//   顺序很关键：optimize 收敛到最新 MAP 后再 marginalize —— 边缘化会固定线性化点 (FEJ)，
//   如果反过来，marg 会用过时的线性化点吸收误差，长程漂移会放大。
//   任一步 return false 立即中断（measure 里会触发 schedule_reset）。
template <class Scalar_>
bool SqrtKeypointVioEstimator<Scalar_>::optimize_and_marg(const std::map<int64_t, int>& num_points_connected,
                                                          const std::unordered_set<KeypointId>& lost_landmaks) {
  bool success = true;

  success &= optimize();
  if (!success) return false;

  success &= marginalize(num_points_connected, lost_landmaks);
  if (!success) return false;

  return success;
}

template <class Scalar_>
void SqrtKeypointVioEstimator<Scalar_>::debug_finalize() {
  std::cout << "=== stats all ===\n";
  stats_all_.print();
  std::cout << "=== stats sums ===\n";
  stats_sums_.print();

  // save files
  stats_all_.save_json("stats_all.json");
  stats_sums_.save_json("stats_sums.json");
}

// //////////////////////////////////////////////////////////////////
// instatiate templates

#ifdef BASALT_INSTANTIATIONS_DOUBLE
template class SqrtKeypointVioEstimator<double>;
#endif

#ifdef BASALT_INSTANTIATIONS_FLOAT
template class SqrtKeypointVioEstimator<float>;
#endif

}  // namespace basalt
