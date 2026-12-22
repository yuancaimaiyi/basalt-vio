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
// SqrtKeypointVioEstimator —— Basalt 后端 VIO 主类（整个项目的"心脏"）
// -------------------------------------------------------------------------------------
//   √BA 滑窗 VIO，基于 Demmel 2021 CVPR "Square Root Bundle Adjustment"。
//   继承：
//     * VioEstimatorBase            — VIO 抽象接口（队列、生命周期）
//     * SqrtBundleAdjustmentBase    — √BA 实现（sqrt_ba_base.cpp）
//
//   内部状态（滑窗）：
//     frame_states   : 最近 N 帧的 PoseVelBiasState（位姿 + 速度 + bias）
//     frame_poses    : 老关键帧 pose（只用于 BA 投影，无速度/bias）
//     landmarks      : 当前活跃 landmarks (LandmarkDatabase)
//     imu_meas       : 关键帧间预积分测量
//     marg_data      : 边缘化先验（信息矩阵 L + 向量 b，sqrt form）
//
//   核心调用链：
//     addVisionToQueue() / addIMUToQueue()  数据入队列（外部 call-in）
//                 │
//                 ▼
//     processing thread 消费队列 → measure()
//                                      │
//                                      ├── linearizeAbsIMU()   残差 + Jacobian
//                                      ├── linearizeAbsVision()
//                                      ├── optimize()           Levenberg-Marquardt
//                                      │       └─ LinearizationAbsQR::performQR()  ← √BA 核心
//                                      ├── optimize_and_marg()
//                                      │       └─ marginalize() → MargHelper (FEJ)
//                                      └── push PoseVelBiasState 到 out_state_queue
//
//   阅读顺序建议（.cpp 侧）：
//     1. initialize / scheduleResetState   冷启动 / 重置
//     2. addVisionToQueue + addIMUToQueue + measure()  数据入口
//     3. optimize()                        LM 优化主循环
//     4. optimize_and_marg / marginalize   关键帧管理 + marg prior 更新
//     5. takeLongTermKeyframe              长期关键帧机制（防长 drift）
//
//   阅读建议：重模板 + Eigen 稠密，第一遍只看函数签名+调用图，第二遍再看实现。
//   checkMargNullspace/checkMargEigenvalues 是调试辅助，正常运行不触发。
// =====================================================================================
#pragma once

#include <thread>

#include <basalt/imu/preintegration.h>
#include <basalt/utils/vis_matrices.h>
#include <basalt/utils/time_utils.hpp>
#include <basalt/vi_estimator/vio_initializer.h>
#include <basalt/vi_estimator/visual_pose_tracker.h>

#include <basalt/vi_estimator/sqrt_ba_base.h>
#include <basalt/vi_estimator/vio_estimator.h>

#include <basalt/imu/preintegration.h>

namespace basalt {

template <class Scalar_>
class SqrtKeypointVioEstimator : public VioEstimatorBase, public SqrtBundleAdjustmentBase<Scalar_> {
 public:
  using Scalar = Scalar_;

  typedef std::shared_ptr<SqrtKeypointVioEstimator> Ptr;

  static const int N = 9;
  using Vec2 = Eigen::Matrix<Scalar, 2, 1>;
  using Vec3 = Eigen::Matrix<Scalar, 3, 1>;
  using Vec4 = Eigen::Matrix<Scalar, 4, 1>;
  using VecN = Eigen::Matrix<Scalar, N, 1>;
  using VecX = Eigen::Matrix<Scalar, Eigen::Dynamic, 1>;
  using MatN3 = Eigen::Matrix<Scalar, N, 3>;
  using MatX = Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>;
  using SE3 = Sophus::SE3<Scalar>;
  using UIMAT = vis::UIMAT;

  using typename SqrtBundleAdjustmentBase<Scalar>::RelLinData;
  using typename SqrtBundleAdjustmentBase<Scalar>::AbsLinData;

  using BundleAdjustmentBase<Scalar>::computeError;
  using BundleAdjustmentBase<Scalar>::get_current_points;
  using BundleAdjustmentBase<Scalar>::computeDelta;
  using BundleAdjustmentBase<Scalar>::computeProjections;
  using BundleAdjustmentBase<Scalar>::triangulate;
  using BundleAdjustmentBase<Scalar>::backup;
  using BundleAdjustmentBase<Scalar>::restore;
  using BundleAdjustmentBase<Scalar>::getPoseStateWithLin;
  using BundleAdjustmentBase<Scalar>::computeModelCostChange;

  using SqrtBundleAdjustmentBase<Scalar>::linearizeHelper;
  using SqrtBundleAdjustmentBase<Scalar>::linearizeAbsHelper;
  using SqrtBundleAdjustmentBase<Scalar>::linearizeRel;
  using SqrtBundleAdjustmentBase<Scalar>::linearizeAbs;
  using SqrtBundleAdjustmentBase<Scalar>::updatePoints;
  using SqrtBundleAdjustmentBase<Scalar>::updatePointsAbs;
  using SqrtBundleAdjustmentBase<Scalar>::linearizeMargPrior;
  using SqrtBundleAdjustmentBase<Scalar>::computeMargPriorError;
  using SqrtBundleAdjustmentBase<Scalar>::computeMargPriorModelCostChange;
  using SqrtBundleAdjustmentBase<Scalar>::checkNullspace;
  using SqrtBundleAdjustmentBase<Scalar>::checkEigenvalues;

  SqrtKeypointVioEstimator(const Eigen::Vector3d& g, const basalt::Calibration<double>& calib, const VioConfig& config);

  // 两个 initialize 重载：有已知初值版本 / 零初值版本（线上冷启动）。
  //        零初值版本需要前几秒 IMU 来估重力方向（gravity alignment）。
  void initialize(int64_t t_ns, const Sophus::SE3d& T_w_i, const Eigen::Vector3d& vel_w_i, const Eigen::Vector3d& bg,
                  const Eigen::Vector3d& ba) override;

  // 异步请求重置内部状态；真正的 reset 在 processing thread 下一次 measure() 时执行，
  //        避免 race condition。应用场景：VIO limited / 快速运动追丢 / 用户手动触发。
  void scheduleResetState() override;
  bool resetState(typename IntegratedImuMeasurement<Scalar>::Ptr& meas);

  void initialize(const Eigen::Vector3d& bg, const Eigen::Vector3d& ba) override;

  virtual ~SqrtKeypointVioEstimator() { maybe_join(); }

  inline void maybe_join() override {
    if (processing_thread) {
      processing_thread->join();
      processing_thread.reset();
    }
  }

  void addIMUToQueue(const ImuData<double>::Ptr& data) override;
  void addVisionToQueue(const OpticalFlowResult::Ptr& data) override;
  void takeLongTermKeyframe() override;

  typename ImuData<Scalar>::Ptr popFromImuDataQueue();

  // 后端对每一帧的"核心处理单元"。
  //        入参：前端追踪结果 opt_flow_meas + 这一帧与上帧之间的 IMU 预积分 meas
  //        做的事：
  //          1. 把新 landmarks 加进 LandmarkDatabase
  //          2. 决定是否成为新关键帧（关键帧判据在函数内部）
  //          3. 调 optimize_and_marg() → optimize() + marginalize()
  //          4. push 当前 pose 到 out_state_queue
  //        返回：false 表示 vio 结束/失败
  bool measure(const OpticalFlowResult::Ptr& opt_flow_meas, const typename IntegratedImuMeasurement<Scalar>::Ptr& meas);

  // int64_t propagate();
  // void addNewState(int64_t data_t_ns);

  // 一次完整的 optimize + marginalize 流水线。调用关系：
  //        optimize() → 多次 LM 迭代到收敛
  //        marginalize() → 决定哪些 kf 要 marg，调 MargHelper 更新 marg prior
  bool optimize_and_marg(const std::map<int64_t, int>& num_points_connected,
                         const std::unordered_set<KeypointId>& lost_landmaks);

  // 边缘化调度：
  //        - 只 marg 老的非关键帧的 state（frame_states）
  //        - 老关键帧（frame_poses）保留但不优化 pose（视情况 marg）
  //        - 真正的信息矩阵操作在 MargHelper::marginalizeHelperSqToSq
  //        不做反转 H_pp^-1，用 √ 形式的信息矩阵 L 和 b。
  bool marginalize(const std::map<int64_t, int>& num_points_connected,
                   const std::unordered_set<KeypointId>& lost_landmaks);

  // LM 优化主循环。每次迭代：
  //        1. linearizeAbsIMU + linearizeAbsVision + linearizeMargPrior → 残差 + Jacobian
  //        2. LinearizationAbsQR.performQR() → 逐 landmark QR 消元（√BA 核心）
  //        3. 求 Δx → 回填 pose/landmark
  //        4. 判断收敛（cost 下降不够）/ 增大 λ 退回
  bool optimize();

  bool show_uimat(UIMAT m) const;

  void debug_finalize() override;

  // Expose summed per-frame stats (e.g. "measure", "optimize") for report formatting.
  const ExecutionStats* get_summed_stats() const override { return &stats_sums_; }

  // Online sparse mapper hook (弱引用; mapper 析构后自动失效).
  // 由 vio.cpp 在建好 mapper 后调用 set_online_mapper 挂接.
  void set_online_mapper(std::weak_ptr<class OnlineSparseMapper> m) { online_mapper_ = m; }
  std::weak_ptr<class OnlineSparseMapper> get_online_mapper() const { return online_mapper_; }

  void logMargNullspace();
  Eigen::VectorXd checkMargNullspace() const;
  Eigen::VectorXd checkMargEigenvalues() const;

  int64_t get_t_ns() const { return frame_states.at(last_state_t_ns).getState().t_ns; }
  const SE3& get_T_w_i() const { return frame_states.at(last_state_t_ns).getState().T_w_i; }
  const Vec3& get_vel_w_i() const { return frame_states.at(last_state_t_ns).getState().vel_w_i; }

  const PoseVelBiasState<Scalar>& get_state() const { return frame_states.at(last_state_t_ns).getState(); }
  PoseVelBiasState<Scalar> get_state(int64_t t_ns) const {
    PoseVelBiasState<Scalar> state;

    auto it = frame_states.find(t_ns);

    if (it != frame_states.end()) {
      return it->second.getState();
    }

    auto it2 = frame_poses.find(t_ns);
    if (it2 != frame_poses.end()) {
      state.T_w_i = it2->second.getPose();
    }

    return state;
  }

  void setMaxStates(size_t val) override { max_states = val; }
  void setMaxKfs(size_t val) override { max_kfs = val; }

  // Apply VINS initializer result to current frame_states.
  //   P2.2 版本: 仅对最新非 linearized frame 注入 bg (保 marg prior 完整性)
  void applyVinsInitResult(const typename VioInitializer<Scalar>::Result& r);

  // P2.3 终极版: 完全重置状态, 用 VINS result 作为种子, 重放缓冲帧
  //   - 调用前: init_state_ == COLLECTING, buffer 已含待重放帧
  //   - 调用后: 状态重建完毕, init_state_ = ALIGNED
  //   - 返回 true 表示成功, false 表示重放中途失败 (调用方需 fallback)
  bool performVinsReplay(const typename VioInitializer<Scalar>::Result& r);

  Eigen::aligned_vector<SE3> getFrameStates() const {
    Eigen::aligned_vector<SE3> res;

    for (const auto& kv : frame_states) {
      res.push_back(kv.second.getState().T_w_i);
    }

    return res;
  }

  Eigen::aligned_vector<SE3> getFramePoses() const {
    Eigen::aligned_vector<SE3> res;

    for (const auto& kv : frame_poses) {
      res.push_back(kv.second.getPose());
    }

    return res;
  }

  Eigen::aligned_map<int64_t, SE3> getAllPosesMap() const {
    Eigen::aligned_map<int64_t, SE3> res;

    for (const auto& kv : frame_poses) {
      res[kv.first] = kv.second.getPose();
    }

    for (const auto& kv : frame_states) {
      res[kv.first] = kv.second.getState().T_w_i;
    }

    return res;
  }

  Sophus::SE3d getT_w_i_init() override { return T_w_i_init.template cast<double>(); }

  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

 private:
  using BundleAdjustmentBase<Scalar>::frame_poses;
  using BundleAdjustmentBase<Scalar>::frame_states;
  using BundleAdjustmentBase<Scalar>::lmdb;
  using BundleAdjustmentBase<Scalar>::obs_std_dev;
  using BundleAdjustmentBase<Scalar>::huber_thresh;
  using BundleAdjustmentBase<Scalar>::calib;

 private:
  OpticalFlowResult::Ptr prev_frame;
  OpticalFlowResult::Ptr curr_frame;

  bool take_kf;
  int frames_after_kf;
  size_t frame_count = 0;
  std::set<int64_t> kf_ids;
  std::set<int64_t> ltkfs;  // Long term keyframes
  bool take_ltkf;           // Whether the next keyframe should be made into ltkfs
  Eigen::aligned_map<int64_t, size_t> frame_idx;

  int64_t last_state_t_ns;
  Eigen::aligned_map<int64_t, IntegratedImuMeasurement<Scalar>> imu_meas;

  const Vec3 g;

  // Input

  Eigen::aligned_map<int64_t, OpticalFlowResult::Ptr> prev_opt_flow_res;

  std::map<int64_t, int> num_points_kf;

  // Marginalization
  MargLinData<Scalar> marg_data;

  // Used only for debug and log purporses.
  MargLinData<Scalar> nullspace_marg_data;

  Vec3 gyro_bias_sqrt_weight, accel_bias_sqrt_weight;

  size_t max_states;
  size_t max_kfs;

  SE3 T_w_i_init;

  bool initialized;
  bool opt_started;
  bool schedule_reset;

  // VINS-Mono 式动态初始化 (P2 patch)
  //   状态机: COLLECTING -> ALIGNED (成功) / STATIC_FALLBACK (超时)
  //   - COLLECTING:    静态 init 已做,但禁 opt_started;tracker + initializer 收集
  //   - ALIGNED:       initializer 返 SUCCESS, 已对 frame_states 做重力+bg 注入
  //   - STATIC_FALLBACK: max_init_frames 内未成功,退回原静态 init 行为
  enum class InitState { COLLECTING, ALIGNED, STATIC_FALLBACK };
  InitState init_state_ = InitState::COLLECTING;
  int frames_since_init_start_ = 0;
  int max_init_frames_ = 60;        // 超过此数退回静态 init (30Hz 下给 ~2s 等运动)
  int64_t vinit_wall_start_ns_ = 0; // 第一帧进 COLLECTING 的 wall-clock 时间
  int64_t vinit_data_start_ns_ = 0; // 第一帧的 data 时间戳 (用于算场景时长)
  std::unique_ptr<VioInitializer<Scalar>> vins_init_;
  std::unique_ptr<VisualPoseTracker<Scalar>> vis_tracker_;

  // P2.3 (终极版 / full replace): COLLECTING 期间缓冲 (opt_flow, meas) 对
  //   成功时: 清空状态 -> 用 VINS result 塞 t_0 -> 遍历 buffer 逐帧 measure() 重放
  //   失败时: 清空 buffer, 让 fallback 后的正常流程接管
  struct VinitReplayEntry {
    OpticalFlowResult::Ptr opt_flow;
    typename IntegratedImuMeasurement<Scalar>::Ptr meas;  // 可为 nullptr (第一帧)
  };
  std::deque<VinitReplayEntry> vinit_replay_buffer_;
  bool in_replay_ = false;          // 重放期间 measure() 不再喂 initializer

  VioConfig config;

  constexpr static Scalar vee_factor = Scalar(2.0);
  constexpr static Scalar initial_vee = Scalar(2.0);
  Scalar lambda, min_lambda, max_lambda, lambda_vee;

  std::shared_ptr<std::thread> processing_thread;

  // Online mapping hook (弱引用避免循环).
  std::weak_ptr<class OnlineSparseMapper> online_mapper_;

  // timing and stats
  ExecutionStats stats_all_;
  ExecutionStats stats_sums_;
};
}  // namespace basalt
