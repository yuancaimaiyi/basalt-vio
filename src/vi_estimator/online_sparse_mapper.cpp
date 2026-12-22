/**
 * OnlineSparseMapper 实现.
 *
 * W1 (本文件): 骨架 — 状态机 + 控制流 + 空的 optim 占位; 不做实际 BA, 只验证
 *               enable/disable/finalize 的生命周期转换、队列消费、CV 同步.
 * W2 (下一步): 接 NfrMapper, do_incremental_optim/do_final_optim 实做.
 * W3: D3 回滚 + JSON 导出 + GUI 可视化.
 * W4: 测试.
 */

#include <basalt/vi_estimator/online_sparse_mapper.h>

#include <chrono>
#include <fstream>
#include <iostream>
#include <sstream>

#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>

#include <opengv/relative_pose/CentralRelativeAdapter.hpp>
#include <opengv/relative_pose/methods.hpp>
#include <opengv/sac/Ransac.hpp>
#include <opengv/sac_problems/relative_pose/CentralRelativePoseSacProblem.hpp>

#include <basalt/vi_estimator/nfr_mapper.h>

namespace {
// RAII: 临时把 std::cout 重定向到黑洞, 静音 NfrMapper 内部 LM 日志.
// 退出作用域自动恢复. 仅屏蔽 stdout; 咱自家 "[OnlineSparseMapper]" 日志走 cerr, 不受影响.
class CoutSilencer {
 public:
  CoutSilencer() : old_buf_(std::cout.rdbuf()) { std::cout.rdbuf(sink_.rdbuf()); }
  ~CoutSilencer() { std::cout.rdbuf(old_buf_); }

 private:
  std::ostringstream sink_;
  std::streambuf* old_buf_;
};
}  // namespace

namespace basalt {

// D3 回滚 snapshot: BA 发散时恢复用.
// 只备份 frame_poses (pose graph 优化涉及的全部状态);
// landmarks (lmdb) 由 detect/match/build 重建, 回滚后下次 pipeline 跑会重新填.
struct OnlineSparseMapper::Backup {
  Eigen::aligned_map<int64_t, PoseStateWithLin<double>> frame_poses_snapshot;
  bool valid = false;
};

// ---------------------------------------------------------------------------
// resolve_config: 从 VioConfig 的 mapper_online_* 字段抽取 ResolvedConfig.
// ---------------------------------------------------------------------------
OnlineSparseMapper::ResolvedConfig OnlineSparseMapper::resolve_config(const VioConfig& c) {
  ResolvedConfig r;
  r.enable_at_start = c.mapper_online_enable_at_start;
  r.live_landmarks = c.mapper_online_live_landmarks;
  r.optim_every_n_kf = static_cast<size_t>(std::max(1, c.mapper_online_optim_every_n_kf));
  r.max_kfs = static_cast<size_t>(std::max(1, c.mapper_online_max_kfs));
  r.queue_capacity = static_cast<size_t>(std::max(1, c.mapper_online_queue_capacity));
  r.rollback_on_divergence = c.mapper_online_rollback_on_divergence;
  r.loop_mode = c.mapper_online_loop_mode;
  r.loop_min_time_gap_s = c.mapper_online_loop_min_time_gap_s;
  r.loop_max_dist_m = c.mapper_online_loop_max_dist_m;
  r.loop_min_klt_inliers = c.mapper_online_loop_min_klt_inliers;
  return r;
}

// ---------------------------------------------------------------------------
// ctor / dtor
// ---------------------------------------------------------------------------
OnlineSparseMapper::OnlineSparseMapper(const Calibration<double>& calib, const VioConfig& vio_cfg,
                                        const ResolvedConfig& my_cfg)
    : cfg_(my_cfg) {
  // 延迟创建 NfrMapper 到第一次 enable 时 (省掉 IDLE 阶段的资源).
  // 但也可以在 ctor 里就 new 掉, 简化状态判断. W1 选后者.
  mapper_ = std::make_unique<NfrMapper>(calib, vio_cfg);
  backup_ = std::make_unique<Backup>();

  queue_.set_capacity(static_cast<ptrdiff_t>(cfg_.queue_capacity));

  // Cached snapshot 初始空.
  cached_snapshot_.schema_version = "1.0";

  if (cfg_.enable_at_start) {
    enable();
  }
}

OnlineSparseMapper::~OnlineSparseMapper() {
  // 若还没 FINALIZED, 强制 finalize 以保证 worker 退出流程一致.
  if (state_.load() != State::FINALIZED && state_.load() != State::IDLE) {
    try {
      finalize();
    } catch (...) {
      // 析构中吞掉异常.
    }
  }

  // 通知 worker 退出.
  if (worker_started_.load()) {
    queue_.push(QueueItem{CtrlSignal::TERMINATE});
    if (worker_.joinable()) worker_.join();
  }
}

// ---------------------------------------------------------------------------
// enable / disable / finalize (状态机)
// ---------------------------------------------------------------------------
void OnlineSparseMapper::enable() {
  State cur = state_.load();

  if (cur == State::FINALIZED) {
    throw std::runtime_error("OnlineSparseMapper::enable(): already FINALIZED, cannot restart");
  }

  if (cur == State::RUNNING) return;  // no-op

  // IDLE → RUNNING: 懒启动 worker.
  if (cur == State::IDLE) {
    bool was_started = worker_started_.exchange(true);
    if (!was_started) {
      worker_ = std::thread(&OnlineSparseMapper::worker_loop, this);
    }
    scan_start_ns_ = 0;  // 第一次 enable 时 worker 会记录第一帧 t_ns
  }

  // PAUSED → RUNNING: worker 已在挂起等队列.
  state_.store(State::RUNNING);

  std::cerr << "[OnlineSparseMapper] enabled (state=RUNNING)" << std::endl;
}

void OnlineSparseMapper::disable() {
  State cur = state_.load();
  if (cur != State::RUNNING) return;  // IDLE/PAUSED/FINALIZED → no-op

  state_.store(State::PAUSED);

  // 推 PAUSE sentinel, 等 worker 完成 incremental optim.
  {
    std::lock_guard<std::mutex> lk(op_done_mutex_);
    pause_done_ = false;
  }
  queue_.push(QueueItem{CtrlSignal::PAUSE});

  {
    std::unique_lock<std::mutex> lk(op_done_mutex_);
    op_done_cv_.wait(lk, [this] { return pause_done_; });
  }

  std::cerr << "[OnlineSparseMapper] disabled (state=PAUSED, " << num_consumed_.load()
            << " frames consumed)" << std::endl;
}

void OnlineSparseMapper::finalize() {
  State cur = state_.load();
  if (cur == State::FINALIZED) return;  // 幂等

  state_.store(State::FINALIZED);

  // 如果 worker 还没启动 (IDLE 且从未 enable), 无事可做.
  if (!worker_started_.load()) {
    std::cerr << "[OnlineSparseMapper] finalize on IDLE (never enabled), no-op" << std::endl;
    return;
  }

  {
    std::lock_guard<std::mutex> lk(op_done_mutex_);
    finalize_done_ = false;
  }
  queue_.push(QueueItem{CtrlSignal::FINAL});

  {
    std::unique_lock<std::mutex> lk(op_done_mutex_);
    op_done_cv_.wait(lk, [this] { return finalize_done_; });
  }

  std::cerr << "[OnlineSparseMapper] finalized (" << num_consumed_.load() << " frames consumed, "
            << num_keyframes_in_map() << " KFs, " << num_landmarks_in_map() << " landmarks)"
            << std::endl;
}

// ---------------------------------------------------------------------------
// push_marg_data (VIO 侧调用)
// ---------------------------------------------------------------------------
void OnlineSparseMapper::push_marg_data(MargData::Ptr data) {
  if (state_.load() != State::RUNNING) return;  // 非 RUNNING 状态丢弃
  if (!data) return;

  queue_.push(QueueItem{std::move(data)});
}

// ---------------------------------------------------------------------------
// 状态查询
// ---------------------------------------------------------------------------
size_t OnlineSparseMapper::num_keyframes_in_map() const {
  std::lock_guard<std::mutex> lk(snapshot_mutex_);
  return cached_snapshot_.keyframes.size();
}

size_t OnlineSparseMapper::num_landmarks_in_map() const {
  std::lock_guard<std::mutex> lk(snapshot_mutex_);
  return cached_snapshot_.landmarks.size();
}

SparseMap OnlineSparseMapper::get_map() const {
  std::lock_guard<std::mutex> lk(snapshot_mutex_);
  return cached_snapshot_;
}

size_t OnlineSparseMapper::get_keyframe_positions(double* out_xyz, size_t max_n) const {
  if (!out_xyz || max_n == 0) return 0;
  std::lock_guard<std::mutex> lk(snapshot_mutex_);
  size_t n = std::min(max_n, cached_snapshot_.keyframes.size());
  for (size_t i = 0; i < n; ++i) {
    const auto& t = cached_snapshot_.keyframes[i].T_w_i.translation();
    out_xyz[3 * i + 0] = t.x();
    out_xyz[3 * i + 1] = t.y();
    out_xyz[3 * i + 2] = t.z();
  }
  return n;
}

size_t OnlineSparseMapper::get_landmark_positions(double* out_xyz, size_t max_n) const {
  if (!out_xyz || max_n == 0) return 0;
  std::lock_guard<std::mutex> lk(snapshot_mutex_);
  size_t n = std::min(max_n, cached_snapshot_.landmarks.size());
  for (size_t i = 0; i < n; ++i) {
    const auto& p = cached_snapshot_.landmarks[i].position_world;
    out_xyz[3 * i + 0] = p.x();
    out_xyz[3 * i + 1] = p.y();
    out_xyz[3 * i + 2] = p.z();
  }
  return n;
}

// ---------------------------------------------------------------------------
// Worker loop
// ---------------------------------------------------------------------------
void OnlineSparseMapper::worker_loop() {
  std::cerr << "[OnlineSparseMapper] worker thread started" << std::endl;

  while (true) {
    QueueItem item;
    queue_.pop(item);

    if (std::holds_alternative<CtrlSignal>(item)) {
      auto sig = std::get<CtrlSignal>(item);

      if (sig == CtrlSignal::TERMINATE) {
        std::cerr << "[OnlineSparseMapper] worker got TERMINATE, exiting" << std::endl;
        return;
      }

      if (sig == CtrlSignal::PAUSE) {
        do_incremental_optim();
        update_cached_snapshot();
        {
          std::lock_guard<std::mutex> lk(op_done_mutex_);
          pause_done_ = true;
        }
        op_done_cv_.notify_all();
        continue;
      }

      if (sig == CtrlSignal::FINAL) {
        do_final_optim();
        update_cached_snapshot();
        {
          std::lock_guard<std::mutex> lk(op_done_mutex_);
          finalize_done_ = true;
        }
        op_done_cv_.notify_all();
        continue;
      }
    }

    // 数据路径.
    auto data = std::get<MargData::Ptr>(item);
    if (!data) continue;

    // 状态可能在推过来和取出来之间变 (race), 再 check 一次.
    if (state_.load() != State::RUNNING) continue;

    // 第一次收到数据时记开始时间.
    if (scan_start_ns_ == 0 && !data->kfs_all.empty()) {
      scan_start_ns_ = *data->kfs_all.begin();
    }
    if (!data->kfs_all.empty()) {
      last_consumed_t_ns_ = *data->kfs_all.rbegin();
    }

    // KF 上限保护.
    if (mapper_->getFramePoses().size() >= cfg_.max_kfs) {
      static bool warned = false;
      if (!warned) {
        std::cerr << "[OnlineSparseMapper] max_kfs=" << cfg_.max_kfs
                  << " reached, dropping new MargData" << std::endl;
        warned = true;
      }
      continue;
    }

    // --- W2 要补的地方: 真正塞给 NfrMapper ---
    // W1 阶段: 只计数, 不实际处理.
    mapper_->addMargData(data);
    num_consumed_.fetch_add(1);

    // Loop closure 尝试 (每新 MargData 处理完, 对应新 KF 进入 frame_poses)
    try_loop_close();

    kfs_since_last_optim_++;
    if (kfs_since_last_optim_ >= cfg_.optim_every_n_kf) {
      kfs_since_last_optim_ = 0;
      do_incremental_optim();
      update_cached_snapshot();
    }
  }
}

// ---------------------------------------------------------------------------
// Optim
//
// NfrMapper pipeline 分两类操作:
//   - 轻量 (per MargData): addMargData → processMargData → extractNonlinearFactors
//     只填 mapper_ 的 frame_poses + factors, 不碰 lmdb.
//   - 重量 (batch): detect_keypoints + match_stereo + match_all + build_tracks + setup_opt
//     这些操作会清空并重建 feature_corners/feature_matches/feature_tracks/lmdb,
//     把目前累积的所有图像重新算一遍, 耗时 O(N).
//
// 两种策略由 cfg_.live_landmarks 控制:
//   live_landmarks=false: incremental 只跑 optimize(10) (省 CPU, scan 中无点云)
//   live_landmarks=true : incremental 也跑完整 pipeline (UX 好, CPU 高)
//   final_optim: 不管 live_landmarks 是啥, 都跑完整 pipeline (保证最终地图完整)
//
// D3 回滚: 每次优化前 backup frame_poses, 优化后检查 is_optim_result_sane();
//          若不合理, 恢复到 backup (保 UX 不被毁图).
// ---------------------------------------------------------------------------

void OnlineSparseMapper::do_incremental_optim() {
  const size_t n_kfs = mapper_->getFramePoses().size();
  if (n_kfs < 2) return;

  if (cfg_.rollback_on_divergence) backup_mapper_state();

  // 残差阈值: 优化后若比优化前的 1.5 倍还大, 判为发散. 另外优化前若已爆表
  // (>1e7), 直接跳过 optim (保当前 pose, 等更多数据来再试).
  constexpr double kResidualExplosion = 1.0e7;
  constexpr double kResidualGrowthFactor = 1.5;
  double err_before = compute_total_residual();
  if (err_before > kResidualExplosion) {
    std::cerr << "[OnlineSparseMapper] residual pre-optim = " << err_before
              << " > " << kResidualExplosion << ", skipping (保 pose 不动)" << std::endl;
    return;
  }

  try {
    // 注意: 不在 incremental_optim 里用 CoutSilencer. worker 线程里切换 std::cout.rdbuf()
    //   是全局副作用, 会吞掉主线程此时打印的 ATE / Total runtime 等输出.
    //   NfrMapper 内部 LM 日志刷屏接受, 需要可以后续用 verbosity flag 替代.
    if (cfg_.live_landmarks) {
      std::cerr << "[OnlineSparseMapper] live pipeline @ " << n_kfs << " KFs..." << std::endl;
      // 关键: 清 lmdb, 否则每次 setup_opt 都 addLandmark, 累积 N 次重复点.
      mapper_->lmdb.clear();
      mapper_->feature_corners.clear();
      mapper_->feature_matches.clear();
      mapper_->detect_keypoints();
      mapper_->feature_matches.clear();
      mapper_->match_stereo();
      mapper_->match_all();
      mapper_->build_tracks();
      mapper_->setup_opt();
      mapper_->optimize(10);
    } else {
      mapper_->optimize(10);
    }
  } catch (const std::exception& e) {
    std::cerr << "[OnlineSparseMapper] incremental optim threw: " << e.what() << std::endl;
    if (cfg_.rollback_on_divergence) restore_mapper_state();
    return;
  }

  if (cfg_.rollback_on_divergence) {
    double err_after = compute_total_residual();
    if (!is_optim_result_sane()) {
      std::cerr << "[OnlineSparseMapper] BA diverged (pose insane), rolling back" << std::endl;
      restore_mapper_state();
      return;
    }
    if (err_after > err_before * kResidualGrowthFactor && err_after > 1e4) {
      std::cerr << "[OnlineSparseMapper] BA ineffective (err " << err_before << " → " << err_after
                << "), rolling back" << std::endl;
      restore_mapper_state();
      return;
    }
  }

  std::cerr << "[OnlineSparseMapper] incremental optim done, " << n_kfs << " KFs" << std::endl;
}

void OnlineSparseMapper::do_final_optim() {
  const size_t n_kfs = mapper_->getFramePoses().size();
  if (n_kfs < 2) return;

  if (cfg_.rollback_on_divergence) backup_mapper_state();
  double err_before = compute_total_residual();

  try {
    // Final 永远跑完整 pipeline, 保证最终地图有 landmarks.
    CoutSilencer silence;
    std::cerr << "[OnlineSparseMapper] final: detect_keypoints..." << std::endl;
    // 清 lmdb (见 do_incremental_optim 的注释)
    mapper_->lmdb.clear();
    mapper_->feature_corners.clear();
    mapper_->feature_matches.clear();
    mapper_->detect_keypoints();

    std::cerr << "[OnlineSparseMapper] final: match_stereo + match_all..." << std::endl;
    mapper_->feature_matches.clear();
    mapper_->match_stereo();
    mapper_->match_all();

    std::cerr << "[OnlineSparseMapper] final: build_tracks + setup_opt..." << std::endl;
    mapper_->build_tracks();
    mapper_->setup_opt();

    std::cerr << "[OnlineSparseMapper] final: optimize..." << std::endl;
    mapper_->optimize();  // D2: 默认迭代数
  } catch (const std::exception& e) {
    std::cerr << "[OnlineSparseMapper] final optim threw: " << e.what() << std::endl;
    if (cfg_.rollback_on_divergence) restore_mapper_state();
    return;
  }

  if (cfg_.rollback_on_divergence) {
    double err_after = compute_total_residual();
    if (!is_optim_result_sane()) {
      std::cerr << "[OnlineSparseMapper] final BA diverged (pose insane), rolling back" << std::endl;
      restore_mapper_state();
      return;
    }
    if (err_after > err_before * 1.5 && err_after > 1e4) {
      std::cerr << "[OnlineSparseMapper] final BA ineffective (err " << err_before << " → "
                << err_after << "), rolling back (landmarks 仍会保留)" << std::endl;
      restore_mapper_state();
      return;
    }
  }

  std::cerr << "[OnlineSparseMapper] final optim done, " << n_kfs << " KFs" << std::endl;
}

bool OnlineSparseMapper::is_optim_result_sane() const {
  // 几何合理性: 所有 frame pose translation NaN/Inf/过大都算发散.
  constexpr double kMaxTrans = 1.0e4;  // 10 km 保守兜底
  for (const auto& kv : mapper_->getFramePoses()) {
    const Eigen::Vector3d& t = kv.second.getPose().translation();
    if (!t.allFinite()) return false;
    if (t.norm() > kMaxTrans) return false;
  }
  return true;
}

// 计算当前 NfrMapper 的总残差 (rel_pose + roll_pitch).
// 用于判断 BA 是否"做无用功" (迭代前后残差没下降 → 回滚).
double OnlineSparseMapper::compute_total_residual() const {
  double rel_err = 0, rp_err = 0;
  try {
    mapper_->computeRelPose(rel_err);
    mapper_->computeRollPitch(rp_err);
  } catch (...) {
    return std::numeric_limits<double>::infinity();
  }
  return rel_err + rp_err;
}


void OnlineSparseMapper::backup_mapper_state() {
  // 深拷贝当前 frame_poses 到 backup.
  // 内存量级: 每 pose ~250B, 500 KF = 125 KB, 可忽略.
  backup_->frame_poses_snapshot = mapper_->getFramePoses();  // aligned_map 支持 copy
  backup_->valid = true;
}

void OnlineSparseMapper::restore_mapper_state() {
  if (!backup_->valid) {
    std::cerr << "[OnlineSparseMapper] restore skipped: no valid backup" << std::endl;
    return;
  }
  mapper_->getFramePoses() = backup_->frame_poses_snapshot;
  // lmdb 不还原: 若上次 pipeline 跑成功过, 它还在; 否则也没事, 下次重跑.
}

// ---------------------------------------------------------------------------
// Loop closure Path A: trajectory + KLT verification
//
// 每张新 KF 调一次 (worker_loop 的数据路径末尾):
//   1. 查所有历史 KF, 筛出 "时间足够远 + 距离足够近" 的候选
//   2. KLT 从新 KF 图像向候选图像 track, 看 inlier 数
//   3. 够 inlier 则加一条 RelPoseFactor (T 用 VIO 估的, 虽不准但闭环拓扑够消漂)
//   4. 冷却 30s 避免连续闭环
//
// 注意: 此修正只改 **mapper 的** frame_poses, 不改 VIO 实时 pose.
//       AR 显示仍走 VIO 原始 pose, 不跳帧.
// ---------------------------------------------------------------------------
void OnlineSparseMapper::try_loop_close() {
  if (cfg_.loop_mode == 0) return;
  if (cfg_.loop_mode != 1) return;  // mode=2 (Path B) TODO

  const auto& poses = mapper_->getFramePoses();
  if (poses.size() < 2) return;

  auto newest = poses.rbegin();
  int64_t new_t = newest->first;
  Eigen::Vector3d new_pos = newest->second.getPose().translation();

  constexpr int64_t kCooldownNs = 30LL * 1000000000LL;
  if (last_loop_close_t_ > 0 && new_t - last_loop_close_t_ < kCooldownNs) return;

  const int64_t kMinTimeGapNs = static_cast<int64_t>(cfg_.loop_min_time_gap_s * 1e9);
  const double kMaxDistM = cfg_.loop_max_dist_m;
  const int kMinKltInliers = cfg_.loop_min_klt_inliers;

  for (const auto& kv : poses) {
    int64_t old_t = kv.first;
    if (new_t - old_t < kMinTimeGapNs) continue;
    Eigen::Vector3d old_pos = kv.second.getPose().translation();
    double dist = (new_pos - old_pos).norm();
    if (dist > kMaxDistM) continue;

    // Step 1: KLT 验证 + 收集 inlier 点对
    std::vector<Eigen::Vector2d> new_px, old_px;
    int klt_inliers = klt_verify_pair(new_t, old_t, &new_px, &old_px);
    if (klt_inliers < kMinKltInliers) continue;

    // Step 2: 5-point RANSAC 几何估计 T_new_old (cam frame, translation up to scale)
    Sophus::SE3d T_new_old_cam;
    int ransac_inliers = estimate_rel_pose_ransac(new_px, old_px, &T_new_old_cam);
    if (ransac_inliers < 15) {
      std::cerr << "[Loop] candidate " << new_t << " ↔ " << old_t
                << " KLT ok (" << klt_inliers << ") but RANSAC weak (" << ransac_inliers
                << "), skip" << std::endl;
      continue;
    }

    // Step 3: 从 cam frame 转换到 body frame; translation 从 VIO 借 scale.
    //   T_new_old (body) = T_i_c * T_cnew_cold * T_c_i
    //   注意 opengv 输出的 T 已经是 T_cold_cnew (bearings1=old, bearings2=new convention)
    //   所以 T_cnew_cold = T_new_old_cam.inverse()
    Sophus::SE3d T_i_c = mapper_->calib.T_i_c[0].template cast<double>();
    Sophus::SE3d T_cnew_cold = T_new_old_cam.inverse();
    Sophus::SE3d T_new_old_body = T_i_c * T_cnew_cold * T_i_c.inverse();

    // Scale: opengv 的 translation 是单位向量, scale 用 VIO 估的距离
    Sophus::SE3d T_w_new = newest->second.getPose();
    Sophus::SE3d T_w_old = kv.second.getPose();
    Sophus::SE3d T_new_old_vio = T_w_new.inverse() * T_w_old;
    double vio_scale = T_new_old_vio.translation().norm();

    Eigen::Vector3d t_dir = T_new_old_body.translation().normalized();
    // 方向符号: opengv RANSAC 已做 cheirality check, 一般正确, 但 VIO 估计方向
    // 近似时做个 dot 检查兜底
    if (t_dir.dot(T_new_old_vio.translation().normalized()) < 0) t_dir = -t_dir;
    T_new_old_body.translation() = t_dir * vio_scale;

    // Step 4: 构造 loop factor, cov_inv 比 VIO odometry 高一两个量级 (几何估计更准)
    RelPoseFactor f;
    f.t_i_ns = new_t;
    f.t_j_ns = old_t;
    f.T_i_j = T_new_old_body;
    f.cov_inv = Sophus::Matrix6d::Identity() * 10000.0;  // 高信心, 压过 odometry
    mapper_->rel_pose_factors.push_back(f);

    num_loops_closed_++;
    last_loop_close_t_ = new_t;

    Eigen::Vector3d delta = T_new_old_body.translation() - T_new_old_vio.translation();
    std::cerr << "[Loop] #" << num_loops_closed_ << " closed " << new_t << " ↔ " << old_t
              << " (dist=" << dist << "m, KLT=" << klt_inliers << ", RANSAC=" << ransac_inliers
              << ", geom-vio δ=" << delta.norm() * 1000 << "mm)" << std::endl;
    return;
  }
}

int OnlineSparseMapper::klt_verify_pair(int64_t new_t, int64_t old_t,
                                        std::vector<Eigen::Vector2d>* out_new_px,
                                        std::vector<Eigen::Vector2d>* out_old_px) const {
  auto new_it = mapper_->img_data.find(new_t);
  auto old_it = mapper_->img_data.find(old_t);
  if (new_it == mapper_->img_data.end() || old_it == mapper_->img_data.end()) return 0;

  const auto& new_img_data = new_it->second->img_data;
  const auto& old_img_data = old_it->second->img_data;
  if (new_img_data.empty() || old_img_data.empty()) return 0;
  if (!new_img_data[0].img || !old_img_data[0].img) return 0;

  const auto& new_raw = *new_img_data[0].img;
  const auto& old_raw = *old_img_data[0].img;

  // uint16 → uint8 (Basalt 内部存 16-bit, OpenCV KLT 要 8-bit)
  cv::Mat new_cv(new_raw.h, new_raw.w, CV_8U);
  cv::Mat old_cv(old_raw.h, old_raw.w, CV_8U);
  {
    uint8_t* d1 = new_cv.ptr<uint8_t>();
    const uint16_t* s1 = new_raw.ptr;
    for (size_t i = 0; i < new_raw.size(); i++) d1[i] = s1[i] >> 8;
    uint8_t* d2 = old_cv.ptr<uint8_t>();
    const uint16_t* s2 = old_raw.ptr;
    for (size_t i = 0; i < old_raw.size(); i++) d2[i] = s2[i] >> 8;
  }

  // 新 KF 上检一批 Shi-Tomasi 角点 (轻量, 比 FAST 稳)
  std::vector<cv::Point2f> new_pts;
  cv::goodFeaturesToTrack(new_cv, new_pts, 100, 0.01, 8);
  if (new_pts.size() < 30) return 0;  // 本来角点就不够, 不用 track 了

  // KLT 新 → 老
  std::vector<cv::Point2f> old_pts;
  std::vector<uchar> status;
  std::vector<float> err;
  cv::calcOpticalFlowPyrLK(new_cv, old_cv, new_pts, old_pts, status, err,
                           cv::Size(21, 21), 3);

  // Forward-Backward consistency: 老 → 新 回验证
  std::vector<cv::Point2f> back_pts;
  std::vector<uchar> status_back;
  std::vector<float> err_back;
  cv::calcOpticalFlowPyrLK(old_cv, new_cv, old_pts, back_pts, status_back, err_back,
                           cv::Size(21, 21), 3);

  int inliers = 0;
  constexpr float kFBThresh = 1.5f;  // forward-backward 像素误差阈值
  for (size_t i = 0; i < status.size(); i++) {
    if (!status[i] || !status_back[i]) continue;
    float dx = back_pts[i].x - new_pts[i].x;
    float dy = back_pts[i].y - new_pts[i].y;
    if (dx * dx + dy * dy < kFBThresh * kFBThresh) {
      inliers++;
      if (out_new_px && out_old_px) {
        out_new_px->emplace_back(new_pts[i].x, new_pts[i].y);
        out_old_px->emplace_back(old_pts[i].x, old_pts[i].y);
      }
    }
  }

  return inliers;
}

int OnlineSparseMapper::estimate_rel_pose_ransac(
    const std::vector<Eigen::Vector2d>& new_px,
    const std::vector<Eigen::Vector2d>& old_px,
    Sophus::SE3d* T_new_old_cam) const {
  if (new_px.size() < 10 || new_px.size() != old_px.size()) return 0;

  // 把像素 unproject 为 bearing vectors (走 Basalt 的相机模型, 兼容任意模型包括 fisheye)
  opengv::bearingVectors_t bearings_old, bearings_new;
  bearings_old.reserve(new_px.size());
  bearings_new.reserve(new_px.size());
  for (size_t i = 0; i < new_px.size(); i++) {
    Eigen::Vector4d b_new_4, b_old_4;
    bool v1 = mapper_->calib.intrinsics[0].unproject(new_px[i], b_new_4);
    bool v2 = mapper_->calib.intrinsics[0].unproject(old_px[i], b_old_4);
    if (!v1 || !v2) continue;
    bearings_new.push_back(b_new_4.head<3>().normalized());
    bearings_old.push_back(b_old_4.head<3>().normalized());
  }
  if (bearings_new.size() < 10) return 0;

  // STEWENIUS 5-point RANSAC (bearings1=old 对应 frame 1, bearings2=new 对应 frame 2)
  //   opengv 输出 T_f1_f2 = T_cold_cnew (把 cnew 的 3D 点转到 cold 坐标系)
  opengv::relative_pose::CentralRelativeAdapter adapter(bearings_old, bearings_new);
  opengv::sac::Ransac<opengv::sac_problems::relative_pose::CentralRelativePoseSacProblem> ransac;
  auto prob = std::make_shared<opengv::sac_problems::relative_pose::CentralRelativePoseSacProblem>(
      adapter, opengv::sac_problems::relative_pose::CentralRelativePoseSacProblem::STEWENIUS);
  ransac.sac_model_ = prob;
  // threshold: 1 - cos(angular_thresh). 0.5° 角度阈值 ≈ 3.8e-5
  ransac.threshold_ = 1.0 - std::cos(0.5 * M_PI / 180.0);
  ransac.max_iterations_ = 200;

  if (!ransac.computeModel()) return 0;
  if (ransac.inliers_.size() < 10) return static_cast<int>(ransac.inliers_.size());

  // 非线性 refine (提升精度; 仅用 inliers)
  adapter.sett12(ransac.model_coefficients_.topRightCorner<3, 1>());
  adapter.setR12(ransac.model_coefficients_.topLeftCorner<3, 3>());
  auto refined = opengv::relative_pose::optimize_nonlinear(adapter, ransac.inliers_);

  // T_cold_cnew: translation 已 normalize (essential matrix 本来就是 up-to-scale)
  *T_new_old_cam = Sophus::SE3d(refined.topLeftCorner<3, 3>(),
                                refined.topRightCorner<3, 1>().normalized());
  return static_cast<int>(ransac.inliers_.size());
}

// ---------------------------------------------------------------------------
// Snapshot 缓存
// ---------------------------------------------------------------------------
void OnlineSparseMapper::update_cached_snapshot() {
  std::lock_guard<std::mutex> lk(snapshot_mutex_);
  cached_snapshot_ = build_snapshot_locked();
}

SparseMap OnlineSparseMapper::build_snapshot_locked() const {
  SparseMap m;
  m.scan_start_ns = scan_start_ns_;
  m.scan_end_ns = last_consumed_t_ns_;
  m.num_marg_frames_consumed = num_consumed_.load();
  m.schema_version = "1.0";

  // Keyframes: NfrMapper::getFramePoses 返回 aligned_map<int64_t, PoseStateWithLin>
  for (const auto& kv : mapper_->getFramePoses()) {
    SparseMap::Keyframe kf;
    kf.t_ns = kv.first;
    kf.T_w_i = kv.second.getPose();
    m.keyframes.push_back(kf);
  }

  // Landmarks: 复用 BundleAdjustmentBase::get_current_points 直接拿世界坐标.
  //   内部走 lmdb.getHostKfs() → unproject(direction)/inv_dist → T_w_c → p_world
  //
  //   过滤 NaN/Inf: 退化 landmark (depth 极近或极远) 通过 unproject/inv_dist 可能产生
  //   非有限值. 这些不是有用数据, 且会污染 JSON (JSON 不支持 inf/nan).
  Eigen::aligned_vector<Eigen::Vector3d> pts;
  std::vector<int> ids;
  mapper_->template get_current_points<double>(pts, ids);
  m.landmarks.reserve(pts.size());
  size_t dropped = 0;
  for (size_t i = 0; i < pts.size(); ++i) {
    if (!pts[i].allFinite()) {
      dropped++;
      continue;
    }
    SparseMap::Landmark lm;
    lm.id = ids[i];
    lm.position_world = pts[i];
    m.landmarks.push_back(lm);
  }
  if (dropped > 0) {
    // 不打 cerr (snapshot 可能高频刷新, 避免刷屏). 如需诊断调成 if (dropped>100) 打一次.
  }

  return m;
}

// ---------------------------------------------------------------------------
// JSON 持久化 (W3 实现, W1 占位)
// ---------------------------------------------------------------------------
bool OnlineSparseMapper::save_json(const std::string& path) const {
  SparseMap m = get_map();

  std::ofstream os(path);
  if (!os.is_open()) {
    std::cerr << "[OnlineSparseMapper] save_json: cannot open " << path << std::endl;
    return false;
  }

  // W3 TODO: 用 cereal 或手写 JSON. W1 占位: 简单格式.
  os << "{\n";
  os << "  \"schema_version\": \"" << m.schema_version << "\",\n";
  os << "  \"scan_meta\": {\n";
  os << "    \"start_ns\": " << m.scan_start_ns << ",\n";
  os << "    \"end_ns\": " << m.scan_end_ns << ",\n";
  os << "    \"num_marg_frames_consumed\": " << m.num_marg_frames_consumed << "\n";
  os << "  },\n";
  os << "  \"keyframes\": [";
  for (size_t i = 0; i < m.keyframes.size(); ++i) {
    const auto& kf = m.keyframes[i];
    const auto& t = kf.T_w_i.translation();
    const auto& q = kf.T_w_i.unit_quaternion();
    os << (i == 0 ? "\n" : ",\n");
    os << "    {\"t_ns\": " << kf.t_ns << ", \"T_w_i\": [" << t.x() << "," << t.y() << ","
       << t.z() << "," << q.x() << "," << q.y() << "," << q.z() << "," << q.w() << "]}";
  }
  os << "\n  ],\n";
  os << "  \"landmarks\": [";
  for (size_t i = 0; i < m.landmarks.size(); ++i) {
    const auto& lm = m.landmarks[i];
    os << (i == 0 ? "\n" : ",\n");
    os << "    {\"id\": " << lm.id << ", \"p_world\": [" << lm.position_world.x() << ","
       << lm.position_world.y() << "," << lm.position_world.z() << "]}";
  }
  os << "\n  ]\n";
  os << "}\n";
  return true;
}

std::optional<SparseMap> OnlineSparseMapper::load_json(const std::string& path) {
  // W3 TODO: 真的反序列化. W1 占位.
  std::ifstream is(path);
  if (!is.is_open()) return std::nullopt;
  // ... 实际 parse 由 W3 补 (或用 nlohmann::json).
  (void)path;
  return std::nullopt;
}

}  // namespace basalt
