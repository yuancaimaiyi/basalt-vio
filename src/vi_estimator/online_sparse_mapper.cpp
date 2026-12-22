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

#include <basalt/vi_estimator/nfr_mapper.h>

namespace basalt {

// W3 占位结构, 本期暂未使用.
struct OnlineSparseMapper::Backup {
  Eigen::aligned_map<int64_t, PoseStateWithLin<double>> frame_poses_snapshot;
  // TODO(W3): landmark snapshot 如需要
};

// ---------------------------------------------------------------------------
// resolve_config: 从 VioConfig 的 mapper_online_* 字段抽取 ResolvedConfig.
// ---------------------------------------------------------------------------
OnlineSparseMapper::ResolvedConfig OnlineSparseMapper::resolve_config(const VioConfig& c) {
  ResolvedConfig r;
  r.enable_at_start = c.mapper_online_enable_at_start;
  r.optim_every_n_kf = static_cast<size_t>(std::max(1, c.mapper_online_optim_every_n_kf));
  r.max_kfs = static_cast<size_t>(std::max(1, c.mapper_online_max_kfs));
  r.queue_capacity = static_cast<size_t>(std::max(1, c.mapper_online_queue_capacity));
  r.rollback_on_divergence = c.mapper_online_rollback_on_divergence;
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

    kfs_since_last_optim_++;
    if (kfs_since_last_optim_ >= cfg_.optim_every_n_kf) {
      kfs_since_last_optim_ = 0;
      do_incremental_optim();
      update_cached_snapshot();
    }
  }
}

// ---------------------------------------------------------------------------
// Optim (W2)
//
// NfrMapper 的 pipeline 分两类操作:
//   - 轻量 (per MargData): addMargData → processMargData → extractNonlinearFactors
//       (本函数外, 由 worker_loop 主循环调用)
//     只填 mapper_ 的 frame_poses + factors, 不碰 lmdb (landmarks).
//   - 重量 (batch): detect_keypoints + match_stereo + match_all + build_tracks + setup_opt
//     这些操作会清空并重建 feature_corners/feature_matches/feature_tracks/lmdb,
//     一次就把目前累积的所有图像重新算一遍, 耗时随 KF 数 O(N log N).
//
// 策略:
//   incremental_optim: 只跑 optimize(10) 走 pose graph + relpose + rollpitch factors.
//     这样 frame_poses 不断 refine, 但 landmarks 一直是空 (lmdb 还没 build).
//   final_optim: 跑完整 detect → match → tracks → setup → optimize, 产出 landmarks.
//     只在用户按"完成扫描" 时触发一次, 可以承担 1-5s 代价.
// ---------------------------------------------------------------------------

void OnlineSparseMapper::do_incremental_optim() {
  const size_t n_kfs = mapper_->getFramePoses().size();
  if (n_kfs < 2) return;

  try {
    // 轻量 pose graph 优化, 不动 lmdb.
    mapper_->optimize(10);
  } catch (const std::exception& e) {
    std::cerr << "[OnlineSparseMapper] incremental optim threw: " << e.what() << std::endl;
    return;
  }

  std::cerr << "[OnlineSparseMapper] incremental optim done, " << n_kfs << " KFs" << std::endl;
}

void OnlineSparseMapper::do_final_optim() {
  const size_t n_kfs = mapper_->getFramePoses().size();
  if (n_kfs < 2) return;

  try {
    // 完整 batch pipeline: 从 img_data 里的图像重新检测/匹配/track/优化.
    // 一次性产出稠密 landmarks.
    std::cerr << "[OnlineSparseMapper] final: detect_keypoints..." << std::endl;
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
    return;
  }

  std::cerr << "[OnlineSparseMapper] final optim done, " << n_kfs << " KFs" << std::endl;
}

bool OnlineSparseMapper::is_optim_result_sane() const {
  // W3 TODO: NaN/Inf 检查 + translation 阈值 + reproj residual 对比.
  return true;
}

void OnlineSparseMapper::backup_mapper_state() {
  // W3 TODO: 复制 mapper_->getFramePoses() 到 backup_->frame_poses_snapshot
}

void OnlineSparseMapper::restore_mapper_state() {
  // W3 TODO: 把 backup_->frame_poses_snapshot 写回 mapper_->getFramePoses()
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
  Eigen::aligned_vector<Eigen::Vector3d> pts;
  std::vector<int> ids;
  mapper_->template get_current_points<double>(pts, ids);
  m.landmarks.reserve(pts.size());
  for (size_t i = 0; i < pts.size(); ++i) {
    SparseMap::Landmark lm;
    lm.id = ids[i];
    lm.position_world = pts[i];
    m.landmarks.push_back(lm);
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
