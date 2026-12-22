/**
 * Online Sparse Mapper — 持续消费 VIO 的 MargData, 维护一个"活的"稀疏地图.
 *
 * 配合 VIO 把 Basalt 从 "纯 VIO" 升级为 "VI-SLAM". 单向数据流 VIO → Mapper,
 * Mapper 不 feedback, AR 显示不跳帧. 底层复用 NfrMapper 作为优化引擎, 不写新算法.
 *
 * 详细设计见 basalt-notes/ONLINE_SPARSE_MAPPER_DESIGN_ZH.md.
 *
 * 状态机:
 *   IDLE  ──enable()──▶ RUNNING
 *   RUNNING ──disable()─▶ PAUSED  (做一次 incremental optim)
 *   PAUSED ──enable()──▶ RUNNING  (保留 NfrMapper 状态, 续扫)
 *   RUNNING/PAUSED ─finalize()▶ FINALIZED (大 BA, 之后不可再 enable)
 */

#pragma once

#include <atomic>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <variant>
#include <vector>

#include <Eigen/Core>
#include <sophus/se3.hpp>
#include <tbb/concurrent_queue.h>

#include <basalt/calibration/calibration.hpp>
#include <basalt/utils/imu_types.h>  // MargData
#include <basalt/utils/vio_config.h>

namespace basalt {

class NfrMapper;  // fwd decl, 避免拉 nfr_mapper.h 到用户头文件

/**
 * 单次 scan 产出的稀疏地图数据 (POD 风格, 可复制).
 * 决策 D5: A 最小几何 + D 元信息.
 */
struct SparseMap {
  struct Landmark {
    int64_t id = 0;
    Eigen::Vector3d position_world = Eigen::Vector3d::Zero();
  };

  struct Keyframe {
    int64_t t_ns = 0;
    Sophus::SE3d T_w_i;  // IMU pose in world
  };

  // -- 几何 (D5-A: 最小集) --
  std::vector<Landmark> landmarks;
  std::vector<Keyframe> keyframes;

  // -- 元信息 (D5-D) --
  int64_t scan_start_ns = 0;
  int64_t scan_end_ns = 0;
  size_t num_marg_frames_consumed = 0;
  std::string basalt_commit;      // 产出此图的 Basalt 版本 (若编译时注入)
  std::string vio_config_hash;    // VioConfig sha256, 供复现追溯
  std::string schema_version = "1.0";

  size_t size_bytes_estimate() const {
    return landmarks.size() * sizeof(Landmark) + keyframes.size() * sizeof(Keyframe);
  }
};

/**
 * 在线稀疏 mapper. 一个 Basalt 进程里典型只有一个实例.
 *
 * 线程安全: enable()/disable()/finalize()/push_marg_data()/get_map()/状态查询
 * 都可从任意线程调用. 内部 worker 线程负责所有对 NfrMapper 的实际变更.
 */
class OnlineSparseMapper {
 public:
  // 决策 D1: 可调参数从 VioConfig 的 mapper_online_* 字段抽取.
  struct ResolvedConfig {
    bool enable_at_start = false;
    bool live_landmarks = true;   // scan 中跑完整 pipeline, 点云增量可见
    size_t optim_every_n_kf = 20;
    size_t max_kfs = 5000;
    size_t queue_capacity = 64;
    bool rollback_on_divergence = true;
    // Loop closure
    int loop_mode = 0;                    // 0=off 1=trajectory+KLT 2=HashBow (TODO)
    double loop_min_time_gap_s = 20.0;    // KF 间最小时间 (防 adjacent 伪 loop)
    double loop_max_dist_m = 1.0;         // mode=1 的距离判据
    int loop_min_klt_inliers = 30;        // KLT 验证最小 inlier 数
  };

  // 从 VioConfig 的 mapper_online_* 字段抽取 ResolvedConfig.
  static ResolvedConfig resolve_config(const VioConfig& c);

  OnlineSparseMapper(const Calibration<double>& calib, const VioConfig& vio_cfg,
                     const ResolvedConfig& my_cfg);
  ~OnlineSparseMapper();

  // 不可复制/移动 (持有线程 + queue).
  OnlineSparseMapper(const OnlineSparseMapper&) = delete;
  OnlineSparseMapper& operator=(const OnlineSparseMapper&) = delete;

  // ---- 状态 ------------------------------------------------------------
  enum class State { IDLE, RUNNING, PAUSED, FINALIZED };
  State state() const { return state_.load(); }
  bool is_running() const { return state() == State::RUNNING; }

  // ---- 生命周期控制 (D4-A 语义 A) ---------------------------------------
  // 开始/继续接收 marg_data.
  //   IDLE   → RUNNING (懒启动 worker)
  //   PAUSED → RUNNING (保留 NfrMapper 状态, 续扫)
  //   RUNNING → no-op
  //   FINALIZED → CHECK fail
  void enable();

  // 暂停接收 + 跑一次 incremental optim. 阻塞 <500ms (预期).
  //   RUNNING → PAUSED
  //   IDLE/PAUSED/FINALIZED → no-op
  void disable();

  // 跑一次 final BA + 固化地图. 阻塞 1-3s (预期).
  // 任何状态都可调. 调用后 state=FINALIZED, 之后 enable() 会 CHECK fail.
  void finalize();

  // ---- VIO 侧推数据 (由 sqrt_keypoint_vio.cpp::marginalize() 调用) --------
  // state != RUNNING 时直接丢弃. 队列满时阻塞 push.
  void push_marg_data(MargData::Ptr data);

  // ---- 状态查询 (线程安全) ---------------------------------------------
  size_t num_keyframes_in_map() const;
  size_t num_landmarks_in_map() const;
  size_t num_marg_frames_consumed() const { return num_consumed_.load(); }

  // 返回"最近一次 optim 结束时"的地图副本.
  SparseMap get_map() const;

  // 轻量接口 (Unity 热力图/C-ABI 友好): 填入 KF 的 (x, y, z) 到用户预分配 buffer.
  //   - out_xyz: 必须有 max_n * 3 个 double 空间
  //   - 返回实际写入的 KF 数 (<= max_n)
  //   - 零拷贝, 一次 mutex, 比 get_map() 快得多, 适合 30Hz 轮询
  size_t get_keyframe_positions(double* out_xyz, size_t max_n) const;

  // 同上, 批量返回 landmark 世界坐标. 用于 Unity 点云渲染.
  //   - 已过滤 NaN/Inf
  //   - 返回实际写入数 (<= max_n, 多余截断)
  size_t get_landmark_positions(double* out_xyz, size_t max_n) const;

  // ---- 持久化 (D5-A+D) -------------------------------------------------
  bool save_json(const std::string& path) const;
  static std::optional<SparseMap> load_json(const std::string& path);

 private:
  // Worker 队列元素: 要么是 MargData, 要么是控制信号.
  enum class CtrlSignal { PAUSE, FINAL, TERMINATE };
  using QueueItem = std::variant<MargData::Ptr, CtrlSignal>;

  ResolvedConfig cfg_;
  std::unique_ptr<NfrMapper> mapper_;
  tbb::concurrent_bounded_queue<QueueItem> queue_;
  std::thread worker_;

  std::atomic<State> state_{State::IDLE};
  std::atomic<size_t> num_consumed_{0};
  std::atomic<bool> worker_started_{false};

  // Worker 内部使用 (只在 worker thread 访问):
  size_t kfs_since_last_optim_ = 0;
  int64_t scan_start_ns_ = 0;
  int64_t last_consumed_t_ns_ = 0;

  // CV 用于 disable/finalize 等 worker 完成对应操作.
  mutable std::mutex op_done_mutex_;
  std::condition_variable op_done_cv_;
  bool pause_done_ = false;
  bool finalize_done_ = false;

  // Cached snapshot 供 get_map() 读.
  mutable std::mutex snapshot_mutex_;
  SparseMap cached_snapshot_;

  // D3 回滚 snapshot.
  struct Backup;
  std::unique_ptr<Backup> backup_;

  void worker_loop();
  void do_incremental_optim();
  void do_final_optim();
  bool is_optim_result_sane() const;
  double compute_total_residual() const;  // rel_pose + roll_pitch 残差之和
  void backup_mapper_state();
  void restore_mapper_state();
  void update_cached_snapshot();
  SparseMap build_snapshot_locked() const;  // 无锁调用, 需外层持锁

  // Loop closure (Path A: trajectory + KLT + 5-point RANSAC)
  void try_loop_close();
  // KLT 验证 + 可选输出匹配点对 (给 RANSAC 用).
  int klt_verify_pair(int64_t new_t, int64_t old_t,
                       std::vector<Eigen::Vector2d>* out_new_px = nullptr,
                       std::vector<Eigen::Vector2d>* out_old_px = nullptr) const;
  // 5-point RANSAC 从 2D-2D 匹配算几何相对 pose. 返回 inlier 数, 填 T_new_old (unit t).
  int estimate_rel_pose_ransac(const std::vector<Eigen::Vector2d>& new_px,
                                const std::vector<Eigen::Vector2d>& old_px,
                                Sophus::SE3d* T_new_old_cam) const;

  int64_t last_loop_close_t_ = 0;
  size_t num_loops_closed_ = 0;
};

}  // namespace basalt
