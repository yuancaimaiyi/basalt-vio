/**
 * Basalt Unity Bridge 实现.
 * 详情见 basalt-notes/UNITY_BRIDGE_ZH.md.
 */

#include <basalt/bridge/basalt_bridge.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include <Eigen/Core>
#include <sophus/se3.hpp>

#include <tbb/global_control.h>

#include <basalt/calibration/calibration.hpp>
#include <basalt/image/image.h>
#include <basalt/io/dataset_io.h>   // ImageData, Calibration JSON loader
#include <basalt/optical_flow/optical_flow.h>
#include <basalt/serialization/headers_serialization.h>
#include <basalt/utils/imu_types.h>
#include <basalt/utils/vio_config.h>
#include <basalt/vi_estimator/vio_estimator.h>

#ifdef BASALT_WITH_MAPPER
#include <basalt/vi_estimator/online_sparse_mapper.h>
#include <basalt/vi_estimator/sqrt_keypoint_vio.h>
#endif

namespace {

// ----------------------------------------------------------------
// 内部 handle 结构: 封装一个完整 Basalt pipeline.
// ----------------------------------------------------------------
struct BridgeContext {
  basalt::VioConfig config;
  basalt::Calibration<double> calib;

  // TBB 全局线程数限制 (眼镜必备, 否则 TBB 抢满 8 核 → thermal throttle → 反而更慢)
  std::unique_ptr<tbb::global_control> tbb_limit;

  basalt::OpticalFlowBase::Ptr opt_flow;
  basalt::VioEstimatorBase::Ptr vio;

  tbb::concurrent_bounded_queue<basalt::PoseVelBiasState<double>::Ptr> state_queue;

#ifdef BASALT_WITH_MAPPER
  std::shared_ptr<basalt::OnlineSparseMapper> mapper;
#endif

  // Pose cache (每次 get_pose 返回副本, 不 block 读)
  std::mutex pose_mutex;
  int64_t last_pose_t_ns = 0;
  Sophus::SE3d last_pose;      // T_w_i
  bool pose_fresh = false;      // 有新 pose 未读

  // 状态查询
  std::atomic<int> vio_state{0};  // 0=uninit, 1=initing, 2=tracking, 3=lost
  std::atomic<int> num_tracked{0};
  std::atomic<double> last_frame_ms{-1.0};

  // 消费线程
  std::thread state_consumer;
  std::atomic<bool> terminate{false};

  BridgeContext() = default;

  bool init(const char* config_path, const char* calib_path) {
    try {
      // 1. Load config JSON
      if (config_path && *config_path) config.load(config_path);
      // 2. Load calibration JSON
      if (calib_path && *calib_path) {
        std::ifstream os(calib_path, std::ios::binary);
        if (!os.is_open()) return false;
        cereal::JSONInputArchive archive(os);
        archive(calib);
      } else {
        return false;
      }

      // 3. 建 optical flow 前端
      opt_flow = basalt::OpticalFlowFactory::getOpticalFlow(config, calib);
      opt_flow->start();

      // 4. 建 VIO
      vio = basalt::VioEstimatorFactory::getVioEstimator(
          config, calib, basalt::constants::g,
          /*use_imu=*/true, /*use_double=*/false);
      vio->initialize(Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero());

      // 5. 挂队列
      opt_flow->output_queue = &vio->vision_data_queue;
      vio->out_state_queue = &state_queue;
      vio->opt_flow_depth_guess_queue = &opt_flow->input_depth_queue;
      vio->opt_flow_state_queue = &opt_flow->input_state_queue;
      vio->opt_flow_lm_bundle_queue = &opt_flow->input_lm_bundle_queue;

#ifdef BASALT_WITH_MAPPER
      // 6. 建 mapper (常驻 IDLE, Unity API 触发 enable)
      auto rc = basalt::OnlineSparseMapper::resolve_config(config);
      mapper = std::make_shared<basalt::OnlineSparseMapper>(calib, config, rc);
      if (auto vio_est = std::dynamic_pointer_cast<basalt::SqrtKeypointVioEstimator<double>>(vio)) {
        vio_est->set_online_mapper(mapper);
      } else if (auto vio_est = std::dynamic_pointer_cast<basalt::SqrtKeypointVioEstimator<float>>(vio)) {
        vio_est->set_online_mapper(mapper);
      }
#endif

      // 7. 启 state consumer thread (把 VIO 输出 copy 到 pose cache)
      state_consumer = std::thread(&BridgeContext::consume_states, this);

      vio_state.store(1);  // initializing
      return true;
    } catch (const std::exception& e) {
      std::cerr << "[basalt_bridge] init failed: " << e.what() << std::endl;
      return false;
    }
  }

  ~BridgeContext() {
    terminate.store(true);
    if (opt_flow) opt_flow->input_img_queue.push(nullptr);
    state_queue.push(nullptr);
    if (state_consumer.joinable()) state_consumer.join();
#ifdef BASALT_WITH_MAPPER
    if (mapper) {
      try { mapper->finalize(); } catch (...) {}
    }
#endif
  }

  void consume_states() {
    while (!terminate.load()) {
      basalt::PoseVelBiasState<double>::Ptr state;
      state_queue.pop(state);
      if (!state || terminate.load()) break;

      {
        std::lock_guard<std::mutex> lk(pose_mutex);
        last_pose_t_ns = state->t_ns;
        last_pose = state->T_w_i;
        pose_fresh = true;
      }
      // 若曾 initializing, 第一次 state 到来 → tracking
      int expected = 1;
      vio_state.compare_exchange_strong(expected, 2);
    }
  }
};

inline BridgeContext* ctx(BasaltHandle h) { return static_cast<BridgeContext*>(h); }

// uint8 → uint16 (左移 8 位, 和 Basalt dataset 读取格式一致)
inline basalt::ImageData make_image_data(const uint8_t* pixels, int w, int h, int stride) {
  basalt::ImageData id;
  id.img.reset(new basalt::ManagedImage<uint16_t>(w, h));
  uint16_t* dst = id.img->ptr;
  for (int y = 0; y < h; y++) {
    const uint8_t* row = pixels + y * stride;
    for (int x = 0; x < w; x++) {
      dst[y * w + x] = static_cast<uint16_t>(row[x]) << 8;
    }
  }
  return id;
}

}  // namespace

// ---------------------------- C ABI 实现 --------------------------------

extern "C" {

// 全局 TBB 线程限制 (必须在任何 BridgeContext 之前设).
// 多次调用覆盖上次; destroy 不会重置.
static std::unique_ptr<tbb::global_control> g_tbb_limit;
static std::mutex g_tbb_limit_mutex;

int basalt_set_num_threads(int n) {
  if (n <= 0) return -1;
  std::lock_guard<std::mutex> lk(g_tbb_limit_mutex);
  g_tbb_limit = std::make_unique<tbb::global_control>(
      tbb::global_control::max_allowed_parallelism,
      static_cast<size_t>(n));
  return 0;
}

BasaltHandle basalt_create(const char* config_path, const char* calib_path) {
  auto* c = new BridgeContext();
  if (!c->init(config_path, calib_path)) {
    delete c;
    return nullptr;
  }
  return c;
}

void basalt_destroy(BasaltHandle h) {
  if (h) delete ctx(h);
}

int basalt_vio_reset(BasaltHandle h) {
  if (!h) return -1;
  // Basalt VIO 目前没有 clean reset API; scheduleResetState 是内部 hint
  ctx(h)->vio->scheduleResetState();
  ctx(h)->vio_state.store(1);
  return 0;
}

int basalt_push_image(BasaltHandle h, int cam_id, int64_t t_ns,
                      const uint8_t* pixels, int width, int height, int stride) {
  if (!h || !pixels || width <= 0 || height <= 0 || cam_id < 0) return -1;
  // 单路图像只送 cam_id 的槽; 其它槽留空. Basalt 预期 stereo pair, 单路暂不推送.
  // 推荐使用 basalt_push_stereo 一次推两路.
  (void)cam_id;
  (void)t_ns;
  (void)stride;
  return -1;  // 单路暂不支持, 用 push_stereo
}

int basalt_push_stereo(BasaltHandle h, int64_t t_ns,
                       const uint8_t* left, const uint8_t* right,
                       int width, int height, int stride) {
  if (!h || !left || !right || width <= 0 || height <= 0) return -1;
  auto* c = ctx(h);
  auto input = std::make_shared<basalt::OpticalFlowInput>(2);
  input->t_ns = t_ns;
  input->img_data[0] = make_image_data(left, width, height, stride);
  input->img_data[1] = make_image_data(right, width, height, stride);
  c->opt_flow->input_img_queue.push(input);
  return 0;
}

int basalt_push_imu(BasaltHandle h, int64_t t_ns,
                    double ax, double ay, double az,
                    double gx, double gy, double gz) {
  if (!h) return -1;
  auto imu = std::make_shared<basalt::ImuData<double>>();
  imu->t_ns = t_ns;
  imu->accel = Eigen::Vector3d(ax, ay, az);
  imu->gyro = Eigen::Vector3d(gx, gy, gz);
  ctx(h)->vio->addIMUToQueue(imu);
  return 0;
}

int basalt_get_pose(BasaltHandle h, double* out_pose) {
  if (!h || !out_pose) return -1;
  auto* c = ctx(h);
  std::lock_guard<std::mutex> lk(c->pose_mutex);
  if (c->last_pose_t_ns == 0) return -1;
  const auto& t = c->last_pose.translation();
  const auto q = c->last_pose.unit_quaternion();
  out_pose[0] = t.x();
  out_pose[1] = t.y();
  out_pose[2] = t.z();
  out_pose[3] = q.x();
  out_pose[4] = q.y();
  out_pose[5] = q.z();
  out_pose[6] = q.w();
  int ret = c->pose_fresh ? 1 : 0;
  c->pose_fresh = false;
  return ret;
}

int basalt_get_pose_timestamped(BasaltHandle h, int64_t* out_t_ns, double* out_pose) {
  if (!h || !out_t_ns || !out_pose) return -1;
  int ret = basalt_get_pose(h, out_pose);
  if (ret < 0) return ret;
  *out_t_ns = ctx(h)->last_pose_t_ns;
  return ret;
}

int basalt_get_cam_pose(BasaltHandle h, int cam_id, double* out_pose) {
  if (!h || !out_pose || cam_id < 0) return -1;
  auto* c = ctx(h);
  if (cam_id >= (int)c->calib.T_i_c.size()) return -1;

  std::lock_guard<std::mutex> lk(c->pose_mutex);
  if (c->last_pose_t_ns == 0) return -1;
  Sophus::SE3d T_w_c = c->last_pose * c->calib.T_i_c[cam_id];
  const auto& t = T_w_c.translation();
  const auto q = T_w_c.unit_quaternion();
  out_pose[0] = t.x();
  out_pose[1] = t.y();
  out_pose[2] = t.z();
  out_pose[3] = q.x();
  out_pose[4] = q.y();
  out_pose[5] = q.z();
  out_pose[6] = q.w();
  return 1;
}

int basalt_vio_state(BasaltHandle h) {
  if (!h) return -1;
  return ctx(h)->vio_state.load();
}

int basalt_num_tracked_features(BasaltHandle h) {
  if (!h) return -1;
  return ctx(h)->num_tracked.load();
}

double basalt_last_frame_latency_ms(BasaltHandle h) {
  if (!h) return -1.0;
  return ctx(h)->last_frame_ms.load();
}

// ---- Mapper APIs: Android 返回 -2 ----

#ifdef BASALT_WITH_MAPPER

int basalt_mapper_enable(BasaltHandle h) {
  if (!h || !ctx(h)->mapper) return -1;
  try {
    ctx(h)->mapper->enable();
    return 0;
  } catch (...) {
    return -3;
  }
}
int basalt_mapper_disable(BasaltHandle h) {
  if (!h || !ctx(h)->mapper) return -1;
  ctx(h)->mapper->disable();
  return 0;
}
int basalt_mapper_finalize(BasaltHandle h) {
  if (!h || !ctx(h)->mapper) return -1;
  ctx(h)->mapper->finalize();
  return 0;
}
int basalt_mapper_state(BasaltHandle h) {
  if (!h || !ctx(h)->mapper) return -1;
  return static_cast<int>(ctx(h)->mapper->state());
}
int basalt_mapper_num_keyframes(BasaltHandle h) {
  if (!h || !ctx(h)->mapper) return -1;
  return static_cast<int>(ctx(h)->mapper->num_keyframes_in_map());
}
int basalt_mapper_num_landmarks(BasaltHandle h) {
  if (!h || !ctx(h)->mapper) return -1;
  return static_cast<int>(ctx(h)->mapper->num_landmarks_in_map());
}
int basalt_mapper_num_consumed_frames(BasaltHandle h) {
  if (!h || !ctx(h)->mapper) return -1;
  return static_cast<int>(ctx(h)->mapper->num_marg_frames_consumed());
}
int basalt_mapper_get_keyframe_positions(BasaltHandle h, double* out_xyz, int max_n) {
  if (!h || !ctx(h)->mapper || !out_xyz || max_n <= 0) return -1;
  return static_cast<int>(
      ctx(h)->mapper->get_keyframe_positions(out_xyz, static_cast<size_t>(max_n)));
}
int basalt_mapper_get_landmark_positions(BasaltHandle h, double* out_xyz, int max_n) {
  if (!h || !ctx(h)->mapper || !out_xyz || max_n <= 0) return -1;
  return static_cast<int>(
      ctx(h)->mapper->get_landmark_positions(out_xyz, static_cast<size_t>(max_n)));
}
int basalt_mapper_save_json(BasaltHandle h, const char* path) {
  if (!h || !ctx(h)->mapper || !path) return -1;
  return ctx(h)->mapper->save_json(path) ? 0 : -1;
}

#else  // BASALT_BUILD_SHARED_LIBRARY_ONLY (Android)

int basalt_mapper_enable(BasaltHandle) { return -2; }
int basalt_mapper_disable(BasaltHandle) { return -2; }
int basalt_mapper_finalize(BasaltHandle) { return -2; }
int basalt_mapper_state(BasaltHandle) { return -2; }
int basalt_mapper_num_keyframes(BasaltHandle) { return -2; }
int basalt_mapper_num_landmarks(BasaltHandle) { return -2; }
int basalt_mapper_num_consumed_frames(BasaltHandle) { return -2; }
int basalt_mapper_get_keyframe_positions(BasaltHandle, double*, int) { return -2; }
int basalt_mapper_get_landmark_positions(BasaltHandle, double*, int) { return -2; }
int basalt_mapper_save_json(BasaltHandle, const char*) { return -2; }

#endif

const char* basalt_version_string(void) {
  return "basalt-bridge 1.0 (" __DATE__ " " __TIME__ ")";
}

int basalt_has_mapper(void) {
#ifdef BASALT_WITH_MAPPER
  return 1;
#else
  return 0;
#endif
}

}  // extern "C"
