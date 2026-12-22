/**
 * Basalt Unity Bridge (C ABI)
 *
 * Unity P/Invoke 友好的 C 接口, 封装 VIO + Online Sparse Mapper.
 * 使用示例和文档: basalt-notes/UNITY_BRIDGE_ZH.md
 *
 * 线程模型:
 *   - init 后内部启动 VIO/optical-flow/mapper 三类线程
 *   - push_image/push_imu 可从 Unity 主线程 / XREAL callback 线程调用 (线程安全)
 *   - get_pose 可从 Unity Update() 调用 (线程安全, 返回最近一次 pose 副本)
 *
 * 坐标系:
 *   - 世界系为 z-up, 和重力对齐 (VIO 初始化时根据 accel 校准)
 *   - 所有 pose 都是 world ← IMU body 变换 (T_w_i)
 *   - 单位: 米 + 秒; 时间戳 int64_t 纳秒
 *   - 四元数顺序: [qx, qy, qz, qw]  (Hamilton 约定, 和 Unity Quaternion 一致)
 *
 * 错误码:
 *   >= 0  : 成功, 具体含义见函数
 *    -1   : 一般错误 (参数非法 / 系统未初始化)
 *    -2   : 功能不可用 (例如 Android 当前 build 不含 mapper)
 *    -3   : state machine 冲突 (例如 FINALIZED 后 enable)
 */

#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// 不透明句柄, Unity 侧只持有指针
typedef void* BasaltHandle;

// ---- 生命周期 -----------------------------------------------------------
//
// basalt_create: 构造 pipeline 并返回句柄; 若 config_path 或 calib_path 为空
//   或文件加载失败, 返回 NULL. 调用前必须有效的 JSON 文件.
// basalt_destroy: 停止所有线程, 释放资源. 可传 NULL (no-op).
BasaltHandle basalt_create(const char* config_path, const char* calib_path);
void basalt_destroy(BasaltHandle h);

// basalt_set_num_threads: 限制 TBB 并行线程数 (全局, 影响所有 Basalt 实例).
//   XR2 Gen2 推荐 4 (1 Prime + 3 Perf, 留 1 Perf + 3 E 给 Unity/系统/热预算).
//   必须在 basalt_create() 之前调用. 0 或负数 = 不限 (TBB 抢满 hardware_concurrency,
//   在眼镜上会 thermal throttle, 强烈不推荐).
//   返回 0 成功, <0 错误.
int basalt_set_num_threads(int n);

// VIO 主循环控制 (init 后自动启动; 这些是额外控制)
// 返回 0 成功, <0 错误码
int basalt_vio_reset(BasaltHandle h);     // 丢所有 VIO 状态重新 init (如跟丢)

// ---- 传感器数据注入 (Unity → Basalt) -----------------------------------
//
// 图像格式: 当前只支持 8-bit 灰度; Basalt 内部会转到 16-bit.
// stride: 一行字节数, 通常等于 width (紧凑), 可用于带 padding 的 buffer.
// 时间戳 t_ns: 必须单调递增, 和 IMU 时间戳同一时间基.

// 推单路图像 (cam_id=0 左, 1 右, 以此类推)
// 返回 0 成功, <0 错误
int basalt_push_image(BasaltHandle h, int cam_id, int64_t t_ns,
                      const uint8_t* pixels, int width, int height, int stride);

// 推双目一次性 (左右同一时间戳, 省一次调用开销)
int basalt_push_stereo(BasaltHandle h, int64_t t_ns,
                       const uint8_t* left_pixels, const uint8_t* right_pixels,
                       int width, int height, int stride);

// 推 IMU 单样本. 单位: 加速度 m/s², 角速度 rad/s. 时间戳 ns.
int basalt_push_imu(BasaltHandle h, int64_t t_ns,
                    double ax, double ay, double az,
                    double gx, double gy, double gz);

// ---- Pose 读取 (Basalt → Unity 每帧) ------------------------------------
//
// out_pose 是 7 元素 double 数组: tx, ty, tz, qx, qy, qz, qw.
// 返回: 1=新 pose, 0=无新 pose (返回上次缓存), <0 错误.

int basalt_get_pose(BasaltHandle h, double* out_pose_7);

// 带时间戳的 pose (若 Unity 需要插值/预测)
int basalt_get_pose_timestamped(BasaltHandle h, int64_t* out_t_ns,
                                 double* out_pose_7);

// 相机 pose (T_w_cam), cam_id=0 对应左相机. Unity 虚拟相机对齐真实左相机用.
int basalt_get_cam_pose(BasaltHandle h, int cam_id, double* out_pose_7);

// ---- VIO 状态查询 -------------------------------------------------------

// VIO 跟踪状态
//   0=未初始化  1=初始化中  2=正常跟踪  3=跟丢
int basalt_vio_state(BasaltHandle h);

// 当前跟踪点数 (HUD / debug)
int basalt_num_tracked_features(BasaltHandle h);

// 上一帧处理耗时 (ms), -1 = 无数据
double basalt_last_frame_latency_ms(BasaltHandle h);

// ---- Online Sparse Mapper 控制 (Android 当前 build 下返回 -2) -----------
//
// Unity UI 的 "开始扫描" / "暂停扫描" / "完成扫描" 三按钮直连.
//
// state machine:
//   IDLE  ──enable()──▶ RUNNING
//   RUNNING ──disable()─▶ PAUSED (做一次 incremental optim)
//   PAUSED ──enable()──▶ RUNNING (保留状态, 续扫)
//   RUNNING/PAUSED ─finalize()▶ FINALIZED (大 BA, 之后不可再 enable)

int basalt_mapper_enable(BasaltHandle h);     // IDLE/PAUSED → RUNNING
int basalt_mapper_disable(BasaltHandle h);    // RUNNING → PAUSED (阻塞 <500ms)
int basalt_mapper_finalize(BasaltHandle h);   // ANY → FINALIZED (阻塞 1-3s)

// Mapper 当前状态
//   0=IDLE  1=RUNNING  2=PAUSED  3=FINALIZED  -2=Android 不支持
int basalt_mapper_state(BasaltHandle h);

// 当前 mapper 已处理的 KF / landmark 数 (用于 UI 进度显示)
int basalt_mapper_num_keyframes(BasaltHandle h);
int basalt_mapper_num_landmarks(BasaltHandle h);
int basalt_mapper_num_consumed_frames(BasaltHandle h);

// ---- Mapper 批量数据读取 (Unity 实时点云 / 热力图) -----------------------
//
// 调用者传入预分配的 double buffer (至少 max_n × 3 个 double).
// 返回实际写入的 KF/landmark 数 (<= max_n). 顺序: x1,y1,z1, x2,y2,z2, ...
// 一次 mutex, 比反复调 get_map() 快. 建议 Unity 每 0.5-1s poll 一次.

int basalt_mapper_get_keyframe_positions(BasaltHandle h, double* out_xyz, int max_n);
int basalt_mapper_get_landmark_positions(BasaltHandle h, double* out_xyz, int max_n);

// ---- Mapper 持久化 ------------------------------------------------------

// 落盘最近一次 cached snapshot. 通常在 finalize() 后调用.
// 返回 0 成功, <0 错误 (-1=文件写失败, -2=Android 不支持).
int basalt_mapper_save_json(BasaltHandle h, const char* path);

// ---- 版本 / 元信息 ------------------------------------------------------

// 返回 Basalt + bridge 版本字符串 (C 字符串, 不要 free).
const char* basalt_version_string(void);

// bool 返回: 当前 build 是否包含 Mapper (Android build 可能为 false)
int basalt_has_mapper(void);

#ifdef __cplusplus
}  // extern "C"
#endif
