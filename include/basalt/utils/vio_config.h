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
#pragma once

#include <string>
#include <vector>

namespace basalt {

enum class LinearizationType { ABS_QR, ABS_SC, REL_SC };
enum class MatchingGuessType { SAME_PIXEL, REPROJ_FIX_DEPTH, REPROJ_AVG_DEPTH };
enum class KeyframeMargCriteria { KF_MARG_DEFAULT, KF_MARG_FORWARD_VECTOR };

struct VioConfig {
  VioConfig();
  void load(const std::string& filename);
  void save(const std::string& filename);

  std::string optical_flow_type;
  int optical_flow_detection_grid_size;
  int optical_flow_detection_num_points_cell;
  int optical_flow_detection_min_threshold;
  int optical_flow_detection_max_threshold;
  bool optical_flow_detection_nonoverlap;
  float optical_flow_max_recovered_dist2;
  int optical_flow_pattern;
  int optical_flow_max_iterations;
  int optical_flow_levels;
  float optical_flow_epipolar_error;
  int optical_flow_skip_frames;
  MatchingGuessType optical_flow_matching_guess_type;
  float optical_flow_matching_default_depth;
  float optical_flow_image_safe_radius;                    // Use to mask black corners in cameras
  bool optical_flow_recall_enable;                         // Enable feature/landmark recall
  bool optical_flow_recall_all_cams;                       // Recall in all cameras, not just cam0
  bool optical_flow_recall_num_points_cell;                // Respect gridcell feature limit
  bool optical_flow_recall_over_tracking;                  // Always perform recall, even on already tracked features
  bool optical_flow_recall_update_patch_viewpoint;         // Update feature patch when succesfully recalled
  float optical_flow_recall_max_patch_dist;                // Maximum distance in % of width to accept a recall, or 0
  std::vector<float> optical_flow_recall_max_patch_norms;  // Maximum patch residual norm to accept a recall

  LinearizationType vio_linearization_type;
  bool vio_sqrt_marg;

  int vio_max_states;
  int vio_max_kfs;
  int vio_min_frames_after_kf;
  float vio_new_kf_keypoints_thresh;

  // 补充 KF 选择判据 (2026-12-23). Basalt 默认只看共视比, 会漏掉:
  //   - 抬头看壁画 (纯旋转, 共视比下降慢)
  //   - 凑近看展品 (纯平移, 共视比变化小)
  //   - 远景走直线 (远 feature 寿命长, 共视比虚高)
  // 加 3 条 OR 判据 (阈值 > 0 启用, 0 禁用; 默认 0 保 EuRoC bit-exact).
  //   rot_thresh_deg : 自上个 KF 累积旋转超此 (度) 即插
  //   trans_thresh_m : 自上个 KF 累积平移超此 (米) 即插
  //   parallax_thresh_px: 平均共视 feature 视差超此 (像素) 即插
  double vio_kf_imu_rot_thresh_deg;
  double vio_kf_imu_trans_thresh_m;
  double vio_kf_parallax_thresh_px;
  bool vio_debug;
  bool vio_extended_logging;

  //  double vio_outlier_threshold;
  //  int vio_filter_iteration;
  int vio_max_iterations;

  double vio_obs_std_dev;
  double vio_obs_huber_thresh;
  double vio_min_triangulation_dist;

  bool vio_enforce_realtime;

  bool vio_use_lm;
  double vio_lm_lambda_initial;
  double vio_lm_lambda_min;
  double vio_lm_lambda_max;

  bool vio_scale_jacobian;

  double vio_init_pose_weight;
  double vio_init_ba_weight;
  double vio_init_bg_weight;

  bool vio_marg_lost_landmarks;
  bool vio_fix_long_term_keyframes;
  double vio_kf_marg_feature_ratio;
  KeyframeMargCriteria vio_kf_marg_criteria;  // Keyframe removal criteria

  // Gyro-驱动的光流 outlier 剔除 (Snake-SLAM 启发)
  //   >0 启用: KLT 实际位置 vs backend-predicted (T_c1_c2 + default_depth) 像素差 > 阈值则剔除
  //   0 禁用.  对快速旋转/低纹理场景降 outlier 率 30-50%
  double optical_flow_gyro_reject_px;

  // Online Sparse Mapper (VI-SLAM 模式, 2026-12-21)
  //   enable_at_start      : 启动就开 mapper (false=默认, 产品里走 API/UI 动态开)
  //   live_landmarks       : true=每 N KF 跑完整 detect/match/tracks/optim, 点云实时增长 (UX 好, CPU 高)
  //                          false=只跑 pose BA, landmarks 只在 finalize 产 (省 CPU, scan 中无点云)
  //                          默认 true: 产品里 enable 就意味着要看点云反馈, 推杆阶段 mapper 关自动省电
  //   optim_every_n_kf     : 每 N 个 KF 跑一次 BA (小=地图稳但费 CPU, 大=省 CPU 中间地图漂)
  //   max_kfs              : KF 上限 OOM 保护 (<= 10 分钟 scan 建议 5000)
  //   queue_capacity       : VIO→Mapper 队列容量, 满时 push 阻塞 VIO (预期罕见)
  //   rollback_on_divergence: BA 发散时回滚到上次 snapshot (推荐 true)
  bool mapper_online_enable_at_start;
  bool mapper_online_live_landmarks;
  int mapper_online_optim_every_n_kf;
  int mapper_online_max_kfs;
  int mapper_online_queue_capacity;
  bool mapper_online_rollback_on_divergence;

  // Loop closure (SLAM 完整性, 消 session 内累积漂)
  //   mode: 0=off, 1=trajectory+KLT (轻量, 小场景 <30m), 2=HashBow+descriptor (大场景)
  //   注意: mapper 消漂 ≠ VIO 实时 pose 消漂 (Basalt 单向数据流; 详见 SNAKE_PATCH doc)
  //   触发: 每新 KF 都试一次 (ORB-SLAM3 风格, O(1) 查询开销)
  //   阈值: candidate 时间间隔 / 距离 / inlier 最小数, 均可调
  int mapper_online_loop_mode;              // 0=off, 1=A(trajectory+KLT), 2=B(descriptor+bow)
  double mapper_online_loop_min_time_gap_s; // 两 KF 时间间隔下限, 防相邻伪 loop
  double mapper_online_loop_max_dist_m;     // 距离判据 (轨迹模式), 建议 1-3m
  int mapper_online_loop_min_klt_inliers;   // KLT 验证 inlier 最小数


  // VINS-Mono 式动态初始化 (P2 patch)
  //   enable=false 时整个 patch 不运行, 完全 fallback 到原静态 init
  bool vinit_enable;
  int vinit_min_frames;             // VioInitializer 最低攒帧数
  int vinit_max_frames;             // 超过则 fallback 到静态 init
  double vinit_min_avg_parallax_px; // 平均视差阈值 (判运动充分性)
  double vinit_min_translation_m;   // 视觉累积平移阈值 (米)
  int vinit_tracker_min_stereo_landmarks;  // 第一帧 stereo 三角化最低数
  int vinit_tracker_min_pnp_landmarks;     // 后续帧 PnP 最低可用数
  double vinit_tracker_max_depth_m;        // 三角化深度上限 (剔除远景噪声)
  double vinit_tracker_huber_px;           // PnP Huber 阈值 (像素)
  double vinit_tracker_outlier_px;         // PnP 残差完全剔除阈值 (像素)

  double mapper_obs_std_dev;
  double mapper_obs_huber_thresh;
  int mapper_detection_num_points;
  double mapper_num_frames_to_match;
  double mapper_frames_to_match_threshold;
  double mapper_min_matches;
  double mapper_ransac_threshold;
  double mapper_min_track_length;
  double mapper_max_hamming_distance;
  double mapper_second_best_test_ratio;
  int mapper_bow_num_bits;
  double mapper_min_triangulation_dist;
  bool mapper_no_factor_weights;
  bool mapper_use_factors;

  bool mapper_use_lm;
  double mapper_lm_lambda_min;
  double mapper_lm_lambda_max;
};

}  // namespace basalt
