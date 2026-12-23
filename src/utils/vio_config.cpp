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

#include <basalt/utils/assert.h>
#include <basalt/utils/vio_config.h>

#include <fstream>

#include <cereal/archives/json.hpp>
#include <cereal/cereal.hpp>
#include <cereal/types/vector.hpp>
#include <magic_enum.hpp>

namespace basalt {

VioConfig::VioConfig() {
  // optical_flow_type = "patch";
  optical_flow_type = "frame_to_frame";
  optical_flow_detection_grid_size = 50;
  optical_flow_detection_num_points_cell = 1;
  optical_flow_detection_min_threshold = 5;
  optical_flow_detection_max_threshold = 40;
  optical_flow_detection_nonoverlap = true;
  optical_flow_max_recovered_dist2 = 0.04f;
  optical_flow_pattern = 51;
  optical_flow_max_iterations = 5;
  optical_flow_levels = 3;
  optical_flow_epipolar_error = 0.005;
  optical_flow_skip_frames = 1;
  optical_flow_matching_guess_type = MatchingGuessType::REPROJ_AVG_DEPTH;
  optical_flow_matching_default_depth = 2.0;
  optical_flow_image_safe_radius = 0.0;
  optical_flow_recall_enable = false;
  optical_flow_recall_all_cams = false;
  optical_flow_recall_num_points_cell = true;
  optical_flow_recall_over_tracking = false;
  optical_flow_recall_update_patch_viewpoint = false;
  optical_flow_recall_max_patch_dist = 3;
  optical_flow_recall_max_patch_norms = {1.74, 0.96, 0.99, 0.44};

  vio_linearization_type = LinearizationType::ABS_QR;
  vio_sqrt_marg = true;

  vio_max_states = 3;
  vio_max_kfs = 7;
  vio_min_frames_after_kf = 5;
  vio_new_kf_keypoints_thresh = 0.7;

  // 补充 KF 判据默认全关 (0 = 禁用, 保 EuRoC bit-exact). 文旅/golf 等场景可开.
  vio_kf_imu_rot_thresh_deg = 0.0;
  vio_kf_imu_trans_thresh_m = 0.0;
  vio_kf_parallax_thresh_px = 0.0;

  vio_debug = false;
  vio_extended_logging = false;
  vio_obs_std_dev = 0.5;
  vio_obs_huber_thresh = 1.0;
  vio_min_triangulation_dist = 0.05;
  //  vio_outlier_threshold = 3.0;
  //  vio_filter_iteration = 4;
  vio_max_iterations = 7;

  vio_enforce_realtime = false;

  vio_use_lm = true;
  vio_lm_lambda_initial = 1e-4;
  vio_lm_lambda_min = 1e-6;
  vio_lm_lambda_max = 1e2;
  // vio_lm_landmark_damping_variant = 1;
  // vio_lm_pose_damping_variant = 1;

  vio_scale_jacobian = false;

  vio_init_pose_weight = 1e8;
  vio_init_ba_weight = 1e1;
  vio_init_bg_weight = 1e2;

  vio_marg_lost_landmarks = false;
  vio_fix_long_term_keyframes = false;

  vio_kf_marg_feature_ratio = 0.1;
  vio_kf_marg_criteria = KeyframeMargCriteria::KF_MARG_DEFAULT;

  // Gyro-驱动 outlier 剔除 (Snake-SLAM 启发), 默认开启.
  //   阈值 10px 是 EuRoC MH_05 + MOO09 两组 sweep 实测最优 (2026-12-21):
  //     MH_05: ATE 150→127 mm (-15%), MOO09: 7.83→6.98 mm (-11%)
  //     > 30 时基本等于 off (正常 track 很少超 30px/帧)
  //   想关掉: 设为 0;  剧烈运动场景可调高 15-20
  optical_flow_gyro_reject_px = 10.0;

  // Online Sparse Mapper 默认:
  //   - enable 启动不自动开, 产品侧 UI/API 按需触发
  //   - live_landmarks 一旦 enable 就跑完整 pipeline, 用户看得到点云增长
  //   - rollback 开: BA 发散时回滚, 保 UX 不被毁图
  mapper_online_enable_at_start = false;
  mapper_online_live_landmarks = true;
  mapper_online_optim_every_n_kf = 20;
  mapper_online_max_kfs = 5000;
  mapper_online_queue_capacity = 64;
  mapper_online_rollback_on_divergence = true;

  // Loop closure 默认关 (Phase 1 完成后用户按场景开 mode=1)
  mapper_online_loop_mode = 0;
  mapper_online_loop_min_time_gap_s = 20.0;
  mapper_online_loop_max_dist_m = 1.0;
  mapper_online_loop_min_klt_inliers = 30;

  // VINS-Mono 式动态初始化默认参数 (两场景验证通过):
  //   MH_05 静态悬停 → fallback 到静态 init  (正确)
  //   MOO09 updown 晃动 → frame 32 aligned,|g|=9.81  (正确)
  vinit_enable = true;
  vinit_min_frames = 10;
  vinit_max_frames = 60;                     // 30Hz 下 2s / 20Hz 下 3s 等运动窗口
  vinit_min_avg_parallax_px = 1.5;
  vinit_min_translation_m = 0.03;
  vinit_tracker_min_stereo_landmarks = 8;
  vinit_tracker_min_pnp_landmarks = 6;
  vinit_tracker_max_depth_m = 20.0;
  vinit_tracker_huber_px = 2.0;
  vinit_tracker_outlier_px = 10.0;

  mapper_obs_std_dev = 0.25;
  mapper_obs_huber_thresh = 1.5;
  mapper_detection_num_points = 800;
  mapper_num_frames_to_match = 30;
  mapper_frames_to_match_threshold = 0.04;
  mapper_min_matches = 20;
  mapper_ransac_threshold = 5e-5;
  mapper_min_track_length = 5;
  mapper_max_hamming_distance = 70;
  mapper_second_best_test_ratio = 1.2;
  mapper_bow_num_bits = 16;
  mapper_min_triangulation_dist = 0.07;
  mapper_no_factor_weights = false;
  mapper_use_factors = true;

  mapper_use_lm = true;
  mapper_lm_lambda_min = 1e-32;
  mapper_lm_lambda_max = 1e3;
}

void VioConfig::save(const std::string& filename) {
  std::ofstream os(filename);

  {
    cereal::JSONOutputArchive archive(os);
    archive(*this);
  }
  os.close();
}

void VioConfig::load(const std::string& filename) {
  std::ifstream is(filename);

  {
    cereal::JSONInputArchive archive(is);
    archive(*this);
  }
  is.close();
}
}  // namespace basalt

namespace cereal {

template <class Archive>
std::string save_minimal(const Archive& ar, const basalt::MatchingGuessType& guess_type) {
  UNUSED(ar);
  auto name = magic_enum::enum_name(guess_type);
  return std::string(name);
}

template <class Archive>
void load_minimal(const Archive& ar, basalt::MatchingGuessType& guess_type, const std::string& name) {
  UNUSED(ar);

  auto guess_enum = magic_enum::enum_cast<basalt::MatchingGuessType>(name);

  if (guess_enum.has_value()) {
    guess_type = guess_enum.value();
  } else {
    std::cerr << "Could not find the MatchingGuessType for " << name << std::endl;
    std::abort();
  }
}

template <class Archive>
std::string save_minimal(const Archive& ar, const basalt::KeyframeMargCriteria& marg_crit) {
  UNUSED(ar);
  auto name = magic_enum::enum_name(marg_crit);
  return std::string(name);
}

template <class Archive>
void load_minimal(const Archive& ar, basalt::KeyframeMargCriteria& marg_crit, const std::string& name) {
  UNUSED(ar);

  auto crit_enum = magic_enum::enum_cast<basalt::KeyframeMargCriteria>(name);

  if (crit_enum.has_value()) {
    marg_crit = crit_enum.value();
  } else {
    std::cerr << "Could not find the KeyframeMargCriteria for " << name << std::endl;
    std::abort();
  }
}

template <class Archive>
std::string save_minimal(const Archive& ar, const basalt::LinearizationType& linearization_type) {
  UNUSED(ar);
  auto name = magic_enum::enum_name(linearization_type);
  return std::string(name);
}

template <class Archive>
void load_minimal(const Archive& ar, basalt::LinearizationType& linearization_type, const std::string& name) {
  UNUSED(ar);

  auto lin_enum = magic_enum::enum_cast<basalt::LinearizationType>(name);

  if (lin_enum.has_value()) {
    linearization_type = lin_enum.value();
  } else {
    std::cerr << "Could not find the LinearizationType for " << name << std::endl;
    std::abort();
  }
}

template <class Archive>
void serialize(Archive& ar, basalt::VioConfig& config) {
  ar(CEREAL_NVP(config.optical_flow_type));
  ar(CEREAL_NVP(config.optical_flow_detection_grid_size));
  ar(CEREAL_NVP(config.optical_flow_detection_num_points_cell));
  ar(CEREAL_NVP(config.optical_flow_detection_min_threshold));
  ar(CEREAL_NVP(config.optical_flow_detection_max_threshold));
  ar(CEREAL_NVP(config.optical_flow_detection_nonoverlap));
  ar(CEREAL_NVP(config.optical_flow_max_recovered_dist2));
  ar(CEREAL_NVP(config.optical_flow_pattern));
  ar(CEREAL_NVP(config.optical_flow_max_iterations));
  ar(CEREAL_NVP(config.optical_flow_epipolar_error));
  ar(CEREAL_NVP(config.optical_flow_levels));
  ar(CEREAL_NVP(config.optical_flow_skip_frames));
  ar(CEREAL_NVP(config.optical_flow_matching_guess_type));
  ar(CEREAL_NVP(config.optical_flow_matching_default_depth));
  ar(CEREAL_NVP(config.optical_flow_image_safe_radius));
  ar(CEREAL_NVP(config.optical_flow_recall_enable));
  ar(CEREAL_NVP(config.optical_flow_recall_all_cams));
  ar(CEREAL_NVP(config.optical_flow_recall_num_points_cell));
  ar(CEREAL_NVP(config.optical_flow_recall_over_tracking));
  ar(CEREAL_NVP(config.optical_flow_recall_update_patch_viewpoint));
  ar(CEREAL_NVP(config.optical_flow_recall_max_patch_dist));
  ar(CEREAL_NVP(config.optical_flow_recall_max_patch_norms));

  ar(CEREAL_NVP(config.vio_linearization_type));
  ar(CEREAL_NVP(config.vio_sqrt_marg));
  ar(CEREAL_NVP(config.vio_max_states));
  ar(CEREAL_NVP(config.vio_max_kfs));
  ar(CEREAL_NVP(config.vio_min_frames_after_kf));
  ar(CEREAL_NVP(config.vio_new_kf_keypoints_thresh));
  ar(CEREAL_NVP(config.vio_debug));
  ar(CEREAL_NVP(config.vio_extended_logging));
  ar(CEREAL_NVP(config.vio_max_iterations));
  //  ar(CEREAL_NVP(config.vio_outlier_threshold));
  //  ar(CEREAL_NVP(config.vio_filter_iteration));

  ar(CEREAL_NVP(config.vio_obs_std_dev));
  ar(CEREAL_NVP(config.vio_obs_huber_thresh));
  ar(CEREAL_NVP(config.vio_min_triangulation_dist));

  ar(CEREAL_NVP(config.vio_enforce_realtime));

  ar(CEREAL_NVP(config.vio_use_lm));
  ar(CEREAL_NVP(config.vio_lm_lambda_initial));
  ar(CEREAL_NVP(config.vio_lm_lambda_min));
  ar(CEREAL_NVP(config.vio_lm_lambda_max));

  ar(CEREAL_NVP(config.vio_scale_jacobian));

  ar(CEREAL_NVP(config.vio_init_pose_weight));
  ar(CEREAL_NVP(config.vio_init_ba_weight));
  ar(CEREAL_NVP(config.vio_init_bg_weight));

  ar(CEREAL_NVP(config.vio_marg_lost_landmarks));
  ar(CEREAL_NVP(config.vio_fix_long_term_keyframes));
  ar(CEREAL_NVP(config.vio_kf_marg_feature_ratio));
  ar(CEREAL_NVP(config.vio_kf_marg_criteria));

  // Gyro-驱动 outlier 剔除 (可选, soft-load)
  try { ar(CEREAL_NVP(config.optical_flow_gyro_reject_px)); } catch (...) {}

  // KF 补充判据 (可选, soft-load, 默认 0 保 bit-exact)
  try { ar(CEREAL_NVP(config.vio_kf_imu_rot_thresh_deg)); } catch (...) {}
  try { ar(CEREAL_NVP(config.vio_kf_imu_trans_thresh_m)); } catch (...) {}
  try { ar(CEREAL_NVP(config.vio_kf_parallax_thresh_px)); } catch (...) {}

  // Online Sparse Mapper (可选, soft-load)
  try { ar(CEREAL_NVP(config.mapper_online_enable_at_start)); } catch (...) {}
  try { ar(CEREAL_NVP(config.mapper_online_live_landmarks)); } catch (...) {}
  try { ar(CEREAL_NVP(config.mapper_online_optim_every_n_kf)); } catch (...) {}
  try { ar(CEREAL_NVP(config.mapper_online_max_kfs)); } catch (...) {}
  try { ar(CEREAL_NVP(config.mapper_online_queue_capacity)); } catch (...) {}
  try { ar(CEREAL_NVP(config.mapper_online_rollback_on_divergence)); } catch (...) {}
  try { ar(CEREAL_NVP(config.mapper_online_loop_mode)); } catch (...) {}
  try { ar(CEREAL_NVP(config.mapper_online_loop_min_time_gap_s)); } catch (...) {}
  try { ar(CEREAL_NVP(config.mapper_online_loop_max_dist_m)); } catch (...) {}
  try { ar(CEREAL_NVP(config.mapper_online_loop_min_klt_inliers)); } catch (...) {}


  // VINS-Mono 式动态初始化 (可选, 缺省时用默认值)
  try { ar(CEREAL_NVP(config.vinit_enable)); } catch (...) {}
  try { ar(CEREAL_NVP(config.vinit_min_frames)); } catch (...) {}
  try { ar(CEREAL_NVP(config.vinit_max_frames)); } catch (...) {}
  try { ar(CEREAL_NVP(config.vinit_min_avg_parallax_px)); } catch (...) {}
  try { ar(CEREAL_NVP(config.vinit_min_translation_m)); } catch (...) {}
  try { ar(CEREAL_NVP(config.vinit_tracker_min_stereo_landmarks)); } catch (...) {}
  try { ar(CEREAL_NVP(config.vinit_tracker_min_pnp_landmarks)); } catch (...) {}
  try { ar(CEREAL_NVP(config.vinit_tracker_max_depth_m)); } catch (...) {}
  try { ar(CEREAL_NVP(config.vinit_tracker_huber_px)); } catch (...) {}
  try { ar(CEREAL_NVP(config.vinit_tracker_outlier_px)); } catch (...) {}

  ar(CEREAL_NVP(config.mapper_obs_std_dev));
  ar(CEREAL_NVP(config.mapper_obs_huber_thresh));
  ar(CEREAL_NVP(config.mapper_detection_num_points));
  ar(CEREAL_NVP(config.mapper_num_frames_to_match));
  ar(CEREAL_NVP(config.mapper_frames_to_match_threshold));
  ar(CEREAL_NVP(config.mapper_min_matches));
  ar(CEREAL_NVP(config.mapper_ransac_threshold));
  ar(CEREAL_NVP(config.mapper_min_track_length));
  ar(CEREAL_NVP(config.mapper_max_hamming_distance));
  ar(CEREAL_NVP(config.mapper_second_best_test_ratio));
  ar(CEREAL_NVP(config.mapper_bow_num_bits));
  ar(CEREAL_NVP(config.mapper_min_triangulation_dist));
  ar(CEREAL_NVP(config.mapper_no_factor_weights));
  ar(CEREAL_NVP(config.mapper_use_factors));

  ar(CEREAL_NVP(config.mapper_use_lm));
  ar(CEREAL_NVP(config.mapper_lm_lambda_min));
  ar(CEREAL_NVP(config.mapper_lm_lambda_max));
}
}  // namespace cereal
