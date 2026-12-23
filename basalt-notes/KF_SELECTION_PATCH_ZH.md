# Basalt KF 选择策略补强笔记

> 2026-12-23  会话给 Basalt 的关键帧插入判据加 **3 条 OR fallback**，
> 补上原生"只看共视比"漏掉的纯旋转 / 纯平移 / 远景三类场景。

---

## 一、为什么要改 —— Basalt 原生判据的坑

### 1.1 原生做法（位置: `src/vi_estimator/sqrt_keypoint_vio.cpp:686`）

```cpp
if (Scalar(connected[0]) / (connected[0] + unconnected_obs[0].size())
        < Scalar(config.vio_new_kf_keypoints_thresh) &&
    frames_after_kf > config.vio_min_frames_after_kf)
  take_kf = true;
```

**只有一条判据**：cam0 当前帧 feature 中"连到已有 landmark 的比例"低于 70%，且距上个 KF 至少 5 帧，就插入新 KF。

### 1.2 这条判据捕捉的是"视角变化"，漏掉三类物理场景

| 场景 | 共视比表现 | 原判据反应 |
|---|---|---|
| 抬头看壁画（纯旋转） | 新 feature 流入慢，比例下降滞后 | ❌ 漏插，大转角精度掉 |
| 凑近看展品（纯平移） | feature 重叠率变化小 | ❌ 漏插，近景三角化差 |
| 远景走直线 | 远景 feature 寿命极长 | ❌ 虚高，判为"仍共视"，实际已经飘远 |
| 展厅切换（走廊 → 大厅） | 新 feature 瞬间 >100 | ✅ 触发，但要等 5 帧冷却 |
| 停下拍照 | feature 稳定 | ✅ 不触发（正确） |

### 1.3 为什么 ORB-SLAM3 / VINS-Mono 不栽这个坑

ORB-SLAM3 用 **多条件 OR**：tracked 点数下限 + 距上次 KF 帧数上限 + local map needs frames。
VINS-Mono 用 **视差**：平均共视点视差 > 10px 就插。

它们的共同点是**物理量多维**，任何一维失效都有另一维兜底。Basalt 原生单判据是"用 feature 分布推物理运动"，分布虚高时就失灵。

---

## 二、本次 patch 的 3 条 fallback 判据

**位置**：`src/vi_estimator/sqrt_keypoint_vio.cpp:686-732`（原 3 行判据扩成 45 行）

### 判据 2 — IMU 累积 Rotation

```cpp
SE3 T_rel = T_w_i_last_kf.inverse() * T_w_i_curr;
double rot_deg = T_rel.so3().log().norm() * 180.0 / M_PI;
if (rot_deg > config.vio_kf_imu_rot_thresh_deg) want_kf = true;
```

**物理意义**：自上个 KF 到现在，机体累积旋转的 so3 对数模长。
**救的场景**：抬头、甩头、弯腰。
**推荐阈值**：10°（文旅 / AR），15°（gentle）。

### 判据 3 — IMU 累积 Translation

```cpp
if (T_rel.translation().norm() > config.vio_kf_imu_trans_thresh_m) want_kf = true;
```

**物理意义**：自上个 KF 到现在的累积平移。
**救的场景**：凑近看展品、远景走直线。
**推荐阈值**：0.3m（室内），0.5m（户外）。

### 判据 4 — 平均 feature 视差（VINS-Mono 启发）

```cpp
auto it_last_kf = prev_opt_flow_res.find(last_kf_t);
if (it_last_kf != prev_opt_flow_res.end()) {
  const auto& last_kps = it_last_kf->second->keypoints[0];  // cam0
  const auto& curr_kps = opt_flow_meas->keypoints[0];
  double sum = 0; int n = 0;
  for (const auto& [kp_id, curr_kp] : curr_kps) {
    auto itlk = last_kps.find(kp_id);
    if (itlk == last_kps.end()) continue;
    sum += (curr_kp.translation() - itlk->second.translation()).norm();
    n++;
  }
  if (n > 0 && sum / n > config.vio_kf_parallax_thresh_px) want_kf = true;
}
```

**物理意义**：当前帧与上个 KF 共视的 feature 在像素上的平均位移。
**救的场景**：远景时 translation 已经够但 feature 没换人，视差告诉"该做新的三角化约束了"。
**推荐阈值**：15px（VINS-Mono 原版 10px，Basalt feature 密度更高给 15）。

### 冷却门保持不变

```cpp
if (want_kf && frames_after_kf > config.vio_min_frames_after_kf) take_kf = true;
```

任何判据触发都要通过 `vio_min_frames_after_kf` (默认 5 帧) 冷却，防止过密插入破坏滑窗预算。

---

## 三、为什么选这 3 条（不是 Snake-SLAM 的做法）

| 来源 | 创新点 | 适配 Basalt？ |
|---|---|---|
| **VINS-Mono 视差** | 捕捉三角化精度需求 | ✅ 和共视比正交，直接嫁接 |
| **ORB-SLAM3 多条件 OR** | tracked 下限 + 距上次 KF 上限 | ✅ IMU rot/trans 本质就是"距上次 KF 的物理距离上限" |
| **Snake-SLAM KF 选择** | translation + rotation + time | 和 ORB-SLAM3 本质一样，无特色不借 |
| **Snake-SLAM MST 剪枝** | 后处理 KF graph 瘦身 | ❌ Basalt 滑窗架构不适用，之前已评估否决（见 SNAKE_PATCH_ZH） |

**元原则**（和 Snake patch 教训一致）：**不往 Basalt 滑窗塞后处理派思想**，只借鉴插入阶段的物理判据。

---

## 四、默认关、按场景开 —— 阈值方针

### 4.1 默认全 0（禁用）—— EuRoC 零回归

| 场景 | 推荐配置 |
|---|---|
| EuRoC / 开发 | `rot=0 trans=0 parallax=0`（纯原判据） |
| Golf green scan | `rot=12 trans=0.4 parallax=12` |
| 文旅室内 | `rot=10 trans=0.3 parallax=15` |
| 文旅户外 | `rot=15 trans=0.5 parallax=20` |
| 室内 AR 稳态跟踪 | `rot=0 trans=0 parallax=15`（只补远景） |

### 4.2 调参直觉

- **插太多**（滑窗颠簸、latency 升）：所有阈值 +50%
- **大转角仍漂**：`rot` -2°
- **近距离物体精度差**：`trans` -0.1m
- **远景直线漂**：`parallax` -3px
- **滑窗 KF 被挤出**：先调 `vio_max_kfs` 上限，别靠改这几个阈值救

---

## 五、代码改动位置

| 改动 | 位置 |
|---|---|
| 3 个 config 字段声明 | `include/basalt/utils/vio_config.h:82-92` |
| 默认值（全 0）| `src/utils/vio_config.cpp` VioConfig() |
| cereal soft-load | `src/utils/vio_config.cpp` load() 末尾 3 条 try/catch |
| KF 判据主逻辑 | `src/vi_estimator/sqrt_keypoint_vio.cpp:686-732` |
| basalt.config.json 文档块 | `data/basalt.config.json` `__section_kf_fallback` |

**全 patch ~75 行代码 + ~30 行 config 文档**，零新文件。

---

## 六、回归 & 可信度

### 6.1 EuRoC MH_05 回归（默认 0，basalt.config.json）

| | run1 | run2 | run3 | 均值 |
|---|---|---|---|---|
| Baseline（未 patch） | 0.0973 | 0.0976 | 0.1047 | 0.100 |
| Patch（阈值=0） | 0.0985 | 0.0946 | 0.0992 | 0.097 |

差 3mm，远小于 TBB 并行 run-to-run variance（~7mm）。**零回归 ✅**。

### 6.2 MH_05 的局限 —— 不代表产品场景

MH_05 室内密纹理 + 匀速运动，**所有 fallback 判据都不会触发**。本次回归只能证明"没破坏原功能"，收益数字必须等：

- 自研眼镜真实 session（按 `DATASET_FORMAT_ZH.md` 转 EuRoC 格式）
- 文旅 10-30 min 真实路线
- Golf green 户外草地推车

验证方法：**先各条独立 ablation**（单开 rot / 单开 trans / 单开 parallax），再组合调参。

---

## 七、关键文件速查

| 位置 | 作用 |
|---|---|
| `src/vi_estimator/sqrt_keypoint_vio.cpp:686-732` | 3 条 OR 判据主逻辑 |
| `include/basalt/utils/vio_config.h:82-92` | 字段声明 + 场景注释 |
| `data/basalt.config.json` `__section_kf_fallback` | 产品侧调参文档 |
| `basalt-notes/SNAKE_PATCH_ZH.md` | 为什么没借 Snake 的 KF 管理 |

---

## 八、给同事解释这块改动的 1 分钟电梯 pitch

> Basalt 原来只用一条判据选 KF —— 共视比低于 70% 才插新 KF。
> 这条规则捕捉的是"视角变化"，但漏掉三类物理场景：
> 纯旋转（抬头）、纯平移（凑近）、远景直线（feature 寿命长虚高）。
>
> 这次加 3 条 OR fallback：IMU 累积 rotation（借 ORB-SLAM3 思路）、
> IMU 累积 translation、平均 feature 视差（借 VINS-Mono 思路）。
> 任一判据阈值 > 0 就激活，默认全 0 向后兼容。EuRoC 零回归。
>
> 场景推荐值：文旅 rot=10° trans=0.3m parallax=15px，
> golf green rot=12° trans=0.4m parallax=12px。
>
> 真实收益数字等眼镜端真实 session 回来做 ablation；MH_05 太封闭
> 几乎不会触发 fallback，无法用它预测产品侧提升。
