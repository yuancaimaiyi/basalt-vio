# `basalt.config.json` 使用指南

标准模板,覆盖 Basalt VIO 的 4 大块配置,带 VINS-Mono 式动态初始化。

```bash
./build/basalt_vio \
    --dataset-path /path/to/data \
    --cam-calib   /path/to/calib.json \
    --config-path /home/yuancaimaiyi/basalt/data/basalt.config.json \
    --dataset-type euroc --show-gui 0
```

---

## 4 大块总览

| 段 | 前缀 | 用途 |
|---|---|---|
| 光流前端 | `config.optical_flow_*` | 特征检测 + 光流跟踪 (KLT) |
| VIO 后端核心 | `config.vio_*` | √BA 滑窗 + marg prior + LM |
| 动态初始化 | `config.vinit_*` | VINS-Mono 式初始化 (本次新增) |
| 离线 Mapper | `config.mapper_*` | 只被 `basalt_mapper` 用,VIO 不读 |

---

## 按场景调参速查

### 场景 A:**EuRoC MAV / 室内无人机**(默认)

模板已针对此优化,不用改。

### 场景 B:**AR 眼镜 (XR2 Gen1, 640×480 双目 @ 30Hz)**

```jsonc
"config.optical_flow_detection_grid_size": 50,    // 省 CPU, 眼镜功耗敏感
"config.optical_flow_levels": 2,                   // 3 → 2, 鱼眼边缘第 3 层纹理少
"config.vio_max_iterations": 6,                    // 10 → 6, 保证实时
"config.vio_enforce_realtime": true,               // false → true, 丢帧比堆积好

"config.vinit_enable": true,                       // 眼镜动态启动关键
"config.vinit_min_avg_parallax_px": 1.5            // 默认已够,可不动
```

### 场景 C:**静态场景多 (读线/桌面 AR,基本不动)**

```jsonc
"config.vinit_enable": true,                       // 静态自动 fallback,不吃亏
"config.vinit_min_avg_parallax_px": 2.5,           // 稍严,确保只在真运动时触发
"config.vinit_max_frames": 90                      // 30Hz 下 3 秒等待
```

### 场景 D:**剧烈动态启动 (手持相机甩着开机)**

```jsonc
"config.vinit_enable": true,
"config.vinit_min_avg_parallax_px": 3.0,           // 鲁棒性优先,视差大才触发
"config.vinit_min_frames": 8,                      // 收敛快一点
"config.vinit_max_frames": 30                      // 太久没触发 fallback 到 Basalt 原生
```

### 场景 E:**低纹理 (草地/墙面/天空)**

```jsonc
"config.optical_flow_detection_grid_size": 35,     // 更密,更多候选
"config.optical_flow_detection_num_points_cell": 3,
"config.optical_flow_detection_min_threshold": 3,  // 放宽 FAST 阈值

"config.vinit_tracker_min_stereo_landmarks": 6,    // 草地下三角化少
"config.vinit_tracker_min_pnp_landmarks": 5
```

### 场景 F:**纯 Basalt (完全不启 VINS,做 A/B 对比)**

```jsonc
"config.vinit_enable": false
```

---

## VINS 初始化参数详解

### `vinit_enable` (bool, 默认 true)

**整体开关**。false 时 `VioInitializer` 和 `VisualPoseTracker` 都不加载,0 开销。

### `vinit_min_frames` / `vinit_max_frames` (int)

VINS 攒帧窗口:
- `min_frames` 之前永远返回 `NEED_MORE_FRAMES`(默认 10)
- 攒到 `min_frames` 开始每帧判运动充分性 + 解方程
- `max_frames` 之前没成功 → `STATIC_FALLBACK`(默认 60)

**调参规则:** `max_frames = fps × 期望等待秒数`。眼镜 30Hz 要等 2 秒 → 60。

### `vinit_min_avg_parallax_px` (double, 默认 1.5)

**判运动充分性**最关键的阈值。平均光流视差 < 这个数 → 判静态,一直等。

**单位:像素/帧**。校准:
- MH_05 悬停:0.06 px/帧 → 1.5 确保不触发 ✓
- 眼镜走路 30Hz:1-3 px/帧 → 1.5 恰好触发
- MOO09 shake:7.5 px/帧 → 远超阈值 ✓

**提高** → 更鲁棒(只在真运动时触发),但静态启动场景会错过
**降低** → 轻微运动也触发,但容易被噪声误判

### `vinit_min_translation_m` (double, 默认 0.03)

视觉累积平移(第一帧到当前帧的左相机位移)< 这个数 → 判原地旋转,一直等。

单位:米。防止只转不走的情况(重力/bg 可观但 scale 不可观)。

### `vinit_tracker_min_stereo_landmarks` (int, 默认 8)

第一帧 stereo 三角化出的可用 landmark 少于这个数 → tracker 失败,重新试第一帧。

**适用放宽:** 鱼眼镜头 FOV 大 landmark 多,可 10-15;pinhole 窄 FOV 或低纹理场景放到 6-8。

### `vinit_tracker_min_pnp_landmarks` (int, 默认 6)

后续帧 PnP 可用 landmark 少于这个数 → tracker 判失败。

通常比 `min_stereo_landmarks` 低一点(有 track 丢失)。

### `vinit_tracker_max_depth_m` (double, 默认 20.0)

三角化出的 landmark 深度大于这个值 → 剔除(远处景深不准)。

- 10cm 基线:5-20m 远处深度误差已经大,收紧到 20
- 50cm 基线:可放宽到 50-100
- 室内近景:10 够用

### `vinit_tracker_huber_px` / `vinit_tracker_outlier_px` (double)

PnP 的 Huber loss 阈值和完全剔除阈值。

- `huber_px`:残差 > 这个值的点被 down-weight(默认 2.0 像素)
- `outlier_px`:残差 > 这个值的点完全不参与(默认 10.0 像素)

**低分辨率 (640×480 以下):** 阈值减半(1.0 / 5.0)
**高分辨率 (1080p 以上):** 阈值翻倍(4.0 / 20.0)

---

## 看日志判断 VINS 是否工作

跑的时候 `stderr` 会打:

```
[VINS init] aligned at frame 32  bg=[-0.007 -0.001 0.025]  |g|=9.81  replaying 32 frames...
[VINS init] replay t_0: T_w_i.t=0 0 0 v=-0.031 -0.030 0.106
[VINS init] replay complete, state ALIGNED
```

**成功 3 行日志的含义:**
1. `aligned at frame N` — VINS 第 N 帧收敛成功
2. `replay t_0` — 重放时第一帧 pose/velocity(T 应为 0,v 应接近真实初速度)
3. `replay complete` — 重放完毕,进入 ALIGNED 状态

**其它可能的日志:**

```
[VINS init] fallback to static init after 60 frames     ← 超时,回退静态 init (静态场景正常)
```

```
[VINS init] replay FAILED, fallback to static            ← 重放失败,回退 (极少见)
```

---

## 快速验证

```bash
# 1. 用默认模板跑 MH_05(静态,应 fallback)
./build/basalt_vio --config-path data/basalt.config.json --dataset-path .../MH_05_difficult ...
# 期望: [VINS init] fallback to static init after 60 frames

# 2. 用默认模板跑 MOO09(动态,应触发)
./build/basalt_vio --config-path data/basalt.config.json --dataset-path .../MOO09_short_1_updown ...
# 期望: [VINS init] aligned at frame N
```

---

## 常见问题

**Q: 我在 config 里加的 `vinit_*` 没生效?**

检查 JSON 嵌套对不对:所有参数必须在 `"value0"` 对象内,前缀 `config.`。例:

```json
{"value0": {"config.vinit_enable": true}}
```

**Q: VINS 永远 fallback,但我的场景明明有运动?**

打开 debug 看 tracker 状态(src/vi_estimator/sqrt_keypoint_vio.cpp 加临时 cout):检查 `tr_out.num_tracked` 和 `avg_parallax_px`。可能是:
1. 标定文件错(wrong intrinsics → 三角化失败)
2. 阈值太严(调低 `vinit_min_avg_parallax_px`)
3. 场景一直只有旋转没平移(`vinit_min_translation_m` 挡住)

**Q: VINS 触发后 ATE 反而变差?**

跟 MOO09 一样 — Basalt 原生已经接近性能极限,VINS 的重放等于"从次优初值重新 BA",不一定赢。**只在 Basalt 原本会炸的场景下有用**。可以 `vinit_enable: false` 关掉做 A/B 对比。

**Q: 想针对不同 sensor 保留多套 config 怎么办?**

建议命名:`basalt.{sensor}.config.json`,例如:
- `basalt.euroc.config.json`
- `basalt.xreal.config.json`
- `basalt.msdmo.config.json`
