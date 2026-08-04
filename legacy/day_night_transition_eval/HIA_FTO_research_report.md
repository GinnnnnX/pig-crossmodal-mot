# HIA-FTO: 面向昼夜转换的多猪目标跟踪关联方法报告

## 1. 核心标题

**HIA-FTO: 融合共享中枢、惯性预测与转换冻结的昼夜跨模态多猪目标跟踪方法**

该方法面向猪场白天 RGB、夜间近红外 NIR 以及昼夜转换阶段的多目标跟踪任务，重点解决模态变化、遮挡粘连和猪只外观相似导致的身份关联不稳定问题。

## 2. 摘要

猪场多目标跟踪在昼夜连续监测中存在明显的跨模态困难：同一头猪在 RGB 与 NIR 画面中的表观差异较大，而多头猪之间又高度相似，导致传统 ByteTrack、BoT-SORT 或 FTO-SORT 类方法在昼夜转换阶段容易出现 ID switch、轨迹中断和重复建轨。本文拟提出一种 HIA-FTO 方法，即 Hub-guided Inertial Association Farm Track Optimizer。该方法以 tracking-by-detection 为基础，不重新设计检测器，而是在关联阶段引入共享中枢状态、自适应权重分配、惯性运动预测、局部猪群关系建模和转换阶段部分冻结机制。初步实现已作为独立实验模块接入 OinkTrack day/night/transition 评估流程，可复用已有检测结果快速测试其对 AssA、IDF1、IDSW 和 Frag 的影响。

## 3. 研究背景

精准养殖需要对猪只进行长期、连续、低成本的个体行为监测。多目标跟踪可以为采食、运动、健康状态和异常行为分析提供基础轨迹数据。

现有猪场跟踪方法通常在单一光照或单一模态下验证较多，但真实猪场存在白天可见光、夜间近红外补光以及昼夜转换等复杂情况。在昼夜转换阶段，检测器可能仍能检测到猪只，但跟踪器历史外观记忆与当前画面特征不一致，导致身份关联性能下降。

前期 OinkTrack 分阶段诊断显示，transition 阶段是主要薄弱环节。与 day 和 night 相比，transition 阶段的 AssA、IDF1 明显下降，IDSW 和 Frag 明显升高，说明问题更集中在关联稳定性，而不是单纯检测失败。

## 4. 存在问题

当前方法主要存在以下不足：

1. **RGB/NIR 表观差异大**  
   同一头猪在 RGB 与 NIR 下颜色、纹理和亮度统计不同，直接使用历史外观模板容易失效。

2. **多猪外观高度相似**  
   猪只缺少稳定区分性外观标志，普通 ReID 或简单外观匹配容易误关联。

3. **昼夜转换阶段不确定性强**  
   转换阶段不是简单的 RGB 或 NIR 二分类，而是存在曝光变化、补光切换和混合模态特征，固定关联权重难以适应。

4. **遮挡粘连导致轨迹污染**  
   猪只聚集或重叠时，如果继续更新外观模板，错误检测框可能污染轨迹记忆。

5. **传统运动模型不足**  
   单独依赖 Kalman 预测或 IoU 匹配，难以利用猪群整体运动关系来恢复短时丢失目标。

## 5. 现有研究基础

本研究主要参考两类工作：

1. **FTO-SORT 类猪场多目标跟踪方法**  
   FTO-SORT 针对猪场场景提出轨迹 ID 优化思想，利用猪只数量相对稳定、遮挡后可恢复等场景先验，减少误建轨和 ID 混乱。其优势是贴合猪场 MOT 任务，但对 RGB/NIR 转换阶段的模态不确定性建模不足。

2. **ProtoTrack 类 RGB/NIR 跨模态原型跟踪方法**  
   Prototype-based cross-modal object tracking 使用 RGB/NIR 多模态原型和可靠性更新机制，解决单目标跨模态跟踪中的模板漂移问题。其优势是能处理模态切换，但原方法面向单目标跟踪，不能直接用于多猪 MOT。

因此，本研究不做简单 A+B 拼接，而是将其共同启发转化为一个新的 MOT 关联模块：在多猪跟踪框架中引入跨模态共享身份记忆、转换期权重调节和惯性关系预测。

## 6. 研究问题

本文拟解决的核心问题是：

**在 RGB/NIR 昼夜转换、猪只遮挡粘连和检测置信度波动的条件下，如何保持多猪轨迹 ID 的连续性？**

进一步拆分为：

1. 如何判断当前应更相信外观、运动、共享身份还是局部关系？
2. 如何在转换阶段抑制错误外观更新，避免轨迹记忆污染？
3. 如何利用猪只运动惯性和猪群局部关系预测未来方向，增强遮挡后的关联？
4. 如何结合猪场数量稳定先验，减少误检造成的新轨迹？

## 7. 总体思路

本文采用 tracking-by-detection 框架，保留现有检测器输出，不将主要创新放在检测网络上。核心改动位于关联阶段。

整体流程如下：

```text
输入视频帧
  -> 猪只检测器输出检测框
  -> 提取检测框外观、位置、置信度和局部关系
  -> 构建共享中枢状态 Hub
  -> 根据模态状态和遮挡程度动态分配关联权重
  -> 使用惯性系统预测未来位置和方向
  -> 在转换阶段部分冻结 RGB/NIR 原型更新
  -> 结合 FTO 数量约束完成轨迹管理
  -> 输出多猪轨迹 ID
```

当前代码实现为快速实验版：复用 `phase-ByteTrack` 保存的检测结果，只替换关联和轨迹管理模块，用于快速验证该思路是否能改善 transition 阶段的关联指标。

## 8. 模型架构

### 8.1 共享中枢层

共享中枢层不属于 RGB 分支，也不属于 NIR 分支，而是轨迹身份的统一状态表示。其输入包括：

- 检测框几何信息；
- crop 外观直方图特征；
- 轨迹历史速度和方向；
- 局部猪群关系；
- 当前模态状态；
- 检测置信度和遮挡程度。

每条轨迹维护：

```text
Track_i = {
  bbox_state,
  velocity,
  acceleration,
  P_rgb,
  P_nir,
  P_shared,
  hub_state,
  relation_state,
  reliability
}
```

其中 `P_rgb`、`P_nir` 和 `P_shared` 分别表示 RGB 原型、NIR 原型和共享身份原型。

### 8.2 自适应关联权重

最终关联代价由多种线索共同决定：

```text
Cost = w_iou * C_iou
     + w_motion * C_motion
     + w_direction * C_direction
     + w_app * C_app
     + w_hub * C_hub
     + w_relation * C_relation
```

权重根据 transition 强度、遮挡程度、检测置信度和轨迹可靠性动态变化。正常稳定阶段更依赖 IoU 和外观；昼夜转换阶段降低外观权重，提高共享中枢、运动方向和关系权重。

### 8.3 惯性运动预测

轨迹预测不只使用上一帧位置，而是引入速度、加速度和局部关系流：

```text
pred_center = center + velocity + inertia_weight * acceleration
              + transition_score * relation_motion_weight * group_flow
```

这样在转换或遮挡阶段，即使外观不可靠，也可以利用运动惯性和周围猪只关系预测目标未来位置。

### 8.4 转换阶段部分冻结

在 transition 阶段，RGB/NIR 外观快速变化，直接更新原型容易造成身份污染。因此引入冻结系数：

```text
freeze_gamma = f(transition_score, overlap, detection_confidence, lost_state)
```

当 transition 强、遮挡重、检测置信度低时，提高原型更新动量，减少当前帧对 `P_rgb`、`P_nir` 和 `P_shared` 的影响。该机制不是冻结轨迹位置，而是冻结不可靠的外观更新，同时继续保留运动传播。

### 8.5 FTO 风格数量约束

猪栏中猪只数量相对稳定。当当前检测数突然上升时，优先认为可能存在误检或重复框，抑制低置信新轨迹；当检测数下降时，延长 lost track 保留时间，避免遮挡后 ID 被过早删除。

## 9. 创新点

1. **共享中枢式跨模态轨迹表示**  
   不采用简单 RGB/NIR 双分支，而是构建融合外观、运动、关系和模态状态的共享 Hub 表示。

2. **转换感知的自适应关联权重**  
   根据昼夜转换强度和遮挡程度动态调整外观、运动、方向、关系等线索的重要性。

3. **惯性-关系联合运动预测**  
   在速度和加速度基础上引入局部猪群关系流，用于预测目标未来方向和位置，增强遮挡后的关联。

4. **转换阶段部分冻结机制**  
   在 RGB/NIR 过渡阶段抑制不可靠外观更新，防止轨迹原型被错误检测框污染。

5. **结合猪场数量先验的轨迹管理**  
   利用猪只数量稳定性进行新轨迹抑制和 lost track 保留，减少 transition 阶段 ID 断裂。

## 10. 数据集采集方案及预设

除 OinkTrack 公开数据外，后续可建立一个小规模可控 RGB/NIR 转换数据集，用于验证 HIA-FTO 在真实模态切换下的有效性。

### 10.1 采集设备

计划使用 Intel RealSense D435i 相机同步采集：

- RGB 通道画面；
- 近红外 NIR 通道画面；
- 可选深度信息，用于辅助标注、遮挡分析和质量筛选。

最终模型推理阶段优先使用 RGB/NIR，不强依赖深度，避免方法只适用于带深度相机的场景。

### 10.2 采集场景

建议采集以下场景：

1. 白天自然光 RGB；
2. 夜间 NIR 补光；
3. RGB 到 NIR 的转换过程；
4. NIR 到 RGB 的转换过程；
5. 猪只聚集、遮挡、粘连、快速移动场景。

每段视频建议控制在 1 到 3 分钟，便于标注和快速实验。每个场景采集多段短视频，比采集单个超长视频更利于阶段性分析。

### 10.3 抽帧预设

数据处理阶段采用间隔抽帧，形成可控研究样本：

```text
原始视频
  -> 按固定 fps 抽帧
  -> 按阶段切分: day / night / transition
  -> 生成 MOT 格式数据
  -> 标注 bbox 和 ID
```

建议预设：

- 普通阶段：5 fps 抽帧；
- 转换阶段：8 到 10 fps 抽帧，保留更多模态变化细节；
- 快速运动片段：提高抽帧密度；
- 静止片段：降低抽帧密度，减少重复标注。

这样可以实现“间歇式研究”：不必全量标注长视频，而是按昼夜阶段、转换窗口和典型遮挡片段抽取短序列，逐步验证模块效果。

### 10.4 标注策略

标注时建议采用短片段连续 ID，而不是要求全天跨视频 ID 一致：

- 每个短 clip 内保证所有可见猪只有连续 ID；
- 静止猪只可通过前后帧继承框辅助标注；
- 运动、遮挡、粘连位置重点人工修正；
- 深度信息可用于辅助判断遮挡关系，但不作为最终评价输入。

### 10.5 数据划分

建议划分为：

```text
Train: day + night + 少量 transition
Val: 不同栏位或不同时间段 transition
Test: 独立 transition + 遮挡粘连片段
```

评价时单独报告：

- day；
- night；
- day_to_night；
- night_to_day；
- occlusion / crowding subset。

## 11. 实验设计

### 11.1 对比方法

建议与以下方法比较：

- ByteTrack；
- BoT-SORT；
- FTO-SORT；
- HIA-FTO 几何版；
- HIA-FTO 外观 + Hub 版；
- HIA-FTO 完整版。

### 11.2 评价指标

重点指标：

- HOTA；
- AssA；
- IDF1；
- IDSW；
- Frag；
- MOTA；
- FP / FN。

其中 AssA、IDF1、IDSW 和 Frag 更能反映本文关注的关联问题。

### 11.3 消融实验

建议消融：

1. 去掉共享 Hub；
2. 去掉自适应权重，使用固定权重；
3. 去掉惯性方向预测；
4. 去掉关系流；
5. 去掉 transition 部分冻结；
6. 去掉数量约束。

## 12. 当前实现状态

目前已实现独立实验版，位于：

```text
G:\PyProject_Pig\code\experiments\day_night_transition_eval
```

核心文件：

```text
hia_fto_tracker.py
run_hia_fto_phase.py
run_server_hia_fto_experiment.sh
```

该版本复用已有 `phase-ByteTrack` 检测结果，不重新训练检测器。当前用于验证关联思想是否有效；若实验结果显示 transition 阶段 IDF1、AssA、IDSW 或 Frag 有改善，后续可将自适应权重分配和冻结系数替换为可学习 MLP 模块。

服务器快速运行：

```bash
cd /home/pig/projects/PyProject_Pig/code/experiments/day_night_transition_eval
source /home/pig/miniconda3/etc/profile.d/conda.sh
conda activate pig

RUN_PREPARE=0 RUN_SOURCE_TRACKING=0 SPLITS="transition" bash run_server_hia_fto_experiment.sh
```

## 13. 小结

本研究的关键不是简单拼接 FTO-SORT 和 ProtoTrack，而是将猪场 MOT 的数量先验、RGB/NIR 跨模态原型记忆、共享中枢状态、自适应权重、惯性预测和转换冻结统一到一个关联模块中。该方法重点针对昼夜转换阶段的身份关联失败问题，符合前期诊断结果，也便于在现有 OinkTrack 实验框架中快速验证。
