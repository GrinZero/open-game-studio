---
name: monster-workflow
description: 将怪物模型推进到绑定、零训练动作求解和引擎级洁净交付，默认使用 Monster vNext 本地 2 关卡管线；传统 Colab + DINOv2 路线按需查阅归档文档。
---

# Monster 工作流（vNext 默认主干）

默认执行 **Monster vNext 本地零训练 2 关卡管线**（工作台 `monster_vnext` 8 节点 DAG，CLI 入口 `npm run monster:sop -- vnext <subcmd>`）。每完成一个实际步骤后，用「已完成：… 下一步：…」简短提示；到达 **Gate 1 / Gate 2** 人工审阅关卡必须停下等待用户确认，严禁把未通过门禁或占位 GLB 当成完成。

## 制作目录与恢复

- 新建或接续角色先读 [角色独立工作目录规范](references/character-workspace.md)（制作根 `scratch/work/<character_id>/`）。
- 查运行环境与 Python 入口读 [当前实现与操作入口](references/runtime.md)。
- 查模型贴图压缩规范请按需加载 `glb-compress/SKILL.md`（保留未压缩源，Godot 关闭 Draco）。

## 默认主干：4 阶段 / 2 关卡

1. **Stage 1 · 骨架净化 + 测地蒙皮 + 装备保护（`vnext skin`）**
   - 自动保护 `Prop_*` / `Weapon.*` / `Quiver*` / `Bow*` / `Arrow*` 装备骨与刚性绑定；清理零长与端点重合重复骨（规范命名校验仍复用 `validate_canonical_rig_bone_names`）。
   - 按空间几何（非盲信骨名）识别四足 `FL/FR/HL/HR` 或双足 `L/R` 近地支撑簇（`rest_min_z - Z_min ≤ 5% H`）；四足前肢缺链或悬空时自动重构并重绑。
   - **Gate 1 审阅**：展示多网格 16 姿态极限拉伸（P99 ≤ 1.50×、坏边 ≤ 0.50%、峰值 ≤ 4.00×、0 重复骨、装备漂移 ≤ 5 mm）及足垫象限，等待用户确认。

2. **Stage 2 · 单/双轨运动源与可微时空求解**
   - 工作台 `monster_vnext` DAG 支持 **单轨（A 或 B，另一轨标 `skipped`）或双轨汇合**。
   - **Track A（`vnext retarget` / `vnext solve`）**：四足 `trot`/`pounce`、双足 `biped_walk`/`biped_run` 及跨形态重定向，支持 `Thigh`/`Shin`/`Toes`/`Tarsus\d+`；联合约束躯干承重高度、逐点锁脚、胶囊防穿插与 Swing-Twist 限位。
   - **Track B（`vnext video-recon`）**：0 训练图视频逆向 3D 动作，输出统一含 `local_quats` + `joint_omega` 的 NPZ，可直连 `bake-glb` 或回送 `solve --input-npz`。

3. **Stage 3 · 引擎级洁净烘焙（`vnext bake-glb`）**
   - 仅 `Root` 保留平移通道，子骨纯旋转、0 缩放轨；保留装备刚性挂点。

4. **Stage 4 · 多网格 10 项真门禁回环审计（`vnext audit-glb`）**
   - 全变形网格聚合校验（按世界/主体静止底面计算穿地，不取 `meshes[0]`），同时输出顶层 `binary_channels` 与 `glb_sha256`。
   - **硬阻断规则**：缺求解证据、`0` 支撑样本、足垫象限覆盖不全、滑速 P95 > 35 mm/s、跨缝角跳变超限、空壳 GLB 或哈希不符一律判 **FAIL**（禁 `N/A -> PASS` 或 `7/10` 放行）。
   - **Gate 2 审阅**：展示真实回读视频与 10/10 审计报告，等待用户放行入库。

## 常用 CLI 命令

```sh
# Stage 1: 净化 + 测地蒙皮 + 空间足垫 + Gate 1
npm run monster:sop -- vnext skin <rigged.glb> --out-dir scratch/work/<id>/vnext --archetype <quadruped|biped>

# Stage 2a: 程序化求解（quadruped: trot/pounce; biped: biped_walk/biped_run）或跨形态重定向
npm run monster:sop -- vnext solve --rig-npz <vnext_rig_data.npz> --contact-pads <contact_pads.json> \
  --prior <trot|biped_walk> --also-in-place --out-dir scratch/work/<id>/vnext/motions --out-json <solve.json>
npm run monster:sop -- vnext retarget --rig-npz <vnext_rig_data.npz> --contact-pads <contact_pads.json> \
  --out-dir scratch/work/<id>/vnext/motions

# Stage 2b: Zero-Train 视频逆向
npm run monster:sop -- vnext video-recon --rig-npz <rig.npz> --proxy-npz <proxy.npz> \
  --camera-json <cam.json> --video-path <video.mp4> --out-npz <motion.npz>

# Stage 3–4: 洁净烘焙 + 10 项硬门禁回环审计
npm run monster:sop -- vnext bake-glb --rig-blend <rig_vnext_geodesic.blend> \
  --motion-npz <motion.npz> --out-glb <action.glb> --action-name <name>
npm run monster:sop -- vnext audit-glb <action.glb> --full-roundtrip --loop \
  --archetype <quadruped|biped> --root-motion-mode root_motion \
  --solver-metrics-json <solve.json> --out-json <audit.json>
```

## 关键验收阈值

| 指标 | 硬门槛 |
| --- | --- |
| G01–G03 通道与权重 | `anims≥1`、子骨平移=0、缩放=0、蒙皮存在、≤4 权重且归一误差 `<1e-4` |
| G04–G05 实动形变 | P99 边拉伸 `≤1.35×`、坏边比例 `≤0.20%` |
| G06 穿地与装备 | 全主体穿地 `≤3.0 mm`、装备刚性漂移 `≤5.0 mm` |
| G07 循环连续性 | 首末闭合 `≤0.5° & ≤1.0 mm` 且末独立帧→首帧角步连续 |
| G08–G09 物理限位 | 必须含求解证据；自穿插 `≤5.0 mm`、限位超差 `≤1.0°` |
| G10 支撑覆盖与滑速 | 四足 `FL/FR/HL/HR`、双足 `L/R` 全覆盖且样本 `>0`；悬空 `≤2.5 mm`、滑速 P95 `≤35 mm/s` |

## 传统云端路线（按需归档）

旧 Colab + SkinTokens + DINOv2 合成训练 + G1/G2/G3 流程与 `colab-guard` 生命周期规则已下沉至 [references/legacy-v3-colab.md](references/legacy-v3-colab.md)（保留兼容子命令 `preflight` / `g1-pack` / `joint-limits` / `g2-pack` / `g3-exam` / `deliver` / `colab-guard` / `formal-gate`）。

## 交付与边界

- 返回项目与资源版本、产物路径、10 项门禁证据、`glb_sha256` 及未验证项（引擎/人工/GPU）。
- 编写文档或局部检查时禁止启动 Colab GPU。
