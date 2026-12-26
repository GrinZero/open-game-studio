# Monster 传统云端路线（Colab + DINOv2 + G1/G2/G3）

> 本文件归档传统 3 关卡 Colab + SkinTokens + DINOv2 合成训练路线；默认本地 0 训练生产入口请回到 [SKILL.md](../SKILL.md)。

## 核心参考

- [MonsterStudio 完整流程与用户审计规范](workflow-and-audit.md)
- [当前实现与操作入口](runtime.md)
- [v3 算法与运行参数](video2rig-v3.md)
- [审计记录与版本失效规则](reviews.md)
- [候选视频审阅规范 v1](candidate-video-review.md)

## 阶段命令总览

1. **Preflight + 水密壳 + U1 上传**（`sop_preflight.py`）：
   - `npm run monster:sop -- preflight --monster-id <id> --input <source.glb> --project-root .`
   - 展示 `preflight_front_side.png` 与 `preflight_watertight_shell.png` 后停下等待用户确认。
   - 用户确认后携带 `--review-visual --user-quote "<原话>" --sync-u1` 上传 U1。
   - 全部骨骼须符合 `monster-bone-taxonomy-v3` 解剖学命名，禁止携带匿名骨 `bone_0..N`。

2. **四候选生成 + 装饰恢复 + G1**（`sop_g1_pack.py`）：
   - `npm run monster:sop -- g1-pack --monster-id <id> --archetype humanoid --project-root . --drive-root "$MONSTER_DRIVE_ROOT"`
   - 产出 4 套候选视频、`g1_review.html` 与骨骼命名核验表，完成后用 `colab-guard safe-shutdown --reason stage1_candidates_fetched` 释放独占实例。

3. **关节限位探测 + 50 姿态采样 + G2**（`sop_joint_limits.py` / `sop_formal_gate.py` / `sop_g2_pack.py`）：
   - `npm run monster:sop -- joint-limits --monster-id <id> --project-root . --drive-root "$MONSTER_DRIVE_ROOT" probe --archetype humanoid`
   - `npm run monster:sop -- formal-gate rig --monster-id <id> --project-root . --drive-root "$MONSTER_DRIVE_ROOT"`
   - `npm run monster:sop -- g2-pack --monster-id <id> --seed 42 --num-poses 50 --project-root . --drive-root "$MONSTER_DRIVE_ROOT"`

4. **U2 + DINOv2 合成训练 + G3 考试**（`sop_g3_exam.py`）：
   - `npm run monster:sop -- g3-exam --monster-id <id> --project-root . --drive-root "$MONSTER_DRIVE_ROOT" --exam-video <exam.mp4>`
   - 默认 5,000 姿态、EEVEE 8 spp、`MONSTER_BACKBONE=dinov2-small`，严格区分 `3d_gt` / `2d_only` / `unlabeled_video` 三类误差边界。

5. **批次动作交付与 Colab 守卫**（`sop_delivery.py` / `sop_colab_guard.py`）：
   - `npm run monster:sop -- deliver --monster-id <id> --actions idle:loop walk:loop run:loop slash:once --project-root . --drive-root "$MONSTER_DRIVE_ROOT"`
   - 跨会话租约管理：`acquire-lease` / `safe-shutdown --reason final_batch_approved`。
   - 返修分级失效：`npm run monster:sop -- gate --monster-id <id> request-changes --gate <G1|G2|G3|final_batch> --change-type <type> --quote "<用户原话>"`。
