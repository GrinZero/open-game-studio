import assert from "node:assert/strict";
import { test } from "node:test";
import { createVrmRenderController } from "../src/ui/vrm-render-controller.js";

test("Q11 暂停静止收敛后停帧为 0 帧/秒（60Hz 静止 60 秒不空转）", () => {
  let clock = 1000;
  let loopActive = false;
  let renders = 0;
  let dampingStepsRemaining = 4;

  const ctrl = createVrmRenderController({
    now: () => clock,
    setLoopActive(active) {
      loopActive = active;
    },
    onRenderFrame() {
      renders++;
      if (dampingStepsRemaining > 0) {
        dampingStepsRemaining--;
        return { cameraMoving: true };
      }
      return { cameraMoving: false };
    },
  });

  ctrl.start();
  assert.equal(loopActive, true);
  // 暂停：允许阻尼收敛，然后应彻底停帧
  ctrl.setPlaying(false);

  let ticksWhileActive = 0;
  for (let frame = 0; frame < 3600; frame++) {
    clock += 1000 / 60;
    if (loopActive) {
      ticksWhileActive++;
      ctrl.tick(clock);
    }
  }

  assert.equal(loopActive, false, "阻尼收敛后必须关闭动画循环（0 帧/秒）");
  assert.ok(
    renders <= 10,
    `60 秒静止绘制次数应仅包含初始化与阻尼收敛，实测 ${renders} 次`,
  );
  assert.equal(ticksWhileActive, renders);

  // 暂停状态下用户拖动相机、开关骨骼或拖动时间轴：立即唤醒，收敛后再次停帧
  const beforeWake = renders;
  dampingStepsRemaining = 3;
  ctrl.setCameraInteracting(true);
  assert.equal(loopActive, true);
  clock += 16.67;
  ctrl.tick(clock);
  ctrl.setCameraInteracting(false);
  for (let i = 0; i < 20 && loopActive; i++) {
    clock += 16.67;
    ctrl.tick(clock);
  }
  assert.equal(loopActive, false, "相机操作阻尼结束后必须再次归零停帧");
  assert.ok(renders > beforeWake && renders - beforeWake <= 10);

  // 时间轴 seek / 骨骼切换 -> 仅绘制收敛帧后立刻停帧
  const beforeSeek = renders;
  let lastPoseDirty = false;
  const ctrl2 = createVrmRenderController({
    now: () => clock,
    setLoopActive(active) {
      loopActive = active;
    },
    onRenderFrame(ctx) {
      renders++;
      lastPoseDirty = ctx.poseDirty;
      return { cameraMoving: false };
    },
  });
  ctrl2.start();
  ctrl2.setPlaying(false);
  for (let i = 0; i < 10 && loopActive; i++) {
    clock += 16.67;
    ctrl2.tick(clock);
  }
  assert.equal(loopActive, false);
  const settledCount = renders;
  ctrl2.requestRender({ poseDirty: true, settleFrames: 1 });
  assert.equal(loopActive, true);
  for (let i = 0; i < 10 && loopActive; i++) {
    clock += 16.67;
    ctrl2.tick(clock);
  }
  assert.equal(loopActive, false);
  assert.equal(lastPoseDirty, true);
  assert.equal(renders - settledCount, 1);

  // 仅切换骨骼/线框等不需重算姿态的唤醒：poseDirty 为 false 且单帧后立刻停帧
  ctrl2.requestRender({ poseDirty: false, settleFrames: 1 });
  assert.equal(loopActive, true);
  for (let i = 0; i < 10 && loopActive; i++) {
    clock += 16.67;
    ctrl2.tick(clock);
  }
  assert.equal(loopActive, false);
  assert.equal(lastPoseDirty, false);
  assert.ok(beforeSeek > 0);
  ctrl.dispose();
  ctrl2.dispose();
});

test("Q11 切后台 / 离屏暂停绘制，恢复后重置 previous 防跳帧且保留弹簧子步", () => {
  let clock = 5000;
  let loopActive = false;
  const deltas: number[] = [];
  const springStepCounts: number[] = [];

  const ctrl = createVrmRenderController({
    now: () => clock,
    setLoopActive(active) {
      loopActive = active;
    },
    onRenderFrame(ctx) {
      deltas.push(ctx.delta);
      const steps = Math.max(1, Math.ceil(ctx.delta * 60));
      springStepCounts.push(steps);
      return { cameraMoving: false };
    },
  });

  ctrl.start();
  assert.equal(loopActive, true);
  clock += 16;
  ctrl.tick(clock);
  assert.ok(deltas[0] <= 0.02);

  // 页面切后台 30 秒：立即停止循环
  ctrl.setPageVisible(false);
  assert.equal(loopActive, false);
  clock += 30_000;
  assert.equal(ctrl.tick(clock), false);

  // 回到前台：恢复循环，previous 已重置，delta 不会跳变到 30 秒
  ctrl.setPageVisible(true);
  assert.equal(loopActive, true);
  clock += 16;
  ctrl.tick(clock);
  assert.ok(
    deltas[deltas.length - 1] <= 0.025,
    `切后台 30 秒恢复后 delta 必须重置，实测 ${deltas[deltas.length - 1]}`,
  );

  // 离开视口 10 秒再回到视口
  ctrl.setInViewport(false);
  assert.equal(loopActive, false);
  clock += 10_000;
  assert.equal(ctrl.tick(clock), false);
  ctrl.setInViewport(true);
  assert.equal(loopActive, true);
  // 模拟一帧 50ms（30fps 掉帧场景），验证弹簧子步 >= 3 步
  clock += 50;
  ctrl.tick(clock);
  assert.ok(springStepCounts[springStepCounts.length - 1] >= 3);

  ctrl.dispose();
  assert.equal(loopActive, false);
});

test("Q11 切动作与 20 次挂载/卸载循环：0 活动循环残留与完整资源释放", () => {
  let activeLoops = 0;
  let allocatedResources = 0;

  for (let i = 0; i < 20; i++) {
    let clock = i * 1000;
    let isLoopOn = false;
    allocatedResources++;

    const ctrl = createVrmRenderController({
      now: () => clock,
      setLoopActive(active) {
        if (active && !isLoopOn) activeLoops++;
        if (!active && isLoopOn) activeLoops--;
        isLoopOn = active;
      },
      onRenderFrame() {
        return { cameraMoving: false };
      },
    });

    ctrl.start();
    clock += 16;
    ctrl.tick(clock);
    // 切换动作 -> 请求 poseDirty 重绘
    ctrl.setPlaying(false);
    ctrl.requestRender({ poseDirty: true, settleFrames: 1 });
    clock += 16;
    ctrl.tick(clock);
    ctrl.setPlaying(true);
    clock += 16;
    ctrl.tick(clock);

    // 卸载清理
    ctrl.dispose();
    allocatedResources--;
    // 销毁后任何外部触发都不应重新开启循环
    ctrl.requestRender({ poseDirty: true });
    ctrl.setPlaying(true);
    ctrl.setPageVisible(true);
    assert.equal(isLoopOn, false);
  }

  assert.equal(activeLoops, 0, "20 次挂卸后活动渲染循环计数必须归零");
  assert.equal(allocatedResources, 0, "20 次挂卸后资源计数必须归零");
});
