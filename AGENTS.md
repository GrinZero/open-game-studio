# 项目协作要求

## 角色制作目录

- 新建角色、接续制作或整理角色数据时，先读 [角色独立工作目录规范 v1](packages/monster/skills/monster-workflow/references/character-workspace.md)，核对角色根、固定版本与现有脚本兼容路径；目录契约与实际路径迁移分别验收。

## 工作台版本标识

- 每次插件更新（功能、修复、界面、技能、配置或文档）都执行 `npm run build`，刷新顶部版本标识，再同步到运行目录。
- 标识使用 `v<package.json version>-YYYYMMDDHHmmss`，构建时间使用 `Asia/Taipei`；禁止在页面打开时生成时间戳。
- `npm run check:distribution` 必须通过，确保 HTTP 和 MCP 内嵌工作台显示相同标识。界面构建标识与服务兼容性标记 `studioBuild` 分开维护，纯界面更新无需改变服务兼容性。

## 所有更新必须热更新

- 每次修改完成后，必须将更新同步到用户正在使用的工作台，并验证生效，才能向用户报告完成。不能只修改源码或生成构建产物。
- 代码更新须完成相应构建与必要检查，并同步到实际运行目录。当前本地运行目录默认为 `~/.local/share/codex-integrations/game-studio-local/runtime`；操作前核实当前服务配置。
- 界面更新必须同步 HTTP 与 MCP 内嵌工作台的构建产物，刷新或重新打开用户正在使用的工作台，确认当前界面显示新版本。
- 必须区分聊天侧栏、新开的验证页面与用户实际正在看的主窗口工作台。新页面已更新不能证明旧页面已刷新；无法刷新实际页面时，明确告知用户，不能声称已完成热更新。
- 服务端更新必须使正在运行的服务加载新代码；优先热重载，必要时执行最小范围的服务重启。更新过程中保留项目登记库、项目文件和用户数据。
- 文档或配置更新也必须同步到对应的运行位置；无需为纯文档修改重复构建未变更的代码。
- 优先使用已有服务的热更新方式，避免仅为更新界面重新安装整个插件或中断无关服务。
- 如无法完成热更新，必须说明具体阻碍和当前未生效的部分，不能将仅完成源码修改描述为已完成更新。

## Core CI 本地验证一致性

- 为与 `.github/workflows/core-ci.yml` 及 `.github/workflows/documentation.yml` 保持一致，推送前可在本地依次执行以下验证命令（`npm run build` 已包含 `scripts/check-distribution.mjs`）：
  ```sh
  npm run lint
  npm run format:check
  npm run check
  npm run check:docs
  npm run build
  npx playwright install chromium
  npm test
  node scripts/ci-smoke.mjs
  ```

## Monster CI 本地验证一致性

- 为与 `.github/workflows/monster.yml` 保持一致，在本地运行 Monster 纯 CPU 检查前，使用固定版本清单安装依赖：
  ```sh
  python3 -m pip install -r packages/monster/requirements-ci.txt
  ```
- 如使用独立虚拟环境，可通过 `MONSTER_PYTHON=/path/to/venv/bin/python` 或在 `packages/monster/.venv` 中安装上述依赖，再执行：
  ```sh
  npm run monster:check
  ```
- `packages/monster/requirements-ci.txt` 仅用于 CI 与本地纯 CPU 回归验证；Colab GPU worker 依赖仍维护在 `packages/monster/worker/requirements.txt`。

## CI 本地验证命令

提交变更前，按需运行与 `.github/workflows/core-ci.yml` 和 `.github/workflows/monster.yml` 对齐的严格本地检查：

```sh
npm run lint
npm run format:check
npm run check
npm run check:docs
npm run build
npm run check:distribution
npm test
node scripts/ci-smoke.mjs
npm run monster:lint
npm run monster:format:check
npm run monster:check
```

- Python Ruff 检查也可直接执行 `ruff check packages/monster` 与 `ruff format --check packages/monster`（使用 `packages/monster/pyproject.toml` 配置）。
- 运行 `npm ci` 会通过 `prepare` 自动安装 Husky pre-commit 钩子，提交时由 `lint-staged` 对暂存文件执行严格检查。
