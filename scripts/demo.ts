import path from "node:path";
import { StudioCore } from "../src/server/core.js";
import { createProjectFromStarterTemplate } from "../src/server/starter-templates.js";

const core = new StudioCore();
try {
  const root = path.resolve("var/demo/star-maker");
  const existing = core.listProjects().find((p) => p.root === root);
  if (existing) {
    console.log(`示例项目已存在：${existing.id}`);
    process.exitCode = 0;
  } else {
    const { project } = createProjectFromStarterTemplate(core, {
      templateId: "star-maker-demo",
      root,
      locale: "zh-CN",
    });
    console.log(
      `已创建示例项目：${project.id}\n目录：${root}\n未执行生成、审核或引擎验收。`,
    );
  }
} finally {
  core.close();
}
