export const previewEn = {
  // Asset preview switcher
  "preview.switcherAria": "{name} preview mode",

  // Model preview
  "modelPreview.viewerLoadFailed": "Unable to load 3D viewer",
  "modelPreview.webglLost":
    "3D preview WebGL context lost. Click retry to restore.",
  "modelPreview.loadFailed":
    "Unable to display this model. Check the GLB file.",
  "modelPreview.expandAria": "Expand {name}",
  "modelPreview.expandTitle": "Expand view",
  "modelPreview.modalTitle": "Model Preview · {name}",
  "modelPreview.closeAria": "Close model preview",
  "modelPreview.autoRotate": "Auto-rotate: {state}",
  "modelPreview.stateOn": "On",
  "modelPreview.stateOff": "Off",
  "modelPreview.pauseAnimation": "Pause Animation",
  "modelPreview.playAnimation": "Play Animation",
  "modelPreview.resetView": "Reset View",
  "modelPreview.loadingViewer": "Loading 3D viewer…",
  "modelPreview.loadingProgress": "Loading model {percent}%",
  "modelPreview.loadingModel": "Loading model…",
  "modelPreview.hintInteractive": "Drag to orbit · Scroll to zoom",
  "modelPreview.hintPassive": "Click to inspect · Auto-rotating",
  "modelPreview.clipsAria": "{name} animations",

  // VRM test motions & stage
  "vrm.motion.walk": "Standard Walk Test",
  "vrm.motion.idle": "Idle Breathe Test",
  "vrm.motion.turnSkirt": "180° Turn Skirt Test",
  "vrm.canvasAria": "Live VRM motion viewport",
  "vrm.webglLost": "WebGL context lost. Click retry to restore preview.",
  "vrm.noHumanoid":
    "This file has no valid VRM humanoid rig and cannot run motion tests.",
  "vrm.loadFailed": "Failed to load VRM model",
  "vrm.waitModelLoad": "Please wait for the VRM model to finish loading",
  "vrm.invalidVrma": "This file does not contain a playable VRMA humanoid motion",
  "vrm.startFailed": "Unable to start VRM preview: {message}",
  "vrm.sectionAria": "{name} motion preview",
  "vrm.testMotion": "Test Motion",
  "vrm.builtinOption": "{label} · Built-in",
  "vrm.loadingMotion": "Loading motion…",
  "vrm.loadVrma": "Load VRMA",
  "vrm.loadCustomVrmaAria": "Load custom VRMA",
  "vrm.vrmaImportError":
    "Unable to load VRMA motion. Check the file format and humanoid animation data.",
  "vrm.playing": "Playing",
  "vrm.paused": "Paused",
  "vrm.viewportHint": "Drag to orbit · Scroll to zoom · Right-drag to pan",
  "vrm.loadingSkeleton": "Loading VRM and humanoid rig…",
  "vrm.pauseTestAria": "Pause test",
  "vrm.playTestAria": "Play test",
  "vrm.pause": "Pause",
  "vrm.play": "Play",
  "vrm.progressAria": "Motion timeline",
  "vrm.currentFrameAria": "Current frame",
  "vrm.frameCounter": "{frame} / {total} f",
  "vrm.replayAria": "Replay test",
  "vrm.replayTitle": "Play from start",
  "vrm.physics": "Physics: {state}",
  "vrm.physicsLoading": "Loading",
  "vrm.physicsNone": "No SpringBone",
  "vrm.bones": "Bones",
  "vrm.wireframe": "Wireframe",
  "vrm.resetView": "Reset View",
  "vrm.noteCustom": "Custom VRMA · Preview only",
  "vrm.noteBuiltin": "Built-in humanoid motion · 90 frames / 30 fps",
  "vrm.springJointsSuffix": " · {count} physics joints",

  // Canvas drop
  "canvas.drop.noImage": "No image received. Please drop an image file.",
  "canvas.drop.tooMany": "You can drop at most 12 images at a time.",
  "canvas.drop.unsupportedFormat":
    "Please drop a PNG, JPG, WebP, or GIF image.",
  "canvas.drop.emptyImage": "Cannot import an empty image.",
  "canvas.drop.tooLarge": "Total image size exceeds 200 MB.",
  "canvas.drop.defaultName": "Image",
  "canvas.drop.unreadableImage":
    "No readable image received. Save the image locally and drop the file.",
  "canvas.drop.urlOnly":
    "This drag only provided an image URL. Save the image locally and drop the file.",
  "canvas.drop.unsupportedOrLarge":
    "Image format is unsupported or exceeds 200 MB.",
  "canvas.drop.fetchFailed": "Failed to fetch image",
  "canvas.drop.invalidEncoding":
    "Invalid image encoding. Save the image locally and drop the file.",
  "canvas.drop.cannotRead":
    "Unable to read this image. Save the image locally and drop the file.",

  // Canvas clipboard
  "canvas.clipboard.groupError":
    "Create a new production group instead to preserve independent run history.",
  "canvas.clipboard.crossProjectError":
    "Paste asset references within the same project.",

  // Codex references store
  "codex.ref.clearedNotice":
    "Open Game Studio: User cleared all workbench references. Subsequent messages no longer reference previously selected assets.",
} as const satisfies Record<string, string>;

export type PreviewTranslationKey = keyof typeof previewEn;

export const previewZhCN: Record<PreviewTranslationKey, string> = {
  // Asset preview switcher
  "preview.switcherAria": "{name}预览方式",

  // Model preview
  "modelPreview.viewerLoadFailed": "无法加载 3D 查看器",
  "modelPreview.webglLost": "3D 预览 WebGL 上下文已丢失，请点击重试恢复",
  "modelPreview.loadFailed": "无法显示此模型，请检查 GLB 文件",
  "modelPreview.expandAria": "放大查看 {name}",
  "modelPreview.expandTitle": "放大查看",
  "modelPreview.modalTitle": "模型预览 {name}",
  "modelPreview.closeAria": "关闭模型预览",
  "modelPreview.autoRotate": "自动旋转：{state}",
  "modelPreview.stateOn": "开",
  "modelPreview.stateOff": "关",
  "modelPreview.pauseAnimation": "暂停动画",
  "modelPreview.playAnimation": "播放动画",
  "modelPreview.resetView": "重置视角",
  "modelPreview.loadingViewer": "正在加载 3D 查看器…",
  "modelPreview.loadingProgress": "正在加载模型 {percent}%",
  "modelPreview.loadingModel": "正在加载模型…",
  "modelPreview.hintInteractive": "拖动旋转 · 滚轮缩放",
  "modelPreview.hintPassive": "点击查看 · 自动旋转",
  "modelPreview.clipsAria": "{name} 动画",

  // VRM test motions & stage
  "vrm.motion.walk": "标准步行测试",
  "vrm.motion.idle": "待机呼吸测试",
  "vrm.motion.turnSkirt": "转身裙摆测试",
  "vrm.canvasAria": "VRM 实时动作画面",
  "vrm.webglLost": "WebGL 上下文已丢失，请点击重试恢复预览",
  "vrm.noHumanoid": "此文件没有可用的 VRM 人形骨架，无法执行动作测试",
  "vrm.loadFailed": "VRM 模型加载失败",
  "vrm.waitModelLoad": "请等待 VRM 模型加载完成",
  "vrm.invalidVrma": "此文件不包含可播放的 VRMA 人形动作",
  "vrm.startFailed": "无法启动 VRM 预览：{message}",
  "vrm.sectionAria": "{name} 动作预览",
  "vrm.testMotion": "测试动作",
  "vrm.builtinOption": "{label} · 内置",
  "vrm.loadingMotion": "加载动作中…",
  "vrm.loadVrma": "载入 VRMA",
  "vrm.loadCustomVrmaAria": "载入自定义 VRMA",
  "vrm.vrmaImportError":
    "无法加载 VRMA 动作，请检查文件格式与人形动作数据。",
  "vrm.playing": "正在播放",
  "vrm.paused": "已暂停",
  "vrm.viewportHint": "拖动旋转 · 滚轮缩放 · 右键平移",
  "vrm.loadingSkeleton": "正在加载 VRM 与人形骨架…",
  "vrm.pauseTestAria": "暂停测试",
  "vrm.playTestAria": "播放测试",
  "vrm.pause": "暂停",
  "vrm.play": "播放",
  "vrm.progressAria": "动作进度",
  "vrm.currentFrameAria": "当前帧",
  "vrm.frameCounter": "{frame} / {total} 帧",
  "vrm.replayAria": "重播测试",
  "vrm.replayTitle": "从头播放",
  "vrm.physics": "物理：{state}",
  "vrm.physicsLoading": "加载中",
  "vrm.physicsNone": "无 SpringBone",
  "vrm.bones": "骨骼",
  "vrm.wireframe": "线框",
  "vrm.resetView": "重置视角",
  "vrm.noteCustom": "自定义 VRMA · 仅用于本次预览",
  "vrm.noteBuiltin": "内置人形动作 · 90 帧 / 30 fps",
  "vrm.springJointsSuffix": " · {count} 个物理关节",

  // Canvas drop
  "canvas.drop.noImage": "没有收到图片，请拖入图片文件。",
  "canvas.drop.tooMany": "每次最多拖入 12 张图片。",
  "canvas.drop.unsupportedFormat": "请拖入 PNG、JPG、WebP 或 GIF 图片。",
  "canvas.drop.emptyImage": "不能导入空图片。",
  "canvas.drop.tooLarge": "图片总大小超过 200 MB。",
  "canvas.drop.defaultName": "图片",
  "canvas.drop.unreadableImage":
    "没有收到可读取的图片，请将图片保存后拖入文件。",
  "canvas.drop.urlOnly": "此拖拽只传递了图片地址，请将图片保存后拖入文件。",
  "canvas.drop.unsupportedOrLarge": "图片格式不支持或大小超过 200 MB。",
  "canvas.drop.fetchFailed": "图片读取失败",
  "canvas.drop.invalidEncoding": "图片编码无效，请将图片保存后拖入文件。",
  "canvas.drop.cannotRead": "无法读取这张图片，请将图片保存后拖入文件。",

  // Canvas clipboard
  "canvas.clipboard.groupError": "制作分组需新建，以保留独立运行记录",
  "canvas.clipboard.crossProjectError": "请在同一项目内粘贴资源引用",

  // Codex references store
  "codex.ref.clearedNotice":
    "Open Game Studio：用户已移除全部工作台引用。后续消息不再默认引用先前所选素材。",
};
