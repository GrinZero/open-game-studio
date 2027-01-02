import {
  createContext,
  createElement,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
  type ReactNode,
} from "react";
import type { AssetCategory } from "../shared/asset-categories";
import type { GenerationKind, GenerationTask } from "../shared/types";

export const SUPPORTED_LOCALES = ["en", "zh-CN"] as const;
export type Locale = (typeof SUPPORTED_LOCALES)[number];

export const LOCALE_STORAGE_KEY = "codex_locale";

const en = {
  // Common
  "common.close": "Close",
  "common.cancel": "Cancel",
  "common.save": "Save",
  "common.all": "All",
  "common.retry": "Retry",
  "common.text": "Text",
  "common.note": "Note",
  "common.workflow": "Workflow",
  "common.resource": "Asset",
  "common.notStarted": "Not started",

  // Locale switcher
  "locale.switchToEn": "Switch language to English",
  "locale.switchToZh": "切换界面语言为简体中文",
  "locale.shortEn": "EN",
  "locale.shortZh": "中文",

  // Theme
  "theme.toggle": "Toggle theme",

  // Navigation & shell
  "nav.workbench": "Workbench",
  "nav.allProjects": "All Projects",
  "nav.collections": "Collections",
  "nav.archived": "Archived",
  "nav.archivedProjects": "Archived Projects",
  "nav.projectListNav": "Project list navigation",
  "nav.closeProjectListNav": "Close project list navigation",
  "nav.collapseProjectListNav": "Collapse project list navigation",
  "nav.expandProjectListNav": "Expand project list navigation",
  "nav.localWorkbench": "Local Workbench",
  "nav.coreConnected": "Core Connected",
  "nav.backToProjects": "Back to Projects",
  "nav.loadingInterrupted": "Loading interrupted",
  "nav.openingProject": "Opening project…",
  "nav.openingWorkspace": "Opening project workspace…",
  "nav.workspaceLoadError": "Unable to load project workspace",

  // Projects list & actions
  "projects.searchPlaceholder": "Search projects…",
  "projects.linkExisting": "Link Existing",
  "projects.newProject": "New Project",
  "projects.loading": "Loading workbench…",
  "projects.missingDirectory": "Missing folder",
  "projects.missingDirectoryError":
    "Project folder is missing. Restore the original path or use MCP project_manage relocate.",
  "projects.coverAlt": "{name} cover",
  "projects.changeCover": "Change cover",
  "projects.setCover": "Set cover",
  "projects.coverActionAria": "{name}: {action}",
  "projects.startNewProject": "Start a new project",
  "projects.createdToast": "Project created and opened",
  "projects.coverSavedToast": "Project cover saved",
  "projects.loadingCoverModal": "Loading cover settings…",
  "projects.coverModalError": "Unable to load project cover dialog",
  "projects.closeError": "Dismiss error",

  // Project modal
  "projectModal.titleCreate": "New Project",
  "projectModal.titleLink": "Link Existing Project",
  "projectModal.nameLabel": "Project Name",
  "projectModal.namePlaceholder": "e.g., Starforger",
  "projectModal.parentDirLabel": "Parent Folder",
  "projectModal.projectDirLabel": "Project Folder",
  "projectModal.placeholderParent":
    "Choose a parent folder for the project subfolder",
  "projectModal.placeholderCreate": "Choose or enter project folder",
  "projectModal.placeholderLink": "Choose an existing project folder",
  "projectModal.picking": "Choosing…",
  "projectModal.pickFolder": "Choose Folder",
  "projectModal.helpSubdir":
    "Creates a subfolder named after the project inside the parent folder.",
  "projectModal.helpCreate":
    "Uses this folder directly; creates it if missing and preserves existing files.",
  "projectModal.helpLink":
    "Links an existing game folder without moving or reorganizing files.",
  "projectModal.createSubdir": "Create subfolder from project name",
  "projectModal.finalPath": "Final project path",
  "projectModal.targetEngine": "Target Engine",
  "projectModal.collectionOptional": "Collection (optional)",
  "projectModal.collectionPlaceholder": "e.g., Mainline Production",
  "projectModal.submitCreate": "Create Project",
  "projectModal.submitLink": "Link Project",

  // Relocate project modal
  "relocateModal.title": "Relocate Project Folder",
  "relocateModal.description":
    'Could not find the original folder for "{name}". Choose or enter the moved folder path to restore access.',
  "relocateModal.newDirLabel": "New Project Folder",
  "relocateModal.placeholder": "Choose or enter the new absolute folder path",
  "relocateModal.originalPath": "Original path:",
  "relocateModal.confirm": "Confirm Relocation",
  "relocateModal.relocatedToast": "Project folder relocated",

  // Engines
  "engine.godot": "Godot",
  "engine.unity": "Unity",
  "engine.unreal": "Unreal",
  "engine.other": "General",

  // Asset kinds
  "kind.image": "Image",
  "kind.model": "3D Model",
  "kind.document": "Document",
  "kind.source": "Source",
  "kind.audio": "Audio",
  "kind.video": "Video",

  // Workflow statuses
  "status.pending": "Waiting",
  "status.awaiting_agent": "Awaiting Codex",
  "status.awaiting_manual": "Awaiting Submit",
  "status.awaiting_review": "In Review",
  "status.succeeded": "Completed",
  "status.cancelled": "Cancelled",
  "status.active": "Active",

  // Generation kinds
  "generation.image": "Image",
  "generation.video": "Video",
  "generation.model": "3D Model",
  "generation.animation": "3D Animation",
  "generation.audio": "Audio",

  // Generation task statuses
  "task.draft": "Draft",
  "task.running": "Generating",
  "task.succeeded": "Completed",
  "task.failed": "Failed",
  "task.interrupted": "Interrupted",
  "task.cancelled": "Stopped",

  // Asset categories (display only; storage tags stay "分类:*")
  "category.character": "Character",
  "category.equipment": "Equipment",
  "category.foliage": "Foliage",
  "category.architecture": "Architecture",
  "category.prop": "Prop",
  "category.scene": "Scene",
  "category.ui": "UI",
  "category.vfx": "VFX",
  "category.audio": "Audio",
  "category.document": "Document",
  "category.other": "Other",
  "category.groupByUsage": "By usage",
  "category.collapseAll": "Collapse all",
  "category.expandAll": "Expand all",
  "category.groupAria": "{category}, {count} assets",
  "category.emptySearch": "No matching assets. Try another name or category.",
  "category.emptyList": "No assets yet. Import files below.",
  "category.usageLabel": "Category",
  "category.autoOption": "Auto · {category}",
  "category.assignedToast": "Assigned to {category}",
  "category.restoredAutoToast": "Restored automatic category",
  "category.saveFailed": "Failed to save category",

  // Version badge
  "version.reloading": "Reloading workbench",
  "version.reload": "Reload workbench",
  "version.title":
    "Open Game Studio {marker} · Click to force reload the workbench",
  "version.reloadFailed":
    "Reload failed, but the workbench is still usable. Click the version badge to retry, or close and reopen the workbench if the host blocks refresh.",
  "version.dismissReloadNotice": "Dismiss reload notice",

  // Loading & error boundaries
  "fallback.loadingModule": "Loading workbench module…",
  "error.chunkLoad":
    "Failed to load the latest UI bundle (network interruption or recent hot reload). Your project and drafts are safe—retry loading or refresh the page.",
  "error.moduleLoadFallback":
    "Failed to load UI module. Please retry or refresh the page.",
  "error.retryLoad": "Retry",
  "error.refreshPage": "Refresh page",
  "error.retryMarkdown": "Retry Markdown render",

  // API & transport errors
  "api.codexMessageUnsupported":
    'Sending to chat is not supported in this window. Use "Open Codex Session" instead.',
  "api.codexMessageRejected":
    "Codex did not accept the production message. Retry or open a standalone session.",
  "api.codexReferencesUnsupported":
    "Cannot add chat references directly from this window. Copy the reference and paste it into Codex.",
  "api.incompleteWorkbenchHtml":
    "Server did not return a complete workbench page. Please retry.",
  "api.importFileCount": "Submit 1 to 12 files per upload",
  "api.importEmptyFile": "Cannot import an empty file",
  "api.importTooLarge": "File set exceeds 200 MB",
  "api.requestFailed": "Request failed ({status})",
  "api.requestFailedWithText": "Request failed ({status} {statusText})",
  "api.invalidResponse": "Invalid response format ({status})",
  "api.docRequestFailed": "Document request failed ({status})",
  "api.docRequestFailedWithText":
    "Document request failed ({status} {statusText})",
  "api.fileTooLarge": "File exceeds 200 MB",
  "api.fileRequestFailed": "File request failed ({status})",
  "api.fileTransferInvalid": "Invalid file transfer",
  "api.fileIntegrityFailed": "File integrity verification failed",
  "api.fileLengthMismatch": "File transfer length mismatch",
  "api.fileChangedDuringTransfer":
    "Source file changed during transfer. Please fetch again.",
  "api.fileTransferFailed": "File transfer failed",

  // MCP boot shell & reconnect
  "mcp.connecting": "Connecting to workbench…",
  "mcp.reconnectTitle": "Workbench upgraded — reconnect required",
  "mcp.reconnectDetail":
    "This plugin is still connected to an older service. Reconnect the Open Game Studio plugin to reopen the workbench, or open the latest version in your browser. All projects and assets are preserved.",
  "mcp.openNewWorkbench": "Open new workbench",
  "mcp.openLinkFallback":
    "Open {url} to use the new workbench, or reconnect the Open Game Studio plugin.",

  // Project cover modal & image
  "cover.untitledProject": "Untitled Project",
  "cover.unreadable": "Unable to load cover",
  "cover.loading": "Loading cover…",
  "cover.invalidFormat": "Please choose a PNG, JPG, WebP, or GIF image",
  "cover.imageTooLarge": "Image exceeds 200 MB",
  "cover.decodeError": "Unable to read this image. Choose a valid image file.",
  "cover.modalTitle": "Set Project Cover",
  "cover.modalDescription":
    "{name} · Choose from imported images or upload a new cover.",
  "cover.previewAlt": "Project cover preview",
  "cover.projectImages": "Project Images",
  "cover.uploadImage": "Upload Image",
  "cover.uploadAria": "Upload cover image",
  "cover.help":
    "Supports PNG, JPG, WebP, GIF. Uploaded images are added to project assets and saved as the cover.",
  "cover.loadingImages": "Loading project images…",
  "cover.emptyImages": "No images available yet. Upload one as the project cover.",
  "cover.remove": "Remove Cover",
  "cover.save": "Save Cover",

  // Resource composer & menu
  "resource.menuLabel": "Add resource",
  "resource.section.documents": "Documents",
  "resource.section.assets": "Assets",
  "resource.section.import": "Import & Reference",
  "resource.choice.document.label": "Document",
  "resource.choice.document.detail": "Write a Markdown production brief",
  "resource.choice.existingDocument.label": "Existing Document",
  "resource.choice.existingDocument.detail":
    "Reference an existing project document",
  "resource.choice.text.label": "Text",
  "resource.choice.text.detail": "Reusable prompts and sticky notes",
  "resource.choice.image.label": "Image",
  "resource.choice.image.detail":
    "Generate images from prompts and references",
  "resource.choice.video.label": "Video",
  "resource.choice.video.detail":
    "Generate videos from prompts and references",
  "resource.choice.model.label": "3D Model",
  "resource.choice.model.detail": "Create 3D models from text or images",
  "resource.choice.animation.label": "3D Animation",
  "resource.choice.animation.detail":
    "Rig characters and add motion clips",
  "resource.choice.audio.label": "Audio",
  "resource.choice.audio.detail": "Create music, SFX, or voice clips",
  "resource.choice.source.label": "Source File",
  "resource.choice.source.detail": "Import code or editable source files",
  "resource.choice.path.label": "Reference Local Path",
  "resource.choice.path.detail":
    "Select a project or local file path with zero copy",
  "resource.choice.upload.label": "Upload",
  "resource.choice.upload.detail": "Import files from your computer",
  "resource.choice.library.label": "Add from Library",
  "resource.choice.library.detail":
    "Reuse pinned versions of project assets",
  "resource.node.defaultHeading": "Asset Production",
  "resource.node.loadingTask": "Loading task…",
  "resource.doc.readFailed": "Unable to read document",
  "resource.doc.loading": "Loading document…",
  "resource.media.playFailed":
    "Unable to play media. Check the file format or codec.",

  // Resource dialogs
  "dialog.doc.defaultName": "Production Brief",
  "dialog.doc.defaultText": "# Production Brief\n\n",
  "dialog.doc.fetchFailed": "Failed to load document",
  "dialog.doc.editTitle": "Edit Document",
  "dialog.doc.createTitle": "New Document",
  "dialog.doc.nameLabel": "Document Name",
  "dialog.doc.modeEdit": "Edit",
  "dialog.doc.modePreview": "Preview",
  "dialog.doc.contentLabel": "Document Content",
  "dialog.doc.versionHint":
    "Saves as a new revision and updates this node; other canvases keep their pinned revision.",
  "dialog.doc.save": "Save Document",
  "dialog.library.documentsTitle": "Reference Existing Document",
  "dialog.library.allTitle": "Add from Library",
  "dialog.library.searchAria": "Search asset library",
  "dialog.library.searchPlaceholder": "Search name or tags…",
  "dialog.library.kindAria": "Asset type",
  "dialog.library.allKinds": "All types",
  "dialog.library.emptySearch": "No matching assets.",
  "dialog.library.emptyDocuments":
    "No documents in this project yet. Create a document or upload a Markdown file first.",
  "dialog.library.emptyAssets":
    "Asset library is empty. Upload files or create an asset first.",
  "dialog.library.pinnedHint":
    "Adds a pinned revision reference that can be reused across multiple canvases.",
  "dialog.library.revisionCount": "{count} revisions",
  "dialog.library.versionAria": "{name} revision",
  "dialog.library.addReference": "Add Reference",
  "dialog.gen.defaultName": "New {kind}",
  "dialog.gen.title": "Create {kind}",
  "dialog.gen.nameLabel": "Asset Name",
  "dialog.gen.promptLabel": "Production Prompt",
  "dialog.gen.promptPlaceholderAnimation":
    "Describe skeleton type, motions, and whether playback is in-place…",
  "dialog.gen.promptPlaceholderDefault":
    "Describe usage, style, content, and quality requirements…",
  "dialog.gen.aspectRatio": "Aspect Ratio",
  "dialog.gen.durationSeconds": "Duration (sec)",
  "dialog.gen.motions": "Motions",
  "dialog.gen.transparentBg": "Transparent background",
  "dialog.gen.referencesTitle": "Reference Assets & Text",
  "dialog.gen.pinnedVersion": "Pinned v{version}",
  "dialog.gen.referencesHint":
    "Add reference images, documents, or notes first, or generate directly from the prompt.",
  "dialog.gen.animationNeedsModel":
    "Select a 3D model as the animation input.",
  "dialog.gen.codexHint":
    "Produced via local Codex and configured tools. Prompt, settings, and pinned references are saved; tool login, billing, and capabilities are checked by the provider.",
  "dialog.gen.codexUnavailable":
    "Local Codex is currently unavailable. You can save the task and run it later.",
  "dialog.gen.saveTask": "Save Task",
  "dialog.gen.start": "Start Production",
  "dialog.gen.pinnedInputs": "Pinned Inputs",
  "dialog.gen.textOnlyHint": "Generated from text prompt.",
  "dialog.gen.settingsTitle": "Production Settings",
  "dialog.gen.settingAspectRatio": "Aspect Ratio",
  "dialog.gen.settingDuration": "Duration",
  "dialog.gen.settingAnimation": "Motions",
  "dialog.gen.settingTransparent": "Transparent Background",
  "dialog.gen.settingSize": "Resolution",
  "dialog.gen.settingQuality": "Quality",
  "dialog.gen.settingStyle": "Style",
  "dialog.gen.boolOn": "On",
  "dialog.gen.boolOff": "Off",
  "dialog.gen.durationValue": "{value} s",
  "dialog.gen.failedHint":
    "This production task did not finish automatically. If you already have an external output, adopt it below; remote jobs will not be resubmitted automatically.",
  "dialog.gen.technicalDetails": "Technical Details",
  "dialog.gen.taskId": "Task ID",
  "dialog.gen.localLogDir": "Local Record Folder",
  "dialog.gen.adoptLabel": "Adopt Imported Output",
  "dialog.gen.adoptPlaceholder": "Choose a pinned asset revision…",
  "dialog.gen.adoptButton": "Adopt Output",
  "dialog.gen.stop": "Stop Local Run",

  // Codex references & handoff
  "codex.ref.resetError": "Unable to reset chat references: {message}",
  "codex.ref.removeError": "Failed to remove reference. Please retry.",
  "codex.ref.barAria": "Active chat references",
  "codex.ref.heading": "Active Chat References",
  "codex.ref.clearAll": "Clear",
  "codex.ref.multiLabel": "{canvas} · {count} items",
  "codex.ref.removeAria": "Remove reference {label}",
  "codex.ref.updating": "Updating references…",
  "codex.ref.ready":
    "Added to conversation context. You can describe your request directly.",
  "codex.ref.retrySync": "Please retry syncing reference state.",
  "codex.handoff.title": "Add Chat Reference",
  "codex.handoff.description":
    "Reference selected assets to describe what you want in chat. References preserve pinned versions and linked inputs.",
  "codex.handoff.unsupportedEmbedded":
    "This host does not support direct references yet. Copy the reference and paste it into Codex chat.",
  "codex.handoff.unsupportedBrowser":
    "The browser workbench cannot attach directly to chat. Open the workbench inside Codex, or copy and paste the reference.",
  "codex.handoff.loading": "Loading selected references…",
  "codex.handoff.readError": "Unable to read references. Please retry.",
  "codex.handoff.reload": "Reload",
  "codex.handoff.addError": "Failed to add reference. Please retry.",
  "codex.handoff.addedToast":
    "Chat reference added. You can now describe your request to Codex.",
  "codex.handoff.copiedToast":
    "Reference copied. Paste it into your Codex chat.",
  "codex.handoff.selectedCount": "{count} selected",
  "codex.handoff.upstreamCount": " · {count} linked inputs",
  "codex.handoff.detailsSummary": "View reference details",
  "codex.handoff.charCount": "{count} chars",
  "codex.handoff.detailsAria": "Reference details",
  "codex.handoff.clipboardError":
    "Clipboard access is restricted. The reference is selected—press ⌘C or Ctrl+C to copy, then paste into Codex.",
  "codex.handoff.statusCopied": "Reference copied — ready to paste into chat",
  "codex.handoff.statusDirect":
    "Will be sent with your next message to Codex",
  "codex.handoff.statusCopy": "Copy and paste to reference in chat",
  "codex.handoff.copiedButton": "Copied",
  "codex.handoff.copyButton": "Copy Reference",
  "codex.handoff.addButton": "Add Reference",

  // Live sync
  "sync.statusAria": "Collaboration sync status",
  "sync.live": "Live Sync · Connected",
  "sync.reconnecting": "Reconnecting live sync…",
  "sync.reconnectingAria": "Live sync reconnecting, click to reconnect now",
  "sync.reconnectingTitle": "Click to reconnect and refresh now",
  "sync.reconnectingAction": "Reconnecting · Retry",
  "sync.connecting": "Connecting live sync…",

  // Starter templates gallery (Home & Empty Canvas)
  "templates.sectionTitle": "Starter Templates",
  "templates.sectionSubtitle":
    "Start with bundled sample art, notes, and pre-wired workflows in one click—no manual folder setup needed.",
  "templates.startFromTemplate": "Start from a Starter Template",
  "templates.showGallery": "Show Templates",
  "templates.hideGallery": "Hide Templates",
  "templates.canvasCount": "{count} canvases",
  "templates.canvasCountSingle": "1 canvas",
  "templates.nodeCount": "{count} nodes",
  "templates.useOneClick": "Use Template",
  "templates.creating": "Creating project…",
  "templates.customizePath": "Custom path",
  "templates.customizePathAria": "Customize path and engine for {title}",
  "templates.createdToast": 'Starter project "{name}" created and opened',
  "templates.loadError": "Unable to load starter templates",
  "templates.createError": "Failed to create project from template",

  // Template customize modal
  "templateModal.title": "Create from Template · {title}",
  "templateModal.nameLabel": "Project Name",
  "templateModal.rootLabel": "Project Folder (optional)",
  "templateModal.rootPlaceholder":
    "Leave empty to auto-create inside the default workspace folder",
  "templateModal.rootHelp":
    "Leave blank to automatically generate a unique local folder, or pick an empty game project directory.",
  "templateModal.submit": "Create & Open",

  // Empty canvas starter templates
  "canvasEmpty.title": "This is your creative canvas",
  "canvasEmpty.hintLine1":
    'Drag assets from the left dock, or click "Note" above.',
  "canvasEmpty.hintLine2":
    'Select an asset and click "Create Character" to start production.',
  "canvasEmpty.templatesHeading": "Or start with a built-in canvas template",
  "canvasEmpty.applyButton": "Load into Canvas",
  "canvasEmpty.applying": "Applying template…",
  "canvasEmpty.appliedToast": 'Loaded template "{title}" into canvas',
  "canvasEmpty.applyError": "Failed to apply template to canvas",
} as const satisfies Record<string, string>;

export type TranslationKey = keyof typeof en;

const zhCN: Record<TranslationKey, string> = {
  // Common
  "common.close": "关闭",
  "common.cancel": "取消",
  "common.save": "保存",
  "common.all": "全部",
  "common.retry": "重试",
  "common.text": "文本",
  "common.note": "便签",
  "common.workflow": "制作流程",
  "common.resource": "资源",
  "common.notStarted": "未开始",

  // Locale switcher
  "locale.switchToEn": "Switch language to English",
  "locale.switchToZh": "切换界面语言为简体中文",
  "locale.shortEn": "EN",
  "locale.shortZh": "中文",

  // Theme
  "theme.toggle": "切换主题",

  // Navigation & shell
  "nav.workbench": "工作台",
  "nav.allProjects": "全部项目",
  "nav.collections": "项目集",
  "nav.archived": "已归档",
  "nav.archivedProjects": "已归档项目",
  "nav.projectListNav": "项目列表导航",
  "nav.closeProjectListNav": "关闭项目列表导航",
  "nav.collapseProjectListNav": "收起项目列表导航",
  "nav.expandProjectListNav": "展开项目列表导航",
  "nav.localWorkbench": "本地工作台",
  "nav.coreConnected": "Core 已连接",
  "nav.backToProjects": "返回项目列表",
  "nav.loadingInterrupted": "加载中断",
  "nav.openingProject": "正在打开项目…",
  "nav.openingWorkspace": "正在打开项目工作台…",
  "nav.workspaceLoadError": "无法加载项目工作台",

  // Projects list & actions
  "projects.searchPlaceholder": "搜索项目…",
  "projects.linkExisting": "关联已有项目",
  "projects.newProject": "新建项目",
  "projects.loading": "正在读取工作台…",
  "projects.missingDirectory": "目录丢失",
  "projects.missingDirectoryError":
    "项目目录丢失。可在关联已有项目后恢复原路径，或使用 MCP project_manage 的 relocate 操作。",
  "projects.coverAlt": "{name}封面",
  "projects.changeCover": "更换封面",
  "projects.setCover": "设置封面",
  "projects.coverActionAria": "{name}：{action}",
  "projects.startNewProject": "开始一个新项目",
  "projects.createdToast": "项目已创建并打开",
  "projects.coverSavedToast": "项目封面已保存",
  "projects.loadingCoverModal": "正在加载封面设置…",
  "projects.coverModalError": "无法加载项目封面窗口",
  "projects.closeError": "关闭错误",

  // Project modal
  "projectModal.titleCreate": "新建项目",
  "projectModal.titleLink": "关联已有项目",
  "projectModal.nameLabel": "项目名称",
  "projectModal.namePlaceholder": "例如：星铸者",
  "projectModal.parentDirLabel": "父目录",
  "projectModal.projectDirLabel": "项目目录",
  "projectModal.placeholderParent": "选择用于创建子文件夹的父目录",
  "projectModal.placeholderCreate": "选择或填写项目文件夹",
  "projectModal.placeholderLink": "选择已有项目文件夹",
  "projectModal.picking": "选择中…",
  "projectModal.pickFolder": "选择文件夹",
  "projectModal.helpSubdir": "将在父目录内按项目名称创建子文件夹。",
  "projectModal.helpCreate":
    "直接使用此文件夹；目录不存在时会创建，已有文件保留。",
  "projectModal.helpLink": "选择已有游戏目录进行关联，不移动或重排原有文件。",
  "projectModal.createSubdir": "按项目名称创建子文件夹",
  "projectModal.finalPath": "最终项目路径",
  "projectModal.targetEngine": "目标引擎",
  "projectModal.collectionOptional": "项目集（可选）",
  "projectModal.collectionPlaceholder": "例如：主线制作",
  "projectModal.submitCreate": "创建项目",
  "projectModal.submitLink": "关联项目",

  // Relocate project modal
  "relocateModal.title": "重新定位项目目录",
  "relocateModal.description":
    "未能找到项目「{name}」的原始目录。请选择或输入移动后的新文件夹路径以恢复访问。",
  "relocateModal.newDirLabel": "新项目目录",
  "relocateModal.placeholder": "选择或填写项目的新文件夹绝对路径",
  "relocateModal.originalPath": "原路径：",
  "relocateModal.confirm": "确认重定位",
  "relocateModal.relocatedToast": "项目目录已重新定位",

  // Engines
  "engine.godot": "Godot",
  "engine.unity": "Unity",
  "engine.unreal": "Unreal",
  "engine.other": "通用",

  // Asset kinds
  "kind.image": "图片",
  "kind.model": "3D 模型",
  "kind.document": "文档",
  "kind.source": "源文件",
  "kind.audio": "音频",
  "kind.video": "视频",

  // Workflow statuses
  "status.pending": "等待前置",
  "status.awaiting_agent": "等待 Codex",
  "status.awaiting_manual": "等待提交",
  "status.awaiting_review": "待审核",
  "status.succeeded": "已完成",
  "status.cancelled": "已取消",
  "status.active": "进行中",

  // Generation kinds
  "generation.image": "图片",
  "generation.video": "视频",
  "generation.model": "3D 模型",
  "generation.animation": "3D 动画",
  "generation.audio": "音频",

  // Generation task statuses
  "task.draft": "待制作",
  "task.running": "制作中",
  "task.succeeded": "已完成",
  "task.failed": "制作失败",
  "task.interrupted": "已中断",
  "task.cancelled": "已停止",

  // Asset categories
  "category.character": "角色",
  "category.equipment": "装备",
  "category.foliage": "植被",
  "category.architecture": "建筑",
  "category.prop": "道具",
  "category.scene": "场景",
  "category.ui": "界面",
  "category.vfx": "特效",
  "category.audio": "音效",
  "category.document": "文档",
  "category.other": "其他",
  "category.groupByUsage": "按用途分类",
  "category.collapseAll": "收起全部",
  "category.expandAll": "展开全部",
  "category.groupAria": "{category}，{count} 个资源",
  "category.emptySearch": "没有匹配的资源，试试其他名称或分类。",
  "category.emptyList": "暂无可用资源，点击下方导入。",
  "category.usageLabel": "用途分类",
  "category.autoOption": "自动 · {category}",
  "category.assignedToast": "已归入{category}",
  "category.restoredAutoToast": "已恢复自动分类",
  "category.saveFailed": "分类保存失败",

  // Version badge
  "version.reloading": "正在重新加载工作台",
  "version.reload": "重新加载工作台",
  "version.title": "Open Game Studio {marker} · 点击强制重新加载整个工作台",
  "version.reloadFailed":
    "重新加载失败，当前工作台仍可使用。请点击版本号重试；若宿主不支持刷新，请关闭并重新打开工作台。",
  "version.dismissReloadNotice": "关闭刷新提示",

  // Loading & error boundaries
  "fallback.loadingModule": "正在加载工作台模块…",
  "error.chunkLoad":
    "未能加载最新页面资源（可能是网络中断或工作台刚完成热更新）。项目与草稿数据均安全保留，可尝试重试或刷新页面。",
  "error.moduleLoadFallback": "界面模块加载失败，请重试或刷新页面。",
  "error.retryLoad": "重试加载",
  "error.refreshPage": "刷新页面",
  "error.retryMarkdown": "重试渲染 Markdown",

  // API & transport errors
  "api.codexMessageUnsupported":
    "当前窗口不支持发送到对话，请使用“打开 Codex 会话”。",
  "api.codexMessageRejected": "Codex 未接受制作消息，请重试或打开独立会话。",
  "api.codexReferencesUnsupported":
    "当前窗口无法直接添加对话引用，请复制引用后粘贴到 Codex。",
  "api.incompleteWorkbenchHtml": "服务未返回完整的工作台页面，请重试。",
  "api.importFileCount": "每次提交 1 至 12 个文件",
  "api.importEmptyFile": "不能导入空文件",
  "api.importTooLarge": "文件集超过 200 MB",
  "api.requestFailed": "请求失败 {status}",
  "api.requestFailedWithText": "请求失败 {status} {statusText}",
  "api.invalidResponse": "响应格式无效 ({status})",
  "api.docRequestFailed": "文档请求失败 {status}",
  "api.docRequestFailedWithText": "文档请求失败 {status} {statusText}",
  "api.fileTooLarge": "文件超过 200 MB",
  "api.fileRequestFailed": "文件请求失败 {status}",
  "api.fileTransferInvalid": "文件传输无效",
  "api.fileIntegrityFailed": "文件完整性校验失败",
  "api.fileLengthMismatch": "文件传输长度不一致",
  "api.fileChangedDuringTransfer": "源文件在传输期间发生变化，请重新获取",
  "api.fileTransferFailed": "文件传输失败",

  // MCP boot shell & reconnect
  "mcp.connecting": "正在连接工作台…",
  "mcp.reconnectTitle": "工作台已升级，需要重新连接",
  "mcp.reconnectDetail":
    "当前插件仍连接旧版服务。请重新连接 Open Game Studio 插件后打开工作台，也可以先使用浏览器中的新版。项目和资源均已保留。",
  "mcp.openNewWorkbench": "打开新版工作台",
  "mcp.openLinkFallback":
    "请打开 {url} 使用新版工作台，或重新连接 Open Game Studio 插件。",

  // Project cover modal & image
  "cover.untitledProject": "未命名项目",
  "cover.unreadable": "封面无法读取",
  "cover.loading": "正在读取封面…",
  "cover.invalidFormat": "请选择 PNG、JPG、WebP 或 GIF 图片",
  "cover.imageTooLarge": "图片超过 200 MB",
  "cover.decodeError": "无法读取这张图片，请选择有效的图片文件",
  "cover.modalTitle": "设置项目封面",
  "cover.modalDescription": "{name} · 从已导入的图片中选择，或上传新的封面。",
  "cover.previewAlt": "项目封面预览",
  "cover.projectImages": "项目图片",
  "cover.uploadImage": "上传图片",
  "cover.uploadAria": "上传封面图片",
  "cover.help":
    "支持 PNG、JPG、WebP、GIF。上传的图片会加入项目资源，保存后作为封面。",
  "cover.loadingImages": "正在读取项目图片…",
  "cover.emptyImages": "还没有可用图片，上传一张作为项目封面。",
  "cover.remove": "移除封面",
  "cover.save": "保存封面",

  // Resource composer & menu
  "resource.menuLabel": "添加资源",
  "resource.section.documents": "文档",
  "resource.section.assets": "资源",
  "resource.section.import": "导入与引用",
  "resource.choice.document.label": "文档",
  "resource.choice.document.detail": "编写 Markdown 制作说明",
  "resource.choice.existingDocument.label": "已有文档",
  "resource.choice.existingDocument.detail": "引用项目内已有文档",
  "resource.choice.text.label": "文本",
  "resource.choice.text.detail": "可复用的提示词与便签",
  "resource.choice.image.label": "图片",
  "resource.choice.image.detail": "根据描述与参考生成图片",
  "resource.choice.video.label": "视频",
  "resource.choice.video.detail": "根据描述与参考生成视频",
  "resource.choice.model.label": "3D 模型",
  "resource.choice.model.detail": "从文字或图片制作模型",
  "resource.choice.animation.label": "3D 动画",
  "resource.choice.animation.detail": "给角色绑定骨架并添加动作",
  "resource.choice.audio.label": "音频",
  "resource.choice.audio.detail": "制作音乐、音效或语音",
  "resource.choice.source.label": "源文件",
  "resource.choice.source.detail": "导入代码或可编辑制作文件",
  "resource.choice.path.label": "引用本地路径",
  "resource.choice.path.detail": "直接选择项目或本地文件路径，项目内零复制",
  "resource.choice.upload.label": "上传",
  "resource.choice.upload.detail": "从本机导入素材",
  "resource.choice.library.label": "从资源库添加",
  "resource.choice.library.detail": "复用项目资源的固定版本",
  "resource.node.defaultHeading": "资源制作",
  "resource.node.loadingTask": "读取任务…",
  "resource.doc.readFailed": "无法读取文档",
  "resource.doc.loading": "正在读取文档…",
  "resource.media.playFailed": "无法播放媒体，请检查文件格式或编码",

  // Resource dialogs
  "dialog.doc.defaultName": "制作说明",
  "dialog.doc.defaultText": "# 制作说明\n\n",
  "dialog.doc.fetchFailed": "文档读取失败",
  "dialog.doc.editTitle": "编辑文档",
  "dialog.doc.createTitle": "新建文档",
  "dialog.doc.nameLabel": "文档名称",
  "dialog.doc.modeEdit": "编辑",
  "dialog.doc.modePreview": "预览",
  "dialog.doc.contentLabel": "文档内容",
  "dialog.doc.versionHint":
    "保存为新版本，当前节点采用新版本；其他画布仍引用原版本。",
  "dialog.doc.save": "保存文档",
  "dialog.library.documentsTitle": "引用已有文档",
  "dialog.library.allTitle": "从资源库添加",
  "dialog.library.searchAria": "搜索资源库",
  "dialog.library.searchPlaceholder": "搜索名称或标签…",
  "dialog.library.kindAria": "资源类型",
  "dialog.library.allKinds": "全部类型",
  "dialog.library.emptySearch": "没有匹配的资源。",
  "dialog.library.emptyDocuments":
    "项目内还没有文档，先新建文档或上传 Markdown 文件。",
  "dialog.library.emptyAssets": "资源库为空，先上传素材或创建资源。",
  "dialog.library.pinnedHint":
    "添加的是固定版本引用，同一资源可在多张画布复用。",
  "dialog.library.revisionCount": "{count} 个版本",
  "dialog.library.versionAria": "{name}版本",
  "dialog.library.addReference": "添加引用",
  "dialog.gen.defaultName": "新{kind}",
  "dialog.gen.title": "制作{kind}",
  "dialog.gen.nameLabel": "资源名称",
  "dialog.gen.promptLabel": "制作描述",
  "dialog.gen.promptPlaceholderAnimation": "描述骨架类型、动作、是否原地播放…",
  "dialog.gen.promptPlaceholderDefault": "描述用途、风格、内容与质量要求…",
  "dialog.gen.aspectRatio": "画幅",
  "dialog.gen.durationSeconds": "时长（秒）",
  "dialog.gen.motions": "动作",
  "dialog.gen.transparentBg": "透明背景",
  "dialog.gen.referencesTitle": "参考素材与文字",
  "dialog.gen.pinnedVersion": "固定版本 {version}",
  "dialog.gen.referencesHint":
    "可先添加参考图、文档或文本，也可以直接根据描述制作。",
  "dialog.gen.animationNeedsModel": "选择一个 3D 模型作为动画输入。",
  "dialog.gen.codexHint":
    "通过本机 Codex 和已配置工具制作。提示词、设置与参考版本会保存；模型服务的登录、费用与可用能力由对应工具检查。",
  "dialog.gen.codexUnavailable": "本机 Codex 暂不可用，可以保存任务后继续。",
  "dialog.gen.saveTask": "保存任务",
  "dialog.gen.start": "开始制作",
  "dialog.gen.pinnedInputs": "固定输入",
  "dialog.gen.textOnlyHint": "根据文字描述制作。",
  "dialog.gen.settingsTitle": "制作参数",
  "dialog.gen.settingAspectRatio": "画幅比例",
  "dialog.gen.settingDuration": "时长",
  "dialog.gen.settingAnimation": "动作内容",
  "dialog.gen.settingTransparent": "透明背景",
  "dialog.gen.settingSize": "分辨率",
  "dialog.gen.settingQuality": "质量",
  "dialog.gen.settingStyle": "风格",
  "dialog.gen.boolOn": "开启",
  "dialog.gen.boolOff": "关闭",
  "dialog.gen.durationValue": "{value} 秒",
  "dialog.gen.failedHint":
    "本次制作未自动完成。如已有外部生成的成品，可在下方直接采用并回填结果；系统不会自动重复提交已发出的远端任务。",
  "dialog.gen.technicalDetails": "技术详情",
  "dialog.gen.taskId": "任务 ID",
  "dialog.gen.localLogDir": "本地记录目录",
  "dialog.gen.adoptLabel": "采用已导入产物",
  "dialog.gen.adoptPlaceholder": "选择固定资源版本…",
  "dialog.gen.adoptButton": "回填任务结果",
  "dialog.gen.stop": "停止本地制作",

  // Codex references & handoff
  "codex.ref.resetError": "无法重置对话引用：{message}",
  "codex.ref.removeError": "移除失败，请重试。",
  "codex.ref.barAria": "当前对话引用",
  "codex.ref.heading": "当前对话引用",
  "codex.ref.clearAll": "清空引用",
  "codex.ref.multiLabel": "{canvas} · {count} 项",
  "codex.ref.removeAria": "移除引用 {label}",
  "codex.ref.updating": "正在更新引用…",
  "codex.ref.ready": "已添加到对话上下文，可以直接描述需求。",
  "codex.ref.retrySync": "请重试同步引用状态。",
  "codex.handoff.title": "添加对话引用",
  "codex.handoff.description":
    "引用所选素材后，可以直接在对话里说你想做什么。引用保留素材版本与关联输入。",
  "codex.handoff.unsupportedEmbedded":
    "当前宿主暂不支持直接添加引用。可复制引用后粘贴到 Codex 对话。",
  "codex.handoff.unsupportedBrowser":
    "浏览器工作台无法直接连接当前对话。请在 Codex 内打开工作台添加引用，或复制引用后粘贴。",
  "codex.handoff.loading": "正在读取所选引用…",
  "codex.handoff.readError": "无法读取引用，请重试。",
  "codex.handoff.reload": "重新读取",
  "codex.handoff.addError": "添加引用失败，请重试。",
  "codex.handoff.addedToast": "已添加对话引用，可以直接向 Codex 描述需求",
  "codex.handoff.copiedToast": "已复制引用，粘贴到 Codex 对话即可",
  "codex.handoff.selectedCount": "已选 {count} 项",
  "codex.handoff.upstreamCount": " · 含 {count} 项关联输入",
  "codex.handoff.detailsSummary": "查看引用详情",
  "codex.handoff.charCount": "{count} 字",
  "codex.handoff.detailsAria": "引用详情",
  "codex.handoff.clipboardError":
    "剪贴板访问受限，已选中引用。按 ⌘C 或 Ctrl+C 复制，再粘贴到 Codex。",
  "codex.handoff.statusCopied": "已复制引用，等待粘贴到对话",
  "codex.handoff.statusDirect": "添加后随下一条消息提供给 Codex",
  "codex.handoff.statusCopy": "复制后粘贴即可引用",
  "codex.handoff.copiedButton": "已复制引用",
  "codex.handoff.copyButton": "复制引用",
  "codex.handoff.addButton": "添加引用",

  // Live sync
  "sync.statusAria": "协作同步状态",
  "sync.live": "对话协作 · 自动同步",
  "sync.reconnecting": "协作同步重连中…",
  "sync.reconnectingAria": "协作同步重连中，点击立即重连",
  "sync.reconnectingTitle": "点击立即重连并刷新",
  "sync.reconnectingAction": "协作同步重连中 · 点击重试",
  "sync.connecting": "正在连接协作同步…",

  // Starter templates gallery (Home & Empty Canvas)
  "templates.sectionTitle": "新手模板画廊",
  "templates.sectionSubtitle":
    "一键载入内置示例素材、便签与预连线工作流，无需手动准备目录即可体验完整创作流程。",
  "templates.startFromTemplate": "从模板开始",
  "templates.showGallery": "展开模板",
  "templates.hideGallery": "收起模板",
  "templates.canvasCount": "{count} 个画布",
  "templates.canvasCountSingle": "1 个画布",
  "templates.nodeCount": "{count} 个节点",
  "templates.useOneClick": "一键使用",
  "templates.creating": "正在创建项目…",
  "templates.customizePath": "自定义路径",
  "templates.customizePathAria": "为「{title}」自定义保存路径与引擎",
  "templates.createdToast": "已创建并打开模板项目「{name}」",
  "templates.loadError": "无法加载内置新手模板",
  "templates.createError": "从模板创建项目失败",

  // Template customize modal
  "templateModal.title": "自定义模板项目 · {title}",
  "templateModal.nameLabel": "项目名称",
  "templateModal.rootLabel": "项目目录（可选）",
  "templateModal.rootPlaceholder": "留空则在默认工作区自动生成唯一目录",
  "templateModal.rootHelp":
    "留空将自动分配不冲突的本地文件夹；也可以通过目录选择器指定自己的游戏工程目录。",
  "templateModal.submit": "创建并打开",

  // Empty canvas starter templates
  "canvasEmpty.title": "这是你的创作画布",
  "canvasEmpty.hintLine1": "从资源栏拖入素材，或点击上方「便签」。",
  "canvasEmpty.hintLine2": "选中素材后点击「制作角色」开始生产。",
  "canvasEmpty.templatesHeading": "或一键载入内置画布模板",
  "canvasEmpty.applyButton": "载入此画布",
  "canvasEmpty.applying": "正在载入模板…",
  "canvasEmpty.appliedToast": "已将模板「{title}」载入当前画布",
  "canvasEmpty.applyError": "应用画布模板失败",
};

export const dictionaries: Record<Locale, Record<TranslationKey, string>> = {
  en,
  "zh-CN": zhCN,
};

export const ASSET_CATEGORY_KEYS: Record<AssetCategory, TranslationKey> = {
  角色: "category.character",
  装备: "category.equipment",
  植被: "category.foliage",
  建筑: "category.architecture",
  道具: "category.prop",
  场景: "category.scene",
  界面: "category.ui",
  特效: "category.vfx",
  音效: "category.audio",
  文档: "category.document",
  其他: "category.other",
};

const ENGINE_KEYS: Record<string, TranslationKey> = {
  godot: "engine.godot",
  unity: "engine.unity",
  unreal: "engine.unreal",
  other: "engine.other",
};

const KIND_KEYS: Record<string, TranslationKey> = {
  image: "kind.image",
  model: "kind.model",
  document: "kind.document",
  source: "kind.source",
  audio: "kind.audio",
  video: "kind.video",
};

const STATUS_KEYS: Record<string, TranslationKey> = {
  pending: "status.pending",
  awaiting_agent: "status.awaiting_agent",
  awaiting_manual: "status.awaiting_manual",
  awaiting_review: "status.awaiting_review",
  succeeded: "status.succeeded",
  cancelled: "status.cancelled",
  active: "status.active",
};

const GENERATION_KEYS: Record<GenerationKind, TranslationKey> = {
  image: "generation.image",
  video: "generation.video",
  model: "generation.model",
  animation: "generation.animation",
  audio: "generation.audio",
};

const TASK_KEYS: Record<GenerationTask["status"], TranslationKey> = {
  draft: "task.draft",
  running: "task.running",
  succeeded: "task.succeeded",
  failed: "task.failed",
  interrupted: "task.interrupted",
  cancelled: "task.cancelled",
};

export type TranslationParams = Record<string, string | number>;

export function isSupportedLocale(value: unknown): value is Locale {
  return value === "en" || value === "zh-CN";
}

export function detectBrowserLocale(language?: string | null): Locale {
  const candidate =
    language ??
    (typeof navigator !== "undefined"
      ? navigator.language || navigator.languages?.[0]
      : undefined);
  if (candidate && candidate.toLowerCase().startsWith("zh")) {
    return "zh-CN";
  }
  return "en";
}

export function resolveInitialLocale(): Locale {
  if (typeof window !== "undefined") {
    try {
      const saved = window.localStorage.getItem(LOCALE_STORAGE_KEY);
      if (isSupportedLocale(saved)) return saved;
    } catch {}
  }
  return detectBrowserLocale();
}

let activeLocale: Locale = resolveInitialLocale();

export function getCurrentLocale(): Locale {
  return activeLocale;
}

export function applyLocale(locale: Locale): Locale {
  activeLocale = locale;
  if (typeof document !== "undefined") {
    document.documentElement.lang = locale;
  }
  return locale;
}

export function persistLocale(locale: Locale): void {
  if (typeof window === "undefined") return;
  try {
    window.localStorage.setItem(LOCALE_STORAGE_KEY, locale);
  } catch {}
}

export function formatShortDate(
  iso: string,
  locale: Locale = activeLocale,
): string {
  return new Date(iso).toLocaleDateString(locale, {
    month: "short",
    day: "numeric",
  });
}

export function translate(
  key: TranslationKey,
  params?: TranslationParams,
  locale: Locale = activeLocale,
): string {
  const template = dictionaries[locale][key];
  if (!params) return template;
  return template.replace(/\{(\w+)\}/g, (match, name: string) =>
    Object.prototype.hasOwnProperty.call(params, name)
      ? String(params[name])
      : match,
  );
}

export function getAssetCategoryLabel(
  category: AssetCategory,
  locale: Locale = activeLocale,
): string {
  return translate(ASSET_CATEGORY_KEYS[category], undefined, locale);
}

export function getEngineName(
  engine: string,
  locale: Locale = activeLocale,
): string {
  const key = ENGINE_KEYS[engine];
  return key ? translate(key, undefined, locale) : engine;
}

export function getKindName(
  kind: string,
  locale: Locale = activeLocale,
): string {
  const key = KIND_KEYS[kind];
  return key ? translate(key, undefined, locale) : kind;
}

export function getStatusName(
  status: string,
  locale: Locale = activeLocale,
): string {
  const key = STATUS_KEYS[status];
  return key ? translate(key, undefined, locale) : status;
}

export function getGenerationLabel(
  kind: GenerationKind,
  locale: Locale = activeLocale,
): string {
  return translate(GENERATION_KEYS[kind], undefined, locale);
}

export function getTaskLabel(
  status: GenerationTask["status"],
  locale: Locale = activeLocale,
): string {
  return translate(TASK_KEYS[status], undefined, locale);
}

export interface LocaleContextValue {
  locale: Locale;
  setLocale: (locale: Locale) => void;
  toggleLocale: () => void;
  t: (key: TranslationKey, params?: TranslationParams) => string;
}

const LocaleContext = createContext<LocaleContextValue>({
  locale: activeLocale,
  setLocale: () => {},
  toggleLocale: () => {},
  t: (key, params) => translate(key, params, activeLocale),
});

export function LocaleProvider({
  initialLocale,
  children,
}: {
  initialLocale?: Locale;
  children: ReactNode;
}) {
  const [locale, setLocaleState] = useState<Locale>(() =>
    applyLocale(initialLocale ?? resolveInitialLocale()),
  );

  const setLocale = useCallback((next: Locale) => {
    applyLocale(next);
    persistLocale(next);
    setLocaleState(next);
  }, []);

  const toggleLocale = useCallback(() => {
    setLocaleState((prev) => {
      const next: Locale = prev === "zh-CN" ? "en" : "zh-CN";
      applyLocale(next);
      persistLocale(next);
      return next;
    });
  }, []);

  useEffect(() => {
    applyLocale(locale);
  }, [locale]);

  const value = useMemo<LocaleContextValue>(
    () => ({
      locale,
      setLocale,
      toggleLocale,
      t: (key, params) => translate(key, params, locale),
    }),
    [locale, setLocale, toggleLocale],
  );

  return createElement(LocaleContext.Provider, { value }, children);
}

export function useLocale(): LocaleContextValue {
  return useContext(LocaleContext);
}
