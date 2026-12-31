import type {
  ControlledSkillsManifest,
  MirrorSkillResult,
} from "./sync-skill-mirror.mjs";

export interface StageAndInstallRuntimeOptions {
  repo?: string;
  base?: string;
  runtime?: string;
  plugin?: string;
  skipNodeModules?: boolean;
  knownLegacyBaselines?: Record<
    string,
    Array<Record<string, string> | { files: Record<string, string> }>
  >;
  beforeSwap?: () => void;
}

export interface StageAndInstallRuntimeResult {
  controlledSkillsManifest: ControlledSkillsManifest;
  pluginSkillsReport: Array<MirrorSkillResult & { skill: string }>;
  runtimeSkillsReport: Array<MirrorSkillResult & { skill: string }>;
  installSkillsReport: {
    installedAt: string;
    skillsManifestDigest: string;
    targets: Record<string, Array<MirrorSkillResult & { skill: string }>>;
    unresolvedConflicts: Array<{
      target: string;
      skill: string;
      conflicts: string[];
    }>;
  };
}

export function stageAndInstallRuntime(
  options?: StageAndInstallRuntimeOptions,
): StageAndInstallRuntimeResult;
