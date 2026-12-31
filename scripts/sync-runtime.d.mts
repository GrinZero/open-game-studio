import type {
  ControlledSkillsManifest,
  MirrorSkillResult,
  SkillsDriftReport,
} from "./sync-skill-mirror.mjs";

export const RUNTIME_MANIFEST_FILE: string;
export const RUNTIME_DEPS_STATE_FILE: string;
export const RUNTIME_UPDATE_FILE: string;

export interface ManagedRuntimeManifest {
  schemaVersion: number;
  entries: string[];
  fileCount: number;
  digest: string;
  files: Record<string, string>;
}

export interface DependencyFingerprint {
  schemaVersion: number;
  lockfileSha256: string | null;
  installedManifestSha256: string | null;
  platform: string;
  arch: string;
  nodeVersion: string;
}

export interface RuntimeDriftReport {
  expectedBuild: string | null;
  installedBuild: string | null;
  sameVersionMarker: boolean;
  sameVersionContentDrift: boolean;
  hasContentDrift: boolean;
  driftedRuntimeFiles: string[];
  missingRuntimeFiles: string[];
  runtimeSkillsDrift: SkillsDriftReport;
}

export interface SyncRuntimeOptions {
  repo?: string;
  base?: string;
  runtime?: string;
  primaryPlugin?: string;
  pluginDirs?: string[];
  globalAgentSkills?: string | null;
  skipDependencySync?: boolean;
  knownLegacyBaselines?: Record<
    string,
    Array<Record<string, string> | { files: Record<string, string> }>
  >;
  quiet?: boolean;
  _testFailAt?:
    | "after_runtime_partial_write"
    | "after_plugin_skills"
    | "before_commit";
}

export interface SyncRuntimeResult {
  schemaVersion: number;
  build: string;
  releaseIdentity: string | null;
  sourceDigest: string | null;
  runtimeManifestDigest: string;
  skillsManifestDigest: string;
  runtime: string;
  backup: string;
  transactionId: string;
  transactionLog: string;
  depsSynced: boolean;
  depsSkipReason: string | null;
  runtimeFiles: {
    written: number;
    unchanged: number;
    removed: number;
  };
  preSyncDrift: {
    sameVersionContentDrift: boolean;
    hasContentDrift: boolean;
    driftedRuntimeFiles: string[];
    missingRuntimeFiles: string[];
    driftedSkillCount: number;
  };
  skills: Record<string, Array<MirrorSkillResult & { skill: string }>>;
  syncedAt: string;
}

export function getManagedRuntimeEntries(repo: string): string[];
export function collectManagedRuntimeManifest(
  repo: string,
): ManagedRuntimeManifest;
export function computeDependencyFingerprint(repo: string): DependencyFingerprint;
export function canSkipDependencySync(
  repo: string,
  runtime: string,
): { skip: boolean; reason: string; expected: DependencyFingerprint };
export function detectRuntimeDrift(
  repo: string,
  runtime: string,
  skillsManifest?: ControlledSkillsManifest | null,
): RuntimeDriftReport;
export function syncRuntime(options?: SyncRuntimeOptions): SyncRuntimeResult;
