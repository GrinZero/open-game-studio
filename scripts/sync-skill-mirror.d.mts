export const SKILL_MARKER_FILE: string;

export type SkillSyncStatus =
  | "added"
  | "updated"
  | "unchanged"
  | "conflict_preserved"
  | "skipped_missing";

export interface ControlledSkillManifestEntry {
  name: string;
  kind: "root" | "package";
  source: string;
  relativePath: string;
  fileCount: number;
  contentDigest: string;
  files: Record<string, string>;
}

export interface ControlledSkillsManifest {
  schemaVersion: number;
  managedBy: string;
  skillCount: number;
  rootSkillCount: number;
  packageSkillCount: number;
  digest: string;
  skills: Record<string, ControlledSkillManifestEntry>;
}

export interface MirrorSkillOptions {
  allowedRoot?: string;
  skillName?: string;
  sourceId?: string;
  force?: boolean;
  allowLegacyAdoption?: boolean;
  requireExplicitMarker?: boolean;
  knownBaselines?: Array<
    Record<string, string> | { files: Record<string, string> }
  >;
  onConflict?: "throw" | "preserve";
}

export interface SkillDirSyncPlan {
  skill: string;
  srcAbs: string;
  dstAbs: string;
  allowedBase: string;
  source: string;
  status: SkillSyncStatus;
  existedBefore: boolean;
  adoptedLegacy: boolean;
  contentDigest: string | null;
  conflicts: string[];
  filesToWrite: Array<{
    rel: string;
    srcPath: string;
    dstPath: string;
    existedBefore: boolean;
    sha256: string;
  }>;
  unchangedFiles: string[];
  filesToRemove: Array<{ rel: string; dstPath: string }>;
  skippedUserFiles: string[];
  markerWrite: {
    dstPath: string;
    existedBefore: boolean;
    content: string;
  } | null;
  driftDetected: boolean;
}

export interface SkillMutationTracker {
  beforeMutateFile?: (targetPath: string, allowedBase: string) => void;
  onMkdir?: (dirPath: string, allowedBase: string) => void;
}

export interface MirrorSkillResult {
  source: string;
  status: SkillSyncStatus;
  writtenFiles: string[];
  unchangedFiles: string[];
  removedFiles: string[];
  skippedUserFiles: string[];
  conflicts: string[];
  contentDigest: string | null;
  adoptedLegacy: boolean;
  markerWritten: boolean;
  driftDetected: boolean;
}

export function computeSkillDigest(filesMap: Record<string, string>): string;

export function collectFilesRecursive(
  rootDir: string,
  prefix?: string,
  out?: Record<string, string>,
): Record<string, string>;

export function readMarker(dstDir: string): Record<string, unknown> | null;

export function planSkillDirSync(
  srcDir: string,
  dstDir: string,
  options?: MirrorSkillOptions,
): SkillDirSyncPlan;

export function applySkillDirPlan(
  plan: SkillDirSyncPlan,
  tracker?: SkillMutationTracker | null,
): MirrorSkillResult;

export function mirrorSkillDir(
  srcDir: string,
  dstDir: string,
  options?: MirrorSkillOptions,
): MirrorSkillResult;

export interface SkillDriftEntry {
  skill: string;
  source: string;
  status: "missing" | "drifted" | "in_sync";
  markerPresent?: boolean;
  sourceMismatch?: boolean;
  expectedDigest: string;
  actualDigest: string | null;
  driftedFiles: string[];
}

export interface SkillsDriftReport {
  skillCount: number;
  driftedCount: number;
  inSync: boolean;
  skills: SkillDriftEntry[];
}

export function detectSkillsDrift(
  manifest: ControlledSkillsManifest,
  dstSkillsRoot: string,
  options?: { requireMarkers?: boolean },
): SkillsDriftReport;

export interface SyncSkillsRootOptions {
  allowedRoot?: string;
  onlyExisting?: boolean;
  skipUnmanaged?: boolean;
  requireExplicitMarker?: boolean;
  allowLegacyAdoption?: boolean;
  manifest?: ControlledSkillsManifest;
  knownLegacyBaselines?: Record<
    string,
    Array<Record<string, string> | { files: Record<string, string> }>
  >;
  onConflict?: "throw" | "preserve";
  reportAll?: boolean;
  force?: boolean;
}

export function planSkillsRootSync(
  srcSkillsRoot: string,
  dstSkillsRoot: string,
  options?: SyncSkillsRootOptions,
): SkillDirSyncPlan[];

export function syncSkillsRoot(
  srcSkillsRoot: string,
  dstSkillsRoot: string,
  options?: SyncSkillsRootOptions,
): Array<MirrorSkillResult & { skill: string }>;
