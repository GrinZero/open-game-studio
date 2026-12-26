export const SKILL_MARKER_FILE: string;

export interface MirrorSkillOptions {
  allowedRoot?: string;
  sourceId?: string;
  force?: boolean;
}

export interface MirrorSkillResult {
  source: string;
  writtenFiles: string[];
  removedFiles: string[];
  skippedUserFiles: string[];
}

export function mirrorSkillDir(
  srcDir: string,
  dstDir: string,
  options?: MirrorSkillOptions,
): MirrorSkillResult;

export interface SyncSkillsRootOptions {
  allowedRoot?: string;
  onlyExisting?: boolean;
  skipUnmanaged?: boolean;
}

export function syncSkillsRoot(
  srcSkillsRoot: string,
  dstSkillsRoot: string,
  options?: SyncSkillsRootOptions,
): Array<MirrorSkillResult & { skill: string }>;
