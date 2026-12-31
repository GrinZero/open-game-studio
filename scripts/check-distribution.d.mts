import type { ReleaseManifest } from "./release-manifest.mjs";

export interface VerifyDistributionOptions {
  repo?: string;
  expectedSkillCount?: number | null;
  expectedRootSkillCount?: number | null;
  expectedPackageSkillCount?: number | null;
  expectedRootSkillNames?: readonly string[] | null;
  expectedPackageSkills?: Readonly<Record<string, string>> | null;
  checkMonsterArchives?: boolean;
  monsterArchivePath?: string;
}

export interface VerifyDistributionResult {
  ok: true;
  marker: string;
  releaseIdentity: string;
  skillCount: number;
  monsterReleaseId: string | null;
  verifiedMonsterArchives: Array<{
    archive: string;
    releaseId: string;
    sourceDigest: string;
    fileCount: number;
    notebookVerified: boolean;
  }>;
  manifest: ReleaseManifest;
}

export function verifyDistribution(
  options?: VerifyDistributionOptions,
): VerifyDistributionResult;
