import type { ReleaseManifest } from "./release-manifest.mjs";

export interface VerifyDistributionOptions {
  repo?: string;
  expectedSkillCount?: number | null;
  expectedRootSkillCount?: number | null;
  expectedPackageSkillCount?: number | null;
}

export interface VerifyDistributionResult {
  ok: true;
  marker: string;
  releaseIdentity: string;
  skillCount: number;
  monsterReleaseId: string | null;
  manifest: ReleaseManifest;
}

export function verifyDistribution(
  options?: VerifyDistributionOptions,
): VerifyDistributionResult;
