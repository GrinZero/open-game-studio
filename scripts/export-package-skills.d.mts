import type { ControlledSkillsManifest } from "./sync-skill-mirror.mjs";

export const SKILLS_MANIFEST_RELATIVE_PATH: string;
export const SKILL_MARKER_FILE: string;
export const EXPECTED_ROOT_SKILLS: readonly string[];
export const EXPECTED_PACKAGE_SKILLS: Readonly<Record<string, string>>;

export function loadBuiltInLegacySkillBaselines(): Record<
  string,
  Array<{
    commit: string;
    contentDigest: string;
    files: Record<string, string>;
  }>
>;

export function collectSkillFiles(
  skillDir: string,
  prefix?: string,
  out?: Record<string, string>,
): Record<string, string>;

export function computeFilesDigest(filesMap: Record<string, string>): string;

export function exportPackageSkills(
  repo?: string,
  options?: { writeManifest?: boolean },
): Array<{
  name: string;
  source: string;
  contentDigest: string;
  unchanged: boolean;
}>;

export function buildControlledSkillsManifest(
  repo?: string,
): ControlledSkillsManifest;

export function writeControlledSkillsManifest(
  repo?: string,
  outputPath?: string,
): ControlledSkillsManifest;
