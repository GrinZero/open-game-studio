import type { ControlledSkillsManifest } from "./sync-skill-mirror.mjs";

export const SKILLS_MANIFEST_RELATIVE_PATH: string;
export const SKILL_MARKER_FILE: string;

export function collectSkillFiles(
  skillDir: string,
  prefix?: string,
  out?: Record<string, string>,
): Record<string, string>;

export function computeFilesDigest(filesMap: Record<string, string>): string;

export function exportPackageSkills(
  repo?: string,
  options?: { writeManifest?: boolean },
): Array<{ name: string; source: string; contentDigest: string }>;

export function buildControlledSkillsManifest(
  repo?: string,
): ControlledSkillsManifest;

export function writeControlledSkillsManifest(
  repo?: string,
  outputPath?: string,
): ControlledSkillsManifest;
