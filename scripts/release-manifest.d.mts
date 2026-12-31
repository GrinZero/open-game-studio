export const RELEASE_MANIFEST_RELATIVE_PATH: string;

export interface MonsterIdentity {
  packageVersion: string;
  protocolVersion: number;
  orientationContract: string;
  protocolDigest: string;
  blenderRuntimeDigest: string | null;
  notebookPath: string;
  notebookDigest: string;
  sourceDigest: string;
  sourceShortHash: string;
  releaseId: string;
  fileCount: number;
  archiveBinding: {
    expectedArchiveName: string;
    expectedNotebookName: string;
  };
}

export interface ReleaseManifest {
  schemaVersion: number;
  packageName: string;
  packageVersion: string;
  studioVersionMarker: string;
  studioBuildTimestamp: string | null;
  studioBuiltAt: string | null;
  studioBuild: string | null;
  git: {
    commit: string | null;
    shortCommit: string | null;
    dirty: boolean | null;
  };
  source: {
    contentDigest: string;
    shortDigest: string;
    releaseIdentity: string;
    fileCount: number;
    inputs: {
      srcDigest: string;
      scriptsDigest: string;
      assetsDigest: string;
      samplesDigest: string;
      skillsDigest: string;
      configDigest: string;
      monsterDigest: string | null;
      monsterEvalsDigest: string | null;
    };
  };
  artifacts: {
    http: {
      indexHtml: { path: string; sha256: string; bytes: number };
      referencedScripts: Array<{
        src: string;
        path: string;
        sha256: string;
        bytes: number;
        containsVersionMarker: boolean;
      }>;
      referencedStyles: Array<{
        href: string;
        path: string;
        sha256: string;
        bytes: number;
      }>;
      bundleDigest: string;
      fileCount: number;
      assets: Record<string, string>;
    };
    mcp: {
      indexHtml: {
        path: string;
        sha256: string;
        bytes: number;
        containsVersionMarker: boolean;
      };
    };
  };
  skills: {
    manifestPath: string;
    manifestSha256: string;
    skillCount: number;
    rootSkillCount: number;
    packageSkillCount: number;
    digest: string;
    names: string[];
  };
  monster: MonsterIdentity | null;
  manifestDigest: string;
}

export function sha256Bytes(buf: Buffer | Uint8Array | string): string;
export function sha256File(filePath: string): string;
export function hashMapCanonical(fileHashes: Record<string, string>): string;
export function readTarGzEntries(archivePath: string): Record<string, Buffer>;
export function verifyMonsterArchive(
  archivePath: string,
  expectedMonster?: MonsterIdentity | null,
  options?: { notebookPath?: string },
): {
  archive: string;
  releaseId: string;
  sourceDigest: string;
  fileCount: number;
  notebookVerified: boolean;
};
export function computeMonsterIdentity(repo?: string): MonsterIdentity | null;
export function computeRootSourceDigest(
  repo?: string,
  monsterIdentity?: MonsterIdentity | null,
): ReleaseManifest["source"];
export function parseVersionTs(repo?: string): {
  studioVersion: string | null;
  studioBuildTimestamp: string | null;
  studioVersionMarker: string;
  studioBuiltAt: string | null;
};
export function parseStudioBuild(repo?: string): string | null;
export function extractHtmlScriptSrcs(html: string): string[];
export function extractHtmlStylesheetHrefs(html: string): string[];
export function collectLiveHttpAssetsMap(repo?: string): Record<string, string>;
export function computeManifestSelfDigest(
  manifestWithoutDigest: Record<string, unknown>,
): string;
export function buildReleaseManifest(repo?: string): ReleaseManifest;
export function writeReleaseManifest(
  repo?: string,
  outputPath?: string,
): ReleaseManifest;

export interface SurfaceObservations {
  http?: {
    indexHtmlSha256?: string;
    versionMarker?: string;
    scripts?: Array<{
      src?: string;
      path?: string;
      sha256: string;
      containsVersionMarker: boolean;
    }>;
    styles?: Array<{
      href?: string;
      path?: string;
      sha256: string;
    }>;
    assets?: Array<{
      rel: string;
      sha256: string;
    }>;
  };
  mcp?: {
    sha256?: string;
    versionMarker?: string;
    containsVersionMarker?: boolean;
  };
  mainWindow?: {
    verified: boolean;
    versionMarker?: string | null;
  };
  chatSidebar?: {
    versionMarker?: string | null;
  };
  verificationPage?: {
    versionMarker?: string | null;
  };
}

export function verifyReleaseSurfaces(
  manifest: ReleaseManifest,
  observations: SurfaceObservations,
  options?: {
    requireHttp?: boolean;
    requireMcp?: boolean;
    requireMainWindow?: boolean;
  },
): {
  ok: boolean;
  expectedMarker: string;
  errors: string[];
  surfaces: Record<string, unknown>;
};
