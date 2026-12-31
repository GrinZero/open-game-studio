import { writeReleaseManifest } from "./release-manifest.mjs";

const manifest = writeReleaseManifest();
console.log(
  `Release manifest: ${manifest.source.releaseIdentity} (${manifest.studioVersionMarker}, skills=${manifest.skills.skillCount}, monster=${manifest.monster?.releaseId || "none"})`,
);
