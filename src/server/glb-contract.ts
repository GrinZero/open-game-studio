import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";

export interface GlbContractResult {
  validGlb: boolean;
  sha256?: string;
  hasDeformableSkin: boolean;
  hasAnimationData: boolean;
  meshesCount: number;
  skinsCount: number;
  animationsCount: number;
  reason?: string;
}

const COMPONENT_BYTE_SIZE: Record<number, number> = {
  5120: 1, // BYTE
  5121: 1, // UNSIGNED_BYTE
  5122: 2, // SHORT
  5123: 2, // UNSIGNED_SHORT
  5125: 4, // UNSIGNED_INT
  5126: 4, // FLOAT
};

const TYPE_COMPONENTS: Record<string, number> = {
  SCALAR: 1,
  VEC2: 2,
  VEC3: 3,
  VEC4: 4,
  MAT2: 4,
  MAT3: 9,
  MAT4: 16,
};

function checkAccessorInBin(
  gltf: Record<string, unknown>,
  accessorIdx: unknown,
  binByteLength: number,
  expectedTypes?: string[],
): { ok: boolean; count: number; reason?: string } {
  if (
    typeof accessorIdx !== "number" ||
    !Number.isInteger(accessorIdx) ||
    accessorIdx < 0
  ) {
    return { ok: false, count: 0, reason: "accessor index invalid" };
  }
  const accessors = Array.isArray(gltf.accessors) ? gltf.accessors : [];
  const bufferViews = Array.isArray(gltf.bufferViews) ? gltf.bufferViews : [];
  const acc = accessors[accessorIdx] as Record<string, unknown> | undefined;
  if (!acc || typeof acc !== "object") {
    return { ok: false, count: 0, reason: `accessor ${accessorIdx} missing` };
  }
  const count = typeof acc.count === "number" ? acc.count : 0;
  if (!Number.isInteger(count) || count <= 0) {
    return {
      ok: false,
      count: 0,
      reason: `accessor ${accessorIdx} count <= 0`,
    };
  }
  const type = typeof acc.type === "string" ? acc.type : "";
  if (expectedTypes && !expectedTypes.includes(type)) {
    return {
      ok: false,
      count,
      reason: `accessor ${accessorIdx} type=${type} unexpected`,
    };
  }
  const compSize = COMPONENT_BYTE_SIZE[Number(acc.componentType)] || 0;
  const nComp = TYPE_COMPONENTS[type] || 0;
  if (!compSize || !nComp) {
    return {
      ok: false,
      count,
      reason: `accessor ${accessorIdx} invalid componentType/type`,
    };
  }
  const bvIdx = acc.bufferView;
  if (typeof bvIdx !== "number" || !Number.isInteger(bvIdx) || bvIdx < 0) {
    return {
      ok: false,
      count,
      reason: `accessor ${accessorIdx} missing bufferView`,
    };
  }
  const bv = bufferViews[bvIdx] as Record<string, unknown> | undefined;
  if (!bv || typeof bv !== "object") {
    return { ok: false, count, reason: `bufferView ${bvIdx} missing` };
  }
  const bvOffset = typeof bv.byteOffset === "number" ? bv.byteOffset : 0;
  const bvLength = typeof bv.byteLength === "number" ? bv.byteLength : 0;
  const accOffset = typeof acc.byteOffset === "number" ? acc.byteOffset : 0;
  const stride =
    typeof bv.byteStride === "number" && bv.byteStride > 0
      ? bv.byteStride
      : compSize * nComp;
  const minBytes = accOffset + (count - 1) * stride + compSize * nComp;
  if (bvOffset < 0 || bvLength <= 0 || bvOffset + bvLength > binByteLength) {
    return {
      ok: false,
      count,
      reason: `bufferView ${bvIdx} exceeds BIN chunk (${binByteLength} bytes)`,
    };
  }
  if (minBytes > bvLength) {
    return {
      ok: false,
      count,
      reason: `accessor ${accessorIdx} exceeds bufferView ${bvIdx}`,
    };
  }
  return { ok: true, count };
}

export function inspectGlbDeformableBytes(bytes: Buffer): GlbContractResult {
  const sha256 = createHash("sha256").update(bytes).digest("hex");
  if (bytes.length < 20 || bytes.subarray(0, 4).toString("ascii") !== "glTF") {
    return {
      validGlb: false,
      sha256,
      hasDeformableSkin: false,
      hasAnimationData: false,
      meshesCount: 0,
      skinsCount: 0,
      animationsCount: 0,
      reason: "invalid glTF magic or truncated header",
    };
  }
  const version = bytes.readUInt32LE(4);
  const totalLen = bytes.readUInt32LE(8);
  if (version !== 2 || totalLen > bytes.length || totalLen < 20) {
    return {
      validGlb: false,
      sha256,
      hasDeformableSkin: false,
      hasAnimationData: false,
      meshesCount: 0,
      skinsCount: 0,
      animationsCount: 0,
      reason: "invalid glTF version or length",
    };
  }

  let offset = 12;
  let jsonBuf: Buffer | undefined;
  let binLen = 0;
  while (offset + 8 <= totalLen) {
    const chunkLen = bytes.readUInt32LE(offset);
    const chunkType = bytes.readUInt32LE(offset + 4);
    offset += 8;
    if (offset + chunkLen > totalLen) {
      return {
        validGlb: false,
        sha256,
        hasDeformableSkin: false,
        hasAnimationData: false,
        meshesCount: 0,
        skinsCount: 0,
        animationsCount: 0,
        reason: "truncated GLB chunk",
      };
    }
    if (chunkType === 0x4e4f534a && !jsonBuf) {
      jsonBuf = bytes.subarray(offset, offset + chunkLen);
    } else if (chunkType === 0x004e4942) {
      binLen = chunkLen;
    }
    offset += chunkLen;
  }

  if (!jsonBuf) {
    return {
      validGlb: false,
      sha256,
      hasDeformableSkin: false,
      hasAnimationData: false,
      meshesCount: 0,
      skinsCount: 0,
      animationsCount: 0,
      reason: "missing JSON chunk",
    };
  }

  let gltf: Record<string, unknown>;
  try {
    gltf = JSON.parse(jsonBuf.toString("utf8")) as Record<string, unknown>;
  } catch {
    return {
      validGlb: false,
      sha256,
      hasDeformableSkin: false,
      hasAnimationData: false,
      meshesCount: 0,
      skinsCount: 0,
      animationsCount: 0,
      reason: "invalid JSON chunk",
    };
  }

  const nodes = Array.isArray(gltf.nodes)
    ? (gltf.nodes as Array<Record<string, unknown>>)
    : [];
  const meshes = Array.isArray(gltf.meshes)
    ? (gltf.meshes as Array<Record<string, unknown>>)
    : [];
  const skins = Array.isArray(gltf.skins)
    ? (gltf.skins as Array<Record<string, unknown>>)
    : [];
  const animations = Array.isArray(gltf.animations)
    ? (gltf.animations as Array<Record<string, unknown>>)
    : [];

  let hasDeformableSkin = false;
  let skinReason =
    "缺少同时绑定 mesh 与 skin 且含非空 POSITION/JOINTS_0/WEIGHTS_0 访问器的节点";
  for (const node of nodes) {
    if (typeof node?.mesh !== "number" || typeof node?.skin !== "number")
      continue;
    const mesh = meshes[node.mesh];
    const skin = skins[node.skin];
    if (!mesh || !skin) continue;
    const joints = Array.isArray(skin.joints) ? skin.joints : [];
    if (
      joints.length === 0 ||
      !joints.every(
        (j) =>
          typeof j === "number" &&
          Number.isInteger(j) &&
          j >= 0 &&
          j < nodes.length,
      )
    ) {
      skinReason = "skin.joints 为空或包含非法节点索引";
      continue;
    }
    const primitives = Array.isArray(mesh.primitives)
      ? (mesh.primitives as Array<Record<string, unknown>>)
      : [];
    let validPrim = false;
    for (const prim of primitives) {
      const attrs = prim?.attributes as Record<string, unknown> | undefined;
      if (!attrs || typeof attrs !== "object") continue;
      const pos = checkAccessorInBin(gltf, attrs.POSITION, binLen, ["VEC3"]);
      const j0 = checkAccessorInBin(gltf, attrs.JOINTS_0, binLen, ["VEC4"]);
      const w0 = checkAccessorInBin(gltf, attrs.WEIGHTS_0, binLen, ["VEC4"]);
      if (
        pos.ok &&
        j0.ok &&
        w0.ok &&
        pos.count === j0.count &&
        pos.count === w0.count
      ) {
        validPrim = true;
        break;
      }
      skinReason = `primitive 访问器无效: pos=${pos.reason || pos.count}, j0=${j0.reason || j0.count}, w0=${w0.reason || w0.count}`;
    }
    if (validPrim) {
      hasDeformableSkin = true;
      break;
    }
  }

  let hasAnimationData = false;
  let animReason = "animations 缺少非空 channels/samplers 或有效关键帧访问器";
  for (const anim of animations) {
    const channels = Array.isArray(anim?.channels)
      ? (anim.channels as Array<Record<string, unknown>>)
      : [];
    const samplers = Array.isArray(anim?.samplers)
      ? (anim.samplers as Array<Record<string, unknown>>)
      : [];
    if (channels.length === 0 || samplers.length === 0) continue;
    let okChannel = false;
    for (const ch of channels) {
      const sIdx = ch?.sampler;
      if (
        typeof sIdx !== "number" ||
        !Number.isInteger(sIdx) ||
        sIdx < 0 ||
        sIdx >= samplers.length
      ) {
        continue;
      }
      const smp = samplers[sIdx];
      const inp = checkAccessorInBin(gltf, smp?.input, binLen, ["SCALAR"]);
      const out = checkAccessorInBin(gltf, smp?.output, binLen);
      if (inp.ok && out.ok && inp.count === out.count) {
        okChannel = true;
        break;
      }
      animReason = `animation sampler ${sIdx} 无效: input=${inp.reason || inp.count}, output=${out.reason || out.count}`;
    }
    if (okChannel) {
      hasAnimationData = true;
      break;
    }
  }

  return {
    validGlb: true,
    sha256,
    hasDeformableSkin,
    hasAnimationData,
    meshesCount: meshes.length,
    skinsCount: skins.length,
    animationsCount: animations.length,
    reason:
      hasDeformableSkin && hasAnimationData
        ? undefined
        : !hasDeformableSkin
          ? skinReason
          : animReason,
  };
}

export function selectSingleGlbFileFromRevision(
  files: Array<{ name?: string; relativePath?: string }>,
  label = "revision",
): { index: number; error?: string } {
  const glbIndices: number[] = [];
  for (let i = 0; i < files.length; i++) {
    const nm = (files[i]?.name || files[i]?.relativePath || "").toLowerCase();
    if (nm.endsWith(".glb")) glbIndices.push(i);
  }
  if (glbIndices.length === 0) {
    return { index: -1, error: `${label} 缺少 .glb 文件` };
  }
  if (glbIndices.length > 1) {
    const names = glbIndices
      .map((idx) => files[idx]?.name || `#${idx}`)
      .join(", ");
    return {
      index: -1,
      error: `${label} 包含多份 .glb 文件（${names}）；单次审计与正式导出要求恰好 1 份 .glb，禁止夹带未审文件`,
    };
  }
  return { index: glbIndices[0] };
}

export function inspectGlbDeformableFile(filePath: string): GlbContractResult {
  try {
    return inspectGlbDeformableBytes(readFileSync(filePath));
  } catch (e) {
    return {
      validGlb: false,
      hasDeformableSkin: false,
      hasAnimationData: false,
      meshesCount: 0,
      skinsCount: 0,
      animationsCount: 0,
      reason: e instanceof Error ? e.message : String(e),
    };
  }
}
