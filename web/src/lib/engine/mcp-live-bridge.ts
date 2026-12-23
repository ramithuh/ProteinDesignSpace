// Loopback Live Bridge connecting an open denovo.run browser tab to a local `denovo-mcp`
// stdio server (`?live=http://127.0.0.1:<port>#tok=<token>`).
//
// Security invariants:
// - Strictly opt-in: activates ONLY when `?live=` points to a loopback origin (`127.0.0.1` or `localhost`)
//   AND a non-empty `#tok=` pairing token is provided in the URL fragment (or persisted in `sessionStorage`
//   from a prior pairing in the same tab).
// - Never connects to remote hosts; never sends raw PDB/mmCIF coordinate dumps or full Float32Arrays in MCP summaries.
// - Never bypasses the `code-transform` ScriptReviewPanel trust gate or remote-MSA / GPU consent modals.

import { canonicalJsonStringify, fnv1a } from '$lib/kernel/hash-utils';
import { autoLayoutGraph, defaultParamsForAdapter, validateGraph } from './graph-utils';
import { ADAPTER_REGISTRY } from './registry';
import { computeInvalidatedNodeIds } from './scheduler';
import type {
  CanonicalArtifact,
  DesignabilityMetrics,
  FoldedCandidate,
  FoldedStructure,
  FoldIpsae2Summary,
  MutationMatrixArtifact,
  NodeProgressEvent,
  PropertyTableArtifact,
  SmallMoleculeArtifact,
  ResidueTrackArtifact,
  SequenceEmbeddingArtifact,
  SequenceSet,
  StructureArtifact,
  WorkflowEdge,
  WorkflowGraph,
  WorkflowNode,
} from './types';

export const MCP_BRIDGE_VERSION = 2;
export const MCP_LIVE_STORAGE_KEY = 'denovo-mcp-live-pairing-v1';
export const DEFAULT_MCP_MAX_BYTES = 6000;
export const HARD_MCP_MAX_BYTES = 16000;

export interface McpLiveBridgeConfig {
  bridgeOrigin: string;
  token: string;
}

export type McpBridgeStatus =
  | 'connecting'
  | 'connected'
  | 'disconnected'
  | 'blocked'
  | 'superseded';

export interface McpTruncatedInfo {
  omitted: number;
  next: string;
}

export interface McpPatchNodeRequest {
  op?: 'patch' | 'add_node' | 'remove_node' | 'add_edge' | 'remove_edge';
  nodeId?: string;
  params?: Record<string, unknown>;
  label?: string;
  adapterId?: string;
  edge?: { fromNode: string; fromPort: string; toNode: string; toPort: string };
  expectedGraphRev?: string;
  rerun?: 'none' | 'node' | 'downstream';
  waitSeconds?: number;
}

export interface McpInspectOutputRequest {
  nodeId: string;
  port?: string;
  detail?:
    | 'summary'
    | 'full'
    | 'slice'
    | 'peaks'
    | 'top'
    | 'chains'
    | 'confidence'
    | 'interface'
    | 'spans';
  index?: number;
  columns?: string[];
  category?: string;
  rowOffset?: number;
  rowLimit?: number;
  topK?: number;
  direction?: 'favorable' | 'unfavorable' | 'both';
  mutations?: string[];
  residueRange?: [number, number];
  threshold?: number;
  maxBytes?: number;
}

export interface McpFocusViewRequest {
  nodeId?: string;
  port?: string;
  direction?: 'in' | 'out';
  panel?: 'inspector' | 'peek' | 'auto';
  fit?: boolean;
}

export interface McpSaveSnapshotRequest {
  mode?: 'cloud' | 'recipe';
  ttlDays?: 7 | 30 | 90;
  includeKey?: boolean;
}

export interface McpProgressUpdate {
  runId?: string;
  nodeId: string;
  status: string;
  progress?: number;
  detail?: string;
  completedNodes?: number;
  totalNodes?: number;
}

export type McpBridgeCommand =
  | { type: 'set_workflow'; cmdId: string; flow: string; name?: string }
  | {
      type: 'get_workflow';
      cmdId: string;
      nodeId?: string;
      port?: string;
      maxBytes?: number;
    }
  | {
      type: 'run_workflow';
      cmdId: string;
      runId?: string;
      flow?: string;
      bypassCache?: boolean;
      upToNodeId?: string;
      waitMs?: number;
    }
  | { type: 'cancel_run'; cmdId: string }
  | ({ type: 'patch_node'; cmdId: string; runId?: string; waitMs?: number } & McpPatchNodeRequest)
  | ({ type: 'inspect_output'; cmdId: string } & McpInspectOutputRequest)
  | ({ type: 'focus_view'; cmdId: string } & McpFocusViewRequest)
  | ({ type: 'save_snapshot'; cmdId: string } & McpSaveSnapshotRequest);

export interface McpLiveBridgeCallbacks {
  onStatusChange?: (status: McpBridgeStatus, detail?: string) => void;
  onSetWorkflow: (cmd: { flow: string; name?: string }) => Promise<Record<string, unknown>>;
  onGetWorkflow: (cmd: {
    nodeId?: string;
    port?: string;
    maxBytes?: number;
  }) => Promise<Record<string, unknown>>;
  onRunWorkflow: (cmd: {
    runId?: string;
    flow?: string;
    bypassCache?: boolean;
    upToNodeId?: string;
    waitMs?: number;
  }) => Promise<Record<string, unknown>>;
  onCancelRun: () => Promise<Record<string, unknown>>;
  onPatchNode?: (
    cmd: McpPatchNodeRequest & { runId?: string; waitMs?: number },
  ) => Promise<Record<string, unknown>>;
  onInspectOutput?: (cmd: McpInspectOutputRequest) => Promise<Record<string, unknown>>;
  onFocusView?: (cmd: McpFocusViewRequest) => Promise<Record<string, unknown>>;
  onSaveSnapshot?: (cmd: McpSaveSnapshotRequest) => Promise<Record<string, unknown>>;
}

export interface McpLiveBridgeHandle {
  readonly config: McpLiveBridgeConfig;
  pushState: (state: Record<string, unknown>) => Promise<void>;
  pushProgress: (update: McpProgressUpdate) => Promise<void>;
  disconnect: (opts?: { clearPairing?: boolean }) => void;
}

const LOOPBACK_HOSTS = new Set(['127.0.0.1', 'localhost', '[::1]']);
const RESERVED_KEYS = new Set(['__proto__', 'constructor', 'prototype']);

/**
 * Detect Safari/WebKit mixed-content block (`https://denovo.run` -> `http://127.0.0.1|localhost`).
 * WebKit blocks all HTTP loopback EventSource/fetch from HTTPS origins pre-network.
 */
export function isSafariMixedContentBlocked(
  pageProtocol: string,
  userAgent: string,
  bridgeOrigin: string,
): boolean {
  if (pageProtocol !== 'https:' || !bridgeOrigin.startsWith('http://')) return false;
  const ua = userAgent || '';
  const isSafariEngine =
    /Safari\//i.test(ua) &&
    !/Chrome\/|Chromium\/|Edg\/|OPR\/|Firefox\/|CriOS\/|FxiOS\//i.test(ua);
  return isSafariEngine;
}

export function validateMcpLiveBridgeConfig(
  rawOrigin: string,
  rawToken: string,
): McpLiveBridgeConfig | null {
  const originStr = (rawOrigin || '').trim();
  const token = (rawToken || '').trim();
  if (!originStr || !token) return null;

  let parsed: URL;
  try {
    parsed = new URL(originStr);
  } catch {
    return null;
  }
  if (parsed.protocol !== 'http:') return null;
  if (!LOOPBACK_HOSTS.has(parsed.hostname.toLowerCase())) return null;
  if (parsed.username || parsed.password) return null;
  if (token.length < 12 || token.length > 128 || /[^A-Za-z0-9_-]/.test(token)) {
    return null;
  }
  return {
    bridgeOrigin: parsed.origin,
    token,
  };
}

/**
 * Parse and strictly validate `?live=http://127.0.0.1:<port>` + `#tok=<token>` from location.
 * Rejects any non-loopback origin or missing token.
 */
export function parseMcpLiveBridgeConfig(
  search: string,
  hash: string,
): McpLiveBridgeConfig | null {
  const sp = new URLSearchParams(search.startsWith('?') ? search : `?${search}`);
  const rawLive = sp.get('live')?.trim() ?? '';
  if (!rawLive) return null;

  const cleanHash = hash.replace(/^#/, '').trim();
  let token = '';
  if (cleanHash.startsWith('tok=')) {
    token = cleanHash.slice(4).split('&')[0]?.trim() ?? '';
  } else if (cleanHash.includes('=')) {
    token = new URLSearchParams(cleanHash).get('tok')?.trim() ?? '';
  }
  return validateMcpLiveBridgeConfig(rawLive, token);
}

/**
 * Strip ONLY `live` from the query string and ONLY `tok` from the URL hash fragment,
 * preserving all other search params and hash state (e.g. `#k=...` decryption keys or `#g=...`).
 */
export function stripMcpLiveParamsFromUrl(
  pathname: string,
  search: string,
  hash: string,
): string {
  const cleanSp = new URLSearchParams(search.startsWith('?') ? search.slice(1) : search);
  cleanSp.delete('live');
  const nextSearch = cleanSp.toString() ? `?${cleanSp.toString()}` : '';

  const rawHash = hash.replace(/^#/, '');
  let nextHash = '';
  if (rawHash) {
    if (rawHash.includes('=')) {
      const parts = rawHash.split('&').filter((part) => {
        const eq = part.indexOf('=');
        const key = eq >= 0 ? part.slice(0, eq) : part;
        return key !== 'tok' && part.length > 0;
      });
      nextHash = parts.length > 0 ? `#${parts.join('&')}` : '';
    } else {
      nextHash = `#${rawHash}`;
    }
  }
  return `${pathname}${nextSearch}${nextHash}`;
}

export function saveMcpLiveBridgeConfig(config: McpLiveBridgeConfig): void {
  if (typeof sessionStorage === 'undefined') return;
  const validated = validateMcpLiveBridgeConfig(config.bridgeOrigin, config.token);
  if (!validated) return;
  try {
    sessionStorage.setItem(MCP_LIVE_STORAGE_KEY, JSON.stringify(validated));
  } catch {
    /* ignore quota/private-mode errors */
  }
}

export function loadMcpLiveBridgeConfig(): McpLiveBridgeConfig | null {
  if (typeof sessionStorage === 'undefined') return null;
  try {
    const raw = sessionStorage.getItem(MCP_LIVE_STORAGE_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as Partial<McpLiveBridgeConfig>;
    return validateMcpLiveBridgeConfig(parsed?.bridgeOrigin ?? '', parsed?.token ?? '');
  } catch {
    return null;
  }
}

export function clearMcpLiveBridgeConfig(): void {
  if (typeof sessionStorage === 'undefined') return;
  try {
    sessionStorage.removeItem(MCP_LIVE_STORAGE_KEY);
  } catch {
    /* ignore */
  }
}

/**
 * Deterministic structural revision token for optimistic concurrency (`expectedGraphRev`).
 * Changes whenever any node ID, adapter, label, param, or edge changes.
 */
export function computeGraphRev(graph: WorkflowGraph): string {
  const canonical = canonicalJsonStringify({
    id: graph.id,
    name: graph.name,
    nodes: graph.nodes.map((n) => ({
      id: n.id,
      adapterId: n.adapterId,
      label: n.label,
      params: n.params,
    })),
    edges: graph.edges
      .map((e) => ({
        fromNode: e.fromNode,
        fromPort: e.fromPort,
        toNode: e.toNode,
        toPort: e.toPort,
      }))
      .sort((a, b) =>
        `${a.fromNode}:${a.fromPort}->${a.toNode}:${a.toPort}`.localeCompare(
          `${b.fromNode}:${b.fromPort}->${b.toNode}:${b.toPort}`,
        ),
      ),
  });
  return `rev_${fnv1a(canonical)}${fnv1a(`v2:${canonical}`)}`;
}

function mergePatchParams(
  base: Record<string, unknown>,
  patch: Record<string, unknown>,
): { next: Record<string, unknown>; changed: string[] } {
  const next: Record<string, unknown> = structuredClone(base ?? {});
  const changed: string[] = [];
  for (const [key, val] of Object.entries(patch)) {
    if (RESERVED_KEYS.has(key)) continue;
    if (val === null) {
      if (Object.hasOwn(next, key)) {
        delete next[key];
        changed.push(key);
      }
    } else if (
      typeof val === 'object' &&
      !Array.isArray(val) &&
      typeof next[key] === 'object' &&
      next[key] !== null &&
      !Array.isArray(next[key])
    ) {
      const sub = mergePatchParams(
        next[key] as Record<string, unknown>,
        val as Record<string, unknown>,
      );
      next[key] = sub.next;
      if (sub.changed.length > 0) changed.push(key);
    } else {
      const prevJson = canonicalJsonStringify(next[key]);
      const nextJson = canonicalJsonStringify(val);
      if (prevJson !== nextJson) {
        next[key] = structuredClone(val);
        changed.push(key);
      }
    }
  }
  return { next, changed };
}

export type McpPatchGraphOutcome =
  | {
      ok: true;
      op: string;
      nodeId?: string;
      edge?: WorkflowEdge;
      changed: string[];
      invalidated: string[];
      graphRev: string;
      validation: string[];
      nextGraph: WorkflowGraph;
    }
  | {
      ok: false;
      code: 'REV_CONFLICT' | 'NODE_NOT_FOUND' | 'INVALID_PARAMS';
      error: string;
      graphRev: string;
    };

/**
 * Pure graph patch helper for `denovo_patch_node`.
 * CRITICAL SECURITY INVARIANT: This function ONLY produces a new `WorkflowGraph` data value.
 * It NEVER interacts with `ScriptTrustStore`, so patching a `code-transform` node's `code`
 * always leaves the new script hash untrusted until a human approves it in the browser UI.
 */
export function applyMcpGraphPatch(
  prevGraph: WorkflowGraph,
  req: McpPatchNodeRequest,
): McpPatchGraphOutcome {
  const currentRev = computeGraphRev(prevGraph);
  if (req.expectedGraphRev && req.expectedGraphRev !== currentRev) {
    return {
      ok: false,
      code: 'REV_CONFLICT',
      error: `Graph revision mismatch: expected "${req.expectedGraphRev}", current is "${currentRev}".`,
      graphRev: currentRev,
    };
  }

  const op = req.op ?? 'patch';
  const nextGraph: WorkflowGraph = structuredClone(prevGraph);
  const changed: string[] = [];

  if (op === 'patch') {
    const nodeId = typeof req.nodeId === 'string' ? req.nodeId.trim() : '';
    if (!nodeId) {
      return {
        ok: false,
        code: 'INVALID_PARAMS',
        error: 'Missing required "nodeId" for patch operation.',
        graphRev: currentRev,
      };
    }
    const idx = nextGraph.nodes.findIndex((n) => n.id === nodeId);
    if (idx < 0) {
      return {
        ok: false,
        code: 'NODE_NOT_FOUND',
        error: `Node "${nodeId}" not found in workflow.`,
        graphRev: currentRev,
      };
    }
    const target = nextGraph.nodes[idx];
    if (req.params && typeof req.params === 'object' && !Array.isArray(req.params)) {
      const merged = mergePatchParams(target.params ?? {}, req.params);
      target.params = merged.next;
      changed.push(...merged.changed);
    }
    if (typeof req.label === 'string') {
      const trimmedLabel = req.label.trim().slice(0, 120);
      if (trimmedLabel && trimmedLabel !== target.label) {
        target.label = trimmedLabel;
        changed.push('label');
      }
    }
    const { staleNodeIds } = computeInvalidatedNodeIds(prevGraph, nextGraph);
    return {
      ok: true,
      op,
      nodeId,
      changed,
      invalidated: staleNodeIds,
      graphRev: computeGraphRev(nextGraph),
      validation: validateGraph(nextGraph),
      nextGraph,
    };
  }

  if (op === 'add_node') {
    const adapterId = typeof req.adapterId === 'string' ? req.adapterId.trim() : '';
    const manifest = adapterId && Object.hasOwn(ADAPTER_REGISTRY, adapterId)
      ? ADAPTER_REGISTRY[adapterId]
      : undefined;
    if (!manifest) {
      return {
        ok: false,
        code: 'INVALID_PARAMS',
        error: `Unknown adapterId "${adapterId}" for add_node.`,
        graphRev: currentRev,
      };
    }
    const existingIds = new Set(nextGraph.nodes.map((n) => n.id));
    let nodeId = typeof req.nodeId === 'string' ? req.nodeId.trim() : '';
    if (nodeId) {
      if (RESERVED_KEYS.has(nodeId) || existingIds.has(nodeId)) {
        return {
          ok: false,
          code: 'INVALID_PARAMS',
          error: `Invalid or duplicate nodeId "${nodeId}".`,
          graphRev: currentRev,
        };
      }
    } else {
      let seq = nextGraph.nodes.length + 1;
      const basePrefix = adapterId.replace(/[^a-z0-9]/gi, '').slice(0, 8) || 'node';
      while (existingIds.has(`${basePrefix}_${seq}`)) seq += 1;
      nodeId = `${basePrefix}_${seq}`;
    }
    const defaults = defaultParamsForAdapter(adapterId);
    const merged =
      req.params && typeof req.params === 'object' && !Array.isArray(req.params)
        ? mergePatchParams(defaults, req.params).next
        : defaults;
    const newNode: WorkflowNode = {
      id: nodeId,
      adapterId,
      label:
        typeof req.label === 'string' && req.label.trim()
          ? req.label.trim().slice(0, 120)
          : manifest.shortName || manifest.displayName,
      params: merged,
    };
    nextGraph.nodes.push(newNode);
    const laid = autoLayoutGraph(nextGraph);
    const { staleNodeIds } = computeInvalidatedNodeIds(prevGraph, laid);
    return {
      ok: true,
      op,
      nodeId,
      changed: ['added'],
      invalidated: staleNodeIds,
      graphRev: computeGraphRev(laid),
      validation: validateGraph(laid),
      nextGraph: laid,
    };
  }

  if (op === 'remove_node') {
    const nodeId = typeof req.nodeId === 'string' ? req.nodeId.trim() : '';
    const exists = nextGraph.nodes.some((n) => n.id === nodeId);
    if (!nodeId || !exists) {
      return {
        ok: false,
        code: 'NODE_NOT_FOUND',
        error: `Node "${nodeId}" not found in workflow.`,
        graphRev: currentRev,
      };
    }
    nextGraph.nodes = nextGraph.nodes.filter((n) => n.id !== nodeId);
    nextGraph.edges = nextGraph.edges.filter((e) => e.fromNode !== nodeId && e.toNode !== nodeId);
    const { staleNodeIds } = computeInvalidatedNodeIds(prevGraph, nextGraph);
    return {
      ok: true,
      op,
      nodeId,
      changed: ['removed'],
      invalidated: staleNodeIds,
      graphRev: computeGraphRev(nextGraph),
      validation: validateGraph(nextGraph),
      nextGraph,
    };
  }

  if (op === 'add_edge' || op === 'remove_edge') {
    const edge = req.edge;
    if (
      !edge ||
      typeof edge.fromNode !== 'string' ||
      typeof edge.fromPort !== 'string' ||
      typeof edge.toNode !== 'string' ||
      typeof edge.toPort !== 'string'
    ) {
      return {
        ok: false,
        code: 'INVALID_PARAMS',
        error: `Operation "${op}" requires edge { fromNode, fromPort, toNode, toPort }.`,
        graphRev: currentRev,
      };
    }
    const cleanEdge: WorkflowEdge = {
      fromNode: edge.fromNode.trim(),
      fromPort: edge.fromPort.trim(),
      toNode: edge.toNode.trim(),
      toPort: edge.toPort.trim(),
    };
    const matchEdge = (e: WorkflowEdge) =>
      e.fromNode === cleanEdge.fromNode &&
      e.fromPort === cleanEdge.fromPort &&
      e.toNode === cleanEdge.toNode &&
      e.toPort === cleanEdge.toPort;

    if (op === 'add_edge') {
      if (!nextGraph.edges.some(matchEdge)) {
        nextGraph.edges.push(cleanEdge);
        changed.push('edge_added');
      }
    } else {
      const before = nextGraph.edges.length;
      nextGraph.edges = nextGraph.edges.filter((e) => !matchEdge(e));
      if (nextGraph.edges.length !== before) {
        changed.push('edge_removed');
      }
    }
    const { staleNodeIds } = computeInvalidatedNodeIds(prevGraph, nextGraph);
    return {
      ok: true,
      op,
      edge: cleanEdge,
      changed,
      invalidated: staleNodeIds,
      graphRev: computeGraphRev(nextGraph),
      validation: validateGraph(nextGraph),
      nextGraph,
    };
  }

  return {
    ok: false,
    code: 'INVALID_PARAMS',
    error: `Unsupported patch op "${String(op)}".`,
    graphRev: currentRev,
  };
}

function roundNum(v: unknown, decimals = 3): number | null {
  if (typeof v !== 'number' || !Number.isFinite(v)) return null;
  const f = 10 ** decimals;
  return Math.round(v * f) / f;
}

function clampMaxBytes(raw?: number): number {
  if (typeof raw !== 'number' || !Number.isFinite(raw)) return DEFAULT_MCP_MAX_BYTES;
  return Math.max(512, Math.min(HARD_MCP_MAX_BYTES, Math.floor(raw)));
}

function utf8Bytes(obj: unknown): number {
  const str = JSON.stringify(obj);
  if (typeof TextEncoder !== 'undefined') {
    return new TextEncoder().encode(str).byteLength;
  }
  return str.length;
}

function computeQuantiles(arr: Float32Array | number[]): {
  mean: number;
  p5: number;
  p25: number;
  p50: number;
  p75: number;
  p95: number;
} | null {
  const vals: number[] = [];
  let sum = 0;
  for (let i = 0; i < arr.length; i++) {
    const v = arr[i];
    if (Number.isFinite(v)) {
      vals.push(v);
      sum += v;
    }
  }
  if (vals.length === 0) return null;
  vals.sort((a, b) => a - b);
  const q = (p: number) => {
    const idx = Math.min(vals.length - 1, Math.max(0, Math.floor(p * (vals.length - 1))));
    return roundNum(vals[idx], 2) ?? 0;
  };
  return {
    mean: roundNum(sum / vals.length, 2) ?? 0,
    p5: q(0.05),
    p25: q(0.25),
    p50: q(0.5),
    p75: q(0.75),
    p95: q(0.95),
  };
}

function deriveChainSpans(
  length: number,
  chainLengths?: number[],
  chainIds?: string[],
  chainKinds?: Array<string>,
): Array<{ id: string; start: number; end: number; length: number; kind: string }> {
  const out: Array<{ id: string; start: number; end: number; length: number; kind: string }> = [];
  if (chainLengths && chainLengths.length > 0) {
    let cursor = 0;
    for (let i = 0; i < chainLengths.length; i++) {
      const len = Math.max(0, chainLengths[i] ?? 0);
      const id =
        chainIds && chainIds.length === chainLengths.length
          ? chainIds[i]
          : chainIds && chainIds[cursor]
            ? chainIds[cursor]
            : String.fromCharCode(65 + (i % 26));
      out.push({
        id,
        start: cursor,
        end: cursor + len,
        length: len,
        kind: chainKinds?.[i] ?? 'protein',
      });
      cursor += len;
    }
    return out;
  }
  if (chainIds && chainIds.length === length && length > 0) {
    let start = 0;
    let curId = chainIds[0] || 'A';
    for (let i = 1; i <= length; i++) {
      if (i === length || (chainIds[i] || 'A') !== curId) {
        out.push({
          id: curId,
          start,
          end: i,
          length: i - start,
          kind: 'protein',
        });
        if (i < length) {
          start = i;
          curId = chainIds[i] || 'A';
        }
      }
    }
    return out;
  }
  if (length > 0) {
    out.push({ id: 'A', start: 0, end: length, length, kind: chainKinds?.[0] ?? 'protein' });
  }
  return out;
}

function computeInterfaceContacts(
  caCoords: Float32Array | undefined,
  chains: Array<{ id: string; start: number; end: number; length: number }>,
  cutoffAngstrom = 8.0,
): Array<{ a: string; b: string; contacts: number; topResidues: string[] }> {
  if (!caCoords || caCoords.length < 6 || chains.length < 2) return [];
  const nRes = Math.floor(caCoords.length / 3);
  const cut2 = cutoffAngstrom * cutoffAngstrom;
  const pairs: Array<{ a: string; b: string; contacts: number; topResidues: string[] }> = [];

  for (let ci = 0; ci < chains.length; ci++) {
    for (let cj = ci + 1; cj < chains.length; cj++) {
      const ca = chains[ci];
      const cb = chains[cj];
      const endA = Math.min(ca.end, nRes);
      const endB = Math.min(cb.end, nRes);
      let contacts = 0;
      const hitCounts = new Map<string, number>();

      for (let i = ca.start; i < endA; i++) {
        const ax = caCoords[i * 3];
        const ay = caCoords[i * 3 + 1];
        const az = caCoords[i * 3 + 2];
        for (let j = cb.start; j < endB; j++) {
          const dx = ax - caCoords[j * 3];
          const dy = ay - caCoords[j * 3 + 1];
          const dz = az - caCoords[j * 3 + 2];
          if (dx * dx + dy * dy + dz * dz <= cut2) {
            contacts += 1;
            const keyA = `${ca.id}${i - ca.start + 1}`;
            const keyB = `${cb.id}${j - cb.start + 1}`;
            hitCounts.set(keyA, (hitCounts.get(keyA) ?? 0) + 1);
            hitCounts.set(keyB, (hitCounts.get(keyB) ?? 0) + 1);
          }
        }
      }
      if (contacts > 0) {
        const topResidues = [...hitCounts.entries()]
          .sort((x, y) => y[1] - x[1])
          .slice(0, 10)
          .map(([k]) => k);
        pairs.push({ a: ca.id, b: cb.id, contacts, topResidues });
      }
    }
  }
  return pairs;
}

function computeLowConfidenceSpans(
  plddt: Float32Array,
  chains: Array<{ id: string; start: number; end: number }>,
  cutoff = 70,
  topK = 10,
): Array<{ chain: string; start: number; end: number; length: number; meanPlddt: number }> {
  const spans: Array<{
    chain: string;
    start: number;
    end: number;
    length: number;
    meanPlddt: number;
  }> = [];
  for (const ch of chains) {
    const end = Math.min(ch.end, plddt.length);
    let runStart = -1;
    let sum = 0;
    for (let i = ch.start; i <= end; i++) {
      const below = i < end && Number.isFinite(plddt[i]) && plddt[i] < cutoff;
      if (below) {
        if (runStart < 0) {
          runStart = i;
          sum = 0;
        }
        sum += plddt[i];
      } else if (runStart >= 0) {
        const len = i - runStart;
        spans.push({
          chain: ch.id,
          start: runStart - ch.start + 1,
          end: i - ch.start,
          length: len,
          meanPlddt: roundNum(sum / len, 2) ?? 0,
        });
        runStart = -1;
      }
    }
  }
  spans.sort((a, b) => b.length - a.length || a.meanPlddt - b.meanPlddt);
  return spans.slice(0, topK);
}

function extractTopMutations(
  mm: MutationMatrixArtifact,
  topK: number,
  direction: 'favorable' | 'unfavorable' | 'both' = 'both',
): {
  topFavorable: Array<{ mutation: string; residueId: string; wt: string; mut: string; score: number }>;
  topUnfavorable?: Array<{ mutation: string; residueId: string; wt: string; mut: string; score: number }>;
  totalScored: number;
} {
  const alpha = mm.alphabet || 'ACDEFGHIKLMNPQRSTVWY';
  const stride = alpha.length;
  const L = mm.residues.length;
  const entries: Array<{ mutation: string; residueId: string; wt: string; mut: string; score: number }> = [];

  for (let i = 0; i < L; i++) {
    const wt = mm.residues[i] ?? 'X';
    const resId = mm.residueIds?.[i] ?? String(i + 1);
    for (let j = 0; j < stride; j++) {
      const mut = alpha[j];
      if (mut === wt) continue;
      const val = mm.values[i * stride + j];
      if (typeof val !== 'number' || !Number.isFinite(val)) continue;
      entries.push({
        mutation: `${wt}${resId}${mut}`,
        residueId: resId,
        wt,
        mut,
        score: roundNum(val, 4) ?? val,
      });
    }
  }

  const lowerIsBetter = mm.direction === 'lower-is-better';
  const sortedFav = [...entries].sort((a, b) =>
    lowerIsBetter ? a.score - b.score : b.score - a.score,
  );
  const topFavorable = sortedFav.slice(0, topK);
  const topUnfavorable =
    direction === 'favorable'
      ? undefined
      : [...entries]
          .sort((a, b) => (lowerIsBetter ? b.score - a.score : a.score - b.score))
          .slice(0, topK);

  return {
    topFavorable,
    ...(topUnfavorable ? { topUnfavorable } : {}),
    totalScored: entries.length,
  };
}

function extractResidueTrackPeaksAndSpans(
  t: ResidueTrackArtifact,
  topK: number,
  thresholdOverride?: number,
): {
  peaks: Array<{ index: number; residueId: string; aa: string; value: number }>;
  spans: Array<{
    start: number;
    end: number;
    startResidueId: string;
    endResidueId: string;
    length: number;
    mean: number;
    max: number;
  }>;
  thresholdUsed: number | null;
} {
  const items: Array<{ index: number; residueId: string; aa: string; value: number }> = [];
  for (let i = 0; i < t.values.length; i++) {
    const v = t.values[i];
    if (!Number.isFinite(v)) continue;
    items.push({
      index: i + 1,
      residueId: t.residueIds?.[i] ?? String(i + 1),
      aa: t.residues?.[i] ?? 'X',
      value: roundNum(v, 4) ?? v,
    });
  }
  const peaks = [...items].sort((a, b) => b.value - a.value).slice(0, topK);

  const threshold =
    typeof thresholdOverride === 'number' && Number.isFinite(thresholdOverride)
      ? thresholdOverride
      : typeof t.threshold === 'number' && Number.isFinite(t.threshold)
        ? t.threshold
        : typeof t.summary?.mean === 'number' && Number.isFinite(t.summary.mean)
          ? t.summary.mean
          : null;

  const spans: Array<{
    start: number;
    end: number;
    startResidueId: string;
    endResidueId: string;
    length: number;
    mean: number;
    max: number;
  }> = [];

  if (threshold !== null) {
    let runStart = -1;
    let sum = 0;
    let maxV = -Infinity;
    for (let i = 0; i <= t.values.length; i++) {
      const v = i < t.values.length ? t.values[i] : NaN;
      const above = i < t.values.length && Number.isFinite(v) && v >= threshold;
      if (above) {
        if (runStart < 0) {
          runStart = i;
          sum = 0;
          maxV = -Infinity;
        }
        sum += v;
        if (v > maxV) maxV = v;
      } else if (runStart >= 0) {
        const len = i - runStart;
        spans.push({
          start: runStart + 1,
          end: i,
          startResidueId: t.residueIds?.[runStart] ?? String(runStart + 1),
          endResidueId: t.residueIds?.[i - 1] ?? String(i),
          length: len,
          mean: roundNum(sum / len, 4) ?? 0,
          max: roundNum(maxV, 4) ?? 0,
        });
        runStart = -1;
      }
    }
    spans.sort((a, b) => b.max - a.max || b.length - a.length);
  }

  return {
    peaks,
    spans: spans.slice(0, topK),
    thresholdUsed: threshold !== null ? roundNum(threshold, 4) : null,
  };
}

function summarizeIpsae2ForMcp(
  ipsae2: FoldIpsae2Summary | undefined,
  includePairs = false,
): Record<string, unknown> | undefined {
  if (!ipsae2) return undefined;
  const base: Record<string, unknown> = {
    ipsae: roundNum(ipsae2.ipsae, 4),
    ipsaeMin: roundNum(ipsae2.ipsaeMin, 4),
    pairCount: ipsae2.pairs.length,
    contactsComputed: ipsae2.contactsComputed,
    ...(ipsae2.noContactsWithinCutoff ? { noContactsWithinCutoff: true } : {}),
    ...(ipsae2.unavailableReason ? { unavailableReason: ipsae2.unavailableReason } : {}),
  };
  if (includePairs && ipsae2.pairs.length > 0) {
    base.pairs = ipsae2.pairs.slice(0, 12).map((p) => ({
      chn1: p.chn1,
      chn2: p.chn2,
      type1: p.type1,
      type2: p.type2,
      ipsae: roundNum(p.ipsae, 4),
      ipsae12: roundNum(p.ipsae12, 4),
      ipsae21: roundNum(p.ipsae21, 4),
      ipsaeSource: p.ipsaeSource,
      iPAE12: roundNum(p.iPAE12, 2),
      iPAE21: roundNum(p.iPAE21, 2),
      inContact: p.inContact,
    }));
  }
  return base;
}

/**
 * Progressive-disclosure artifact summarizer for MCP agents (`denovo_get_workflow`):
 * returns compact quantitative metrics and top summaries, NEVER raw PDB/mmCIF coordinate
 * blocks or full Float32Arrays.
 */
export function summarizeArtifactForMcp(artifact: CanonicalArtifact): Record<string, unknown> {
  if (artifact.kind === 'StructureArtifact') {
    const s = artifact as StructureArtifact;
    const collectionCount = s.collection?.items?.length ?? 0;
    return {
      kind: s.kind,
      id: s.id,
      label: s.label,
      sourceModelId: s.sourceModelId,
      length: s.length,
      chainLengths: s.chainLengths,
      atomGranularity: s.atomGranularity,
      sequencePreview: s.sequence.length > 100 ? `${s.sequence.slice(0, 100)}…` : s.sequence,
      ...(collectionCount > 1 ? { collectionCount } : {}),
      geometry: s.geometry
        ? {
            rg: roundNum(s.geometry.rg, 2),
            clashes: s.geometry.clashes,
            meanCaDist: roundNum(s.geometry.meanCaDist, 2),
          }
        : undefined,
    };
  }

  if (artifact.kind === 'SequenceSet') {
    const s = artifact as SequenceSet;
    const shown = 8;
    return {
      kind: s.kind,
      id: s.id,
      sourceModelId: s.sourceModelId,
      ...(s.polymerType ? { polymerType: s.polymerType } : {}),
      count: s.candidates.length,
      candidates: s.candidates.slice(0, shown).map((c, idx) => ({
        index: idx,
        id: c.id,
        length: c.sequence.length,
        sequence: c.sequence.length > 120 ? `${c.sequence.slice(0, 120)}…` : c.sequence,
        score: roundNum(c.score, 4),
        globalScore: roundNum(c.globalScore, 4),
      })),
      ...(s.candidates.length > shown
        ? {
            truncated: {
              omitted: s.candidates.length - shown,
              next: 'Use denovo_inspect_output(nodeId, rowOffset=8) for remaining candidates.',
            } satisfies McpTruncatedInfo,
          }
        : {}),
    };
  }

  if (artifact.kind === 'FoldedStructure') {
    const f = artifact as FoldedStructure;
    const shown = 8;
    return {
      kind: f.kind,
      id: f.id,
      count: f.folds.length,
      folds: f.folds.slice(0, shown).map((cand, idx) => ({
        index: idx,
        sequenceId: cand.sequenceId,
        length: cand.sequence.length,
        ...(cand.polymerType ? { polymerType: cand.polymerType } : {}),
        sequence: cand.sequence.length > 100 ? `${cand.sequence.slice(0, 100)}…` : cand.sequence,
        meanPlddt: roundNum(cand.meanPlddt, 2),
        ptm: roundNum(cand.ptm, 4),
        ...(cand.ptmRna !== undefined && cand.ptmRna !== null
          ? { ptmRna: roundNum(cand.ptmRna, 4) }
          : {}),
        iptm: roundNum(cand.iptm, 4),
        ipsae: roundNum(cand.ipsae, 4),
        ...(cand.ipsae2 ? { ipsae2: summarizeIpsae2ForMcp(cand.ipsae2, false) } : {}),
        executionTier: cand.provenance?.executionTier,
      })),
      ...(f.folds.length > shown
        ? {
            truncated: {
              omitted: f.folds.length - shown,
              next: 'Use denovo_inspect_output(nodeId, index=...) for additional folds or pLDDT/interface detail.',
            } satisfies McpTruncatedInfo,
          }
        : {}),
    };
  }

  if (artifact.kind === 'DesignabilityMetrics') {
    const m = artifact as DesignabilityMetrics;
    const shown = 8;
    return {
      kind: m.kind,
      id: m.id,
      rowCount: m.rows.length,
      passRate: roundNum(m.passRate, 4),
      best: m.best
        ? {
            sequenceId: m.best.sequenceId,
            sequence:
              m.best.sequence.length > 120 ? `${m.best.sequence.slice(0, 120)}…` : m.best.sequence,
            scRmsd: roundNum(m.best.scRmsd, 3),
            scTm: roundNum(m.best.scTm, 4),
            meanPlddt: roundNum(m.best.meanPlddt, 2),
            ptm: roundNum(m.best.ptm, 4),
            ...(m.best.ptmRna !== undefined && m.best.ptmRna !== null
              ? { ptmRna: roundNum(m.best.ptmRna, 4) }
              : {}),
            iptm: roundNum(m.best.iptm, 4),
            ipsae: roundNum(m.best.ipsae, 4),
            ...(m.best.ipsae2 ? { ipsae2: summarizeIpsae2ForMcp(m.best.ipsae2, false) } : {}),
            designable: m.best.designable,
          }
        : null,
      rows: m.rows.slice(0, shown).map((r) => ({
        sequenceId: r.sequenceId,
        scRmsd: roundNum(r.scRmsd, 3),
        scTm: roundNum(r.scTm, 4),
        meanPlddt: roundNum(r.meanPlddt, 2),
        ptm: roundNum(r.ptm, 4),
        ...(r.ptmRna !== undefined && r.ptmRna !== null ? { ptmRna: roundNum(r.ptmRna, 4) } : {}),
        iptm: roundNum(r.iptm, 4),
        ipsae: roundNum(r.ipsae, 4),
        ...(r.ipsae2 ? { ipsae2: summarizeIpsae2ForMcp(r.ipsae2, false) } : {}),
        designable: r.designable,
      })),
      ...(m.rows.length > shown
        ? {
            truncated: {
              omitted: m.rows.length - shown,
              next: 'Use denovo_inspect_output(nodeId, rowOffset=8) for remaining rows.',
            } satisfies McpTruncatedInfo,
          }
        : {}),
    };
  }

  if (artifact.kind === 'ResidueTrack') {
    const t = artifact as ResidueTrackArtifact;
    const { peaks, spans } = extractResidueTrackPeaksAndSpans(t, 3);
    return {
      kind: t.kind,
      id: t.id,
      label: t.label,
      quantity: t.quantity,
      unit: t.unit,
      length: t.values.length,
      summary: t.summary
        ? {
            mean: roundNum(t.summary.mean, 4),
            min: roundNum(t.summary.min, 4),
            max: roundNum(t.summary.max, 4),
            ...(t.summary.fractionAboveThreshold !== undefined
              ? { fractionAboveThreshold: roundNum(t.summary.fractionAboveThreshold, 4) }
              : {}),
            ...(t.summary.pseudoPerplexity !== undefined
              ? { pseudoPerplexity: roundNum(t.summary.pseudoPerplexity, 4) }
              : {}),
          }
        : undefined,
      topPeaks: peaks,
      spanCount: spans.length,
    };
  }

  if (artifact.kind === 'MutationMatrix') {
    const mm = artifact as MutationMatrixArtifact;
    const { topFavorable, totalScored } = extractTopMutations(mm, 3, 'favorable');
    return {
      kind: mm.kind,
      id: mm.id,
      label: mm.label,
      metric: mm.metric,
      direction: mm.direction,
      unit: mm.unit,
      length: mm.residues.length,
      totalScored,
      topFavorable,
      ...(mm.targetedMutations?.length
        ? { targetedCount: mm.targetedMutations.length }
        : {}),
    };
  }

  if (artifact.kind === 'SmallMoleculeArtifact') {
    const sm = artifact as SmallMoleculeArtifact;
    return {
      kind: sm.kind,
      id: sm.id,
      label: sm.label,
      sourceFormat: sm.sourceFormat,
      itemCount: sm.items.length,
      items: sm.items.slice(0, 8).map((it) => ({
        id: it.id,
        name: it.name,
        ...(it.ccdCode ? { ccdCode: it.ccdCode } : {}),
        ...(it.smiles ? { smiles: it.smiles } : {}),
        has3d: Boolean(it.sdfText || it.xyzText),
        ...(it.affinityMeta ? { affinityMeta: it.affinityMeta } : {}),
      })),
    };
  }

  if (artifact.kind === 'PropertyTable') {
    const pt = artifact as PropertyTableArtifact;
    const categories = [
      ...new Set(pt.columns.map((c) => c.category).filter((c): c is string => Boolean(c))),
    ];
    const shownCols = pt.columns.slice(0, 8);
    const shownKeys = shownCols.map((c) => c.key);
    const shownRows = pt.rows.slice(0, 5);
    const omittedCols = Math.max(0, pt.columns.length - shownCols.length);
    const omittedRows = Math.max(0, pt.rows.length - shownRows.length);
    return {
      kind: pt.kind,
      id: pt.id,
      label: pt.label,
      entityKind: pt.entityKind,
      rowCount: pt.rows.length,
      columnCount: pt.columns.length,
      ...(categories.length > 0 ? { categories } : {}),
      columns: shownCols.map((c) => ({
        key: c.key,
        ...(c.category ? { category: c.category } : {}),
        ...(c.units ? { units: c.units } : {}),
        type: c.type,
      })),
      rows: shownRows.map((r) => ({
        id: r.id,
        label: r.label,
        input: r.input.length > 80 ? `${r.input.slice(0, 80)}…` : r.input,
        values: Object.fromEntries(
          shownKeys.map((k) => [k, r.values[k] === null || r.values[k] === undefined ? null : roundNum(r.values[k], 4)]),
        ),
      })),
      ...(omittedCols > 0 || omittedRows > 0
        ? {
            truncated: {
              omitted: omittedRows + omittedCols,
              next: 'Use denovo_inspect_output(nodeId, category=..., columns=[...], rowOffset=...) to inspect specific endpoints or rows.',
            } satisfies McpTruncatedInfo,
          }
        : {}),
    };
  }

  if (artifact.kind === 'SequenceEmbedding') {
    const emb = artifact as SequenceEmbeddingArtifact;
    let normSq = 0;
    for (let i = 0; i < emb.pooled.length; i++) {
      normSq += emb.pooled[i] * emb.pooled[i];
    }
    return {
      kind: emb.kind,
      id: emb.id,
      label: emb.label,
      sourceModelId: emb.sourceModelId,
      length: emb.sequence.length,
      dim: emb.dim,
      pooledNorm: roundNum(Math.sqrt(normSq), 4),
      ...(emb.pseudoPerplexity !== undefined
        ? { pseudoPerplexity: roundNum(emb.pseudoPerplexity, 4) }
        : {}),
      hasPerResidue: Boolean(emb.perResidue && emb.perResidue.length > 0),
    };
  }

  return {
    kind: (artifact as { kind?: string }).kind ?? 'Unknown',
    id: (artifact as { id?: string }).id ?? '',
  };
}

/**
 * Generalized progressive-disclosure inspector (`denovo_inspect_output`) across all denovo.run
 * artifact kinds: StructureArtifact, FoldedStructure, PropertyTable, MutationMatrix,
 * ResidueTrack, SequenceSet, SequenceEmbedding, and DesignabilityMetrics.
 * Strictly capped to `maxBytes` (default 6 KB, hard cap 16 KB) and NEVER dumps raw PDB/mmCIF text.
 */
export function inspectArtifactForMcp(
  artifact: CanonicalArtifact,
  opts: Partial<McpInspectOutputRequest> = {},
): Record<string, unknown> {
  const maxBytes = clampMaxBytes(opts.maxBytes);
  const topK = Math.max(1, Math.min(50, Math.floor(opts.topK ?? 10)));
  const rowOffset = Math.max(0, Math.floor(opts.rowOffset ?? 0));
  const rowLimit = Math.max(1, Math.min(50, Math.floor(opts.rowLimit ?? 20)));
  const detail = opts.detail ?? 'summary';

  if (artifact.kind === 'StructureArtifact') {
    const s = artifact as StructureArtifact;
    const chains = deriveChainSpans(
      s.length,
      s.chainLengths,
      s.chainIds,
      s.molecularContext?.chainTypes
        ? Object.values(s.molecularContext.chainTypes)
        : undefined,
    );
    const handles = ['summary', 'chains'];
    if (chains.length > 1 && s.caCoords && s.caCoords.length > 0) handles.push('interface');

    const res: Record<string, unknown> = {
      kind: s.kind,
      id: s.id,
      label: s.label,
      sourceModelId: s.sourceModelId,
      length: s.length,
      atomGranularity: s.atomGranularity ?? 'ca-only',
      chains: chains.map((c) => ({ id: c.id, length: c.length, kind: c.kind })),
      geometry: s.geometry
        ? {
            rg: roundNum(s.geometry.rg, 2),
            clashes: s.geometry.clashes,
            meanCaDist: roundNum(s.geometry.meanCaDist, 2),
          }
        : null,
      ...(s.collection?.items?.length ? { collectionCount: s.collection.items.length } : {}),
      ...(s.molecularContext?.ligands?.length ? { ligands: s.molecularContext.ligands } : {}),
      ...(s.molecularContext?.nucleicAcidChains?.length
        ? { nucleicAcidChains: s.molecularContext.nucleicAcidChains }
        : {}),
      handles,
    };

    if (opts.residueRange) {
      const [rawStart, rawEnd] = opts.residueRange;
      const start = Math.max(1, Math.min(s.length, Math.floor(rawStart)));
      const end = Math.max(start, Math.min(s.length, Math.floor(rawEnd)));
      const clampedEnd = Math.min(end, start + 399);
      res.residueSlice = {
        start,
        end: clampedEnd,
        sequence: s.sequence.slice(start - 1, clampedEnd),
      };
      if (clampedEnd < end) {
        res.truncated = {
          omitted: end - clampedEnd,
          next: `Request residueRange=[${clampedEnd + 1}, ${end}].`,
        } satisfies McpTruncatedInfo;
      }
    } else {
      res.sequencePreview = s.sequence.length > 120 ? `${s.sequence.slice(0, 120)}…` : s.sequence;
    }

    if (detail === 'interface') {
      res.interface = { pairs: computeInterfaceContacts(s.caCoords, chains) };
    }
    return enforceMcpByteBudget(res, maxBytes);
  }

  if (artifact.kind === 'FoldedStructure') {
    const f = artifact as FoldedStructure;
    const idx = Math.max(0, Math.min(Math.max(0, f.folds.length - 1), Math.floor(opts.index ?? 0)));
    const cand: FoldedCandidate | undefined = f.folds[idx];
    if (!cand) {
      return { kind: f.kind, id: f.id, count: 0, error: 'No folded candidates available.' };
    }
    const chains = deriveChainSpans(
      cand.sequence.length,
      cand.chainLengths,
      cand.chainIds,
      cand.chainKinds,
    );
    const plddtStats = cand.plddt?.length ? computeQuantiles(cand.plddt) : null;
    const paeStats = cand.pae?.length ? computeQuantiles(cand.pae) : null;
    const handles = ['summary', 'chains', 'confidence', 'spans'];
    if (chains.length > 1 && cand.caCoords?.length) handles.push('interface');

    const res: Record<string, unknown> = {
      kind: f.kind,
      id: f.id,
      count: f.folds.length,
      index: idx,
      sequenceId: cand.sequenceId,
      foldModelId: cand.foldModelId,
      length: cand.sequence.length,
      ...(cand.polymerType ? { polymerType: cand.polymerType } : {}),
      chains: chains.map((c) => ({ id: c.id, length: c.length, kind: c.kind })),
      metrics: {
        meanPlddt: roundNum(cand.meanPlddt, 2),
        ptm: roundNum(cand.ptm, 4),
        ...(cand.ptmRna !== undefined && cand.ptmRna !== null
          ? { ptmRna: roundNum(cand.ptmRna, 4) }
          : {}),
        iptm: roundNum(cand.iptm, 4),
        ipsae: roundNum(cand.ipsae, 4),
        ...(cand.ipsaeMin !== undefined ? { ipsaeMin: roundNum(cand.ipsaeMin, 4) } : {}),
        ...(cand.ipsae2 ? { ipsae2: summarizeIpsae2ForMcp(cand.ipsae2, true) } : {}),
        ...(cand.multimerScore !== undefined
          ? { multimerScore: roundNum(cand.multimerScore, 4) }
          : {}),
        ...(cand.msaMode ? { msaMode: cand.msaMode } : {}),
        ...(cand.msaDepth !== undefined ? { msaDepth: cand.msaDepth } : {}),
      },
      plddt: plddtStats,
      pae: paeStats ? { p50: paeStats.p50, p95: paeStats.p95, mean: paeStats.mean } : null,
      ...(cand.chainPtm ? { chainPtm: cand.chainPtm } : {}),
      ...(cand.chainIptm ? { chainIptm: cand.chainIptm } : {}),
      handles,
    };

    if (detail === 'spans' || detail === 'confidence') {
      res.lowConfidenceSpans = cand.plddt?.length
        ? computeLowConfidenceSpans(cand.plddt, chains, 70, topK)
        : [];
    }
    if (detail === 'interface') {
      res.interface = { pairs: computeInterfaceContacts(cand.caCoords, chains) };
    }
    if (opts.residueRange && cand.plddt?.length) {
      const [rawStart, rawEnd] = opts.residueRange;
      const start = Math.max(1, Math.min(cand.plddt.length, Math.floor(rawStart)));
      const end = Math.max(start, Math.min(cand.plddt.length, Math.floor(rawEnd)));
      const sliceItems: Array<{ index: number; aa: string; plddt: number | null }> = [];
      for (let i = start - 1; i < end; i++) {
        sliceItems.push({
          index: i + 1,
          aa: cand.sequence[i] ?? 'X',
          plddt: roundNum(cand.plddt[i], 2),
        });
      }
      res.residueSlice = { start, end, items: sliceItems };
    }
    return enforceMcpByteBudget(res, maxBytes, 'residueSlice.items');
  }

  if (artifact.kind === 'SmallMoleculeArtifact') {
    const sm = artifact as SmallMoleculeArtifact;
    return {
      kind: sm.kind,
      id: sm.id,
      label: sm.label,
      sourceFormat: sm.sourceFormat,
      itemCount: sm.items.length,
      items: sm.items.slice(0, 8).map((it) => ({
        id: it.id,
        name: it.name,
        ...(it.ccdCode ? { ccdCode: it.ccdCode } : {}),
        ...(it.smiles ? { smiles: it.smiles } : {}),
        has3d: Boolean(it.sdfText || it.xyzText),
        ...(it.affinityMeta ? { affinityMeta: it.affinityMeta } : {}),
      })),
    };
  }

  if (artifact.kind === 'PropertyTable') {
    const pt = artifact as PropertyTableArtifact;
    const allCategories = [
      ...new Set(pt.columns.map((c) => c.category).filter((c): c is string => Boolean(c))),
    ];
    let selectedCols = pt.columns;
    if (opts.category && opts.category.trim()) {
      const catLower = opts.category.trim().toLowerCase();
      selectedCols = selectedCols.filter((c) => (c.category ?? '').toLowerCase() === catLower);
    }
    if (opts.columns && opts.columns.length > 0) {
      const wanted = new Set(opts.columns.map((k) => k.trim()));
      const wantedLower = new Set(opts.columns.map((k) => k.trim().toLowerCase()));
      selectedCols = selectedCols.filter(
        (c) => wanted.has(c.key) || wantedLower.has(c.key.toLowerCase()),
      );
    }

    const totalColsMatched = selectedCols.length;
    const slicedRows = pt.rows.slice(rowOffset, rowOffset + rowLimit);
    const outRows: Array<Record<string, unknown>> = [];
    const baseMeta = {
      kind: pt.kind,
      id: pt.id,
      label: pt.label,
      entityKind: pt.entityKind,
      rowCount: pt.rows.length,
      columnCount: pt.columns.length,
      categories: allCategories,
      matchedColumnCount: totalColsMatched,
      rowOffset,
    };

    // Trim columns first if column metadata alone would blow maxBytes
    let activeCols = selectedCols;
    const formatCols = (cols: typeof selectedCols) =>
      cols.map((c) => ({
        key: c.key,
        label: c.label,
        ...(c.category ? { category: c.category } : {}),
        type: c.type,
        ...(c.units ? { units: c.units } : {}),
      }));

    while (
      activeCols.length > 1 &&
      utf8Bytes({ ...baseMeta, columns: formatCols(activeCols), rows: [] }) > maxBytes * 0.55
    ) {
      activeCols = activeCols.slice(0, Math.max(1, Math.floor(activeCols.length * 0.75)));
    }

    let omittedByBudget = 0;
    for (const r of slicedRows) {
      const rowObj = {
        id: r.id,
        label: r.label,
        input: r.input.length > 120 ? `${r.input.slice(0, 120)}…` : r.input,
        values: Object.fromEntries(
          activeCols.map((c) => [
            c.key,
            r.values[c.key] === null || r.values[c.key] === undefined
              ? null
              : roundNum(r.values[c.key], 4),
          ]),
        ),
      };
      const candidate = {
        ...baseMeta,
        columns: formatCols(activeCols),
        rows: [...outRows, rowObj],
      };
      if (outRows.length > 0 && utf8Bytes(candidate) > maxBytes - 180) {
        omittedByBudget = slicedRows.length - outRows.length;
        break;
      }
      outRows.push(rowObj);
    }

    const omittedRows = Math.max(0, pt.rows.length - (rowOffset + outRows.length)) + omittedByBudget;
    const omittedCols = Math.max(0, totalColsMatched - activeCols.length);
    const res: Record<string, unknown> = {
      ...baseMeta,
      columns: formatCols(activeCols),
      rows: outRows,
    };
    if (omittedRows > 0 || omittedCols > 0) {
      const hints: string[] = [];
      if (omittedCols > 0) {
        hints.push(`pass category (${allCategories.join('|')}) or columns=[...]`);
      }
      if (omittedRows > 0) {
        hints.push(`pass rowOffset=${rowOffset + outRows.length}`);
      }
      res.truncated = {
        omitted: omittedRows + omittedCols,
        next: `Truncated to fit ${maxBytes}B budget: ${hints.join('; ')}.`,
      } satisfies McpTruncatedInfo;
    }
    return res;
  }

  if (artifact.kind === 'MutationMatrix') {
    const mm = artifact as MutationMatrixArtifact;
    const dir = opts.direction ?? 'both';
    const { topFavorable, topUnfavorable, totalScored } = extractTopMutations(mm, topK, dir);
    const res: Record<string, unknown> = {
      kind: mm.kind,
      id: mm.id,
      label: mm.label,
      metric: mm.metric,
      unit: mm.unit,
      direction: mm.direction,
      length: mm.residues.length,
      totalScored,
      topFavorable,
      ...(topUnfavorable ? { topUnfavorable } : {}),
    };

    if (mm.targetedMutations?.length) {
      res.targetedMutations = mm.targetedMutations.slice(0, topK).map((m) => ({
        mutation: m.mutation,
        score: roundNum(m.score, 4),
      }));
    }

    if (opts.mutations && opts.mutations.length > 0) {
      const alpha = mm.alphabet || 'ACDEFGHIKLMNPQRSTVWY';
      const stride = alpha.length;
      const resIdToIdx = new Map<string, number>();
      for (let i = 0; i < mm.residues.length; i++) {
        const rid = mm.residueIds?.[i] ?? String(i + 1);
        resIdToIdx.set(rid, i);
        resIdToIdx.set(String(i + 1), i);
      }
      const queried: Array<{ mutation: string; score: number | null; found: boolean }> = [];
      for (const rawMut of opts.mutations.slice(0, 50)) {
        const mutStr = rawMut.trim();
        const m = /^([A-Za-z])([A-Za-z0-9:_-]+?)([A-Za-z])$/.exec(mutStr);
        if (!m) {
          queried.push({ mutation: mutStr, score: null, found: false });
          continue;
        }
        const [, _wt, posKey, alt] = m;
        const rowIdx = resIdToIdx.get(posKey);
        const colIdx = alpha.indexOf(alt.toUpperCase());
        if (rowIdx === undefined || colIdx < 0) {
          queried.push({ mutation: mutStr, score: null, found: false });
          continue;
        }
        const val = mm.values[rowIdx * stride + colIdx];
        queried.push({
          mutation: mutStr,
          score: Number.isFinite(val) ? roundNum(val, 4) : null,
          found: Number.isFinite(val),
        });
      }
      res.queriedMutations = queried;
    }

    if (opts.residueRange) {
      const alpha = mm.alphabet || 'ACDEFGHIKLMNPQRSTVWY';
      const stride = alpha.length;
      const lowerIsBetter = mm.direction === 'lower-is-better';
      const [rawStart, rawEnd] = opts.residueRange;
      const start = Math.max(1, Math.min(mm.residues.length, Math.floor(rawStart)));
      const end = Math.max(start, Math.min(mm.residues.length, Math.floor(rawEnd)));
      const positions: Array<Record<string, unknown>> = [];
      for (let i = start - 1; i < end; i++) {
        const wt = mm.residues[i] ?? 'X';
        const resId = mm.residueIds?.[i] ?? String(i + 1);
        let sum = 0;
        let cnt = 0;
        let bestMut = '';
        let bestScore = lowerIsBetter ? Infinity : -Infinity;
        for (let j = 0; j < stride; j++) {
          const mut = alpha[j];
          if (mut === wt) continue;
          const v = mm.values[i * stride + j];
          if (!Number.isFinite(v)) continue;
          sum += v;
          cnt += 1;
          if (lowerIsBetter ? v < bestScore : v > bestScore) {
            bestScore = v;
            bestMut = `${wt}${resId}${mut}`;
          }
        }
        positions.push({
          index: i + 1,
          residueId: resId,
          wt,
          mean: cnt > 0 ? roundNum(sum / cnt, 4) : null,
          bestMut: bestMut || null,
          bestScore: Number.isFinite(bestScore) ? roundNum(bestScore, 4) : null,
        });
      }
      res.residueSlice = { start, end, positions };
    }

    return enforceMcpByteBudget(res, maxBytes, 'residueSlice.positions');
  }

  if (artifact.kind === 'ResidueTrack') {
    const t = artifact as ResidueTrackArtifact;
    const { peaks, spans, thresholdUsed } = extractResidueTrackPeaksAndSpans(
      t,
      topK,
      opts.threshold,
    );
    const res: Record<string, unknown> = {
      kind: t.kind,
      id: t.id,
      label: t.label,
      quantity: t.quantity,
      unit: t.unit,
      length: t.values.length,
      range: t.range,
      thresholdUsed,
      summary: t.summary
        ? {
            mean: roundNum(t.summary.mean, 4),
            min: roundNum(t.summary.min, 4),
            max: roundNum(t.summary.max, 4),
            ...(t.summary.fractionAboveThreshold !== undefined
              ? { fractionAboveThreshold: roundNum(t.summary.fractionAboveThreshold, 4) }
              : {}),
            ...(t.summary.pseudoPerplexity !== undefined
              ? { pseudoPerplexity: roundNum(t.summary.pseudoPerplexity, 4) }
              : {}),
          }
        : undefined,
      peaks,
      spans,
    };

    if (opts.residueRange) {
      const [rawStart, rawEnd] = opts.residueRange;
      const start = Math.max(1, Math.min(t.values.length, Math.floor(rawStart)));
      const end = Math.max(start, Math.min(t.values.length, Math.floor(rawEnd)));
      const items: Array<{ index: number; residueId: string; aa: string; value: number | null }> = [];
      for (let i = start - 1; i < end; i++) {
        items.push({
          index: i + 1,
          residueId: t.residueIds?.[i] ?? String(i + 1),
          aa: t.residues?.[i] ?? 'X',
          value: roundNum(t.values[i], 4),
        });
      }
      res.residueSlice = { start, end, items };
    }
    return enforceMcpByteBudget(res, maxBytes, 'residueSlice.items');
  }

  if (artifact.kind === 'SequenceSet') {
    const s = artifact as SequenceSet;
    const slice =
      typeof opts.index === 'number'
        ? s.candidates.slice(opts.index, opts.index + 1)
        : s.candidates.slice(rowOffset, rowOffset + rowLimit);
    const baseOffset = typeof opts.index === 'number' ? opts.index : rowOffset;
    const items = slice.map((c, i) => ({
      index: baseOffset + i,
      id: c.id,
      length: c.sequence.length,
      sequence: c.sequence,
      score: roundNum(c.score, 4),
      globalScore: roundNum(c.globalScore, 4),
      ...(c.polymerType ? { polymerType: c.polymerType } : {}),
      ...(c.chainLengths ? { chainLengths: c.chainLengths } : {}),
    }));
    const res: Record<string, unknown> = {
      kind: s.kind,
      id: s.id,
      sourceModelId: s.sourceModelId,
      ...(s.polymerType ? { polymerType: s.polymerType } : {}),
      count: s.candidates.length,
      rowOffset: baseOffset,
      candidates: items,
      ...(s.filterMetadata ? { filterMetadata: s.filterMetadata } : {}),
    };
    const omitted = Math.max(0, s.candidates.length - (baseOffset + items.length));
    if (omitted > 0) {
      res.truncated = {
        omitted,
        next: `Pass rowOffset=${baseOffset + items.length} for remaining candidates.`,
      } satisfies McpTruncatedInfo;
    }
    return enforceMcpByteBudget(res, maxBytes, 'candidates');
  }

  if (artifact.kind === 'SequenceEmbedding') {
    const emb = artifact as SequenceEmbeddingArtifact;
    let normSq = 0;
    for (let i = 0; i < emb.pooled.length; i++) {
      normSq += emb.pooled[i] * emb.pooled[i];
    }
    const preview: number[] = [];
    for (let i = 0; i < Math.min(12, emb.pooled.length); i++) {
      preview.push(roundNum(emb.pooled[i], 4) ?? 0);
    }
    return {
      kind: emb.kind,
      id: emb.id,
      label: emb.label,
      sourceModelId: emb.sourceModelId,
      sequenceId: emb.sequenceId,
      length: emb.sequence.length,
      sequencePreview:
        emb.sequence.length > 120 ? `${emb.sequence.slice(0, 120)}…` : emb.sequence,
      dim: emb.dim,
      pooledNorm: roundNum(Math.sqrt(normSq), 4),
      pooledPreview: preview,
      ...(emb.pseudoPerplexity !== undefined
        ? { pseudoPerplexity: roundNum(emb.pseudoPerplexity, 4) }
        : {}),
      hasPerResidue: Boolean(emb.perResidue && emb.perResidue.length > 0),
    };
  }

  if (artifact.kind === 'DesignabilityMetrics') {
    const m = artifact as DesignabilityMetrics;
    const slice =
      typeof opts.index === 'number'
        ? m.rows.slice(opts.index, opts.index + 1)
        : m.rows.slice(rowOffset, rowOffset + rowLimit);
    const baseOffset = typeof opts.index === 'number' ? opts.index : rowOffset;
    const rows = slice.map((r, i) => ({
      index: baseOffset + i,
      sequenceId: r.sequenceId,
      sequence: r.sequence,
      scRmsd: roundNum(r.scRmsd, 3),
      scTm: roundNum(r.scTm, 4),
      meanPlddt: roundNum(r.meanPlddt, 2),
      ptm: roundNum(r.ptm, 4),
      ...(r.ptmRna !== undefined && r.ptmRna !== null ? { ptmRna: roundNum(r.ptmRna, 4) } : {}),
      iptm: roundNum(r.iptm, 4),
      ipsae: roundNum(r.ipsae, 4),
      ...(r.ipsae2 ? { ipsae2: summarizeIpsae2ForMcp(r.ipsae2, false) } : {}),
      ...(r.ipae !== undefined ? { ipae: roundNum(r.ipae, 3) } : {}),
      ...(r.binderPlddt !== undefined ? { binderPlddt: roundNum(r.binderPlddt, 2) } : {}),
      ...(r.targetPlddt !== undefined ? { targetPlddt: roundNum(r.targetPlddt, 2) } : {}),
      designable: r.designable,
      ...(r.failedGates?.length ? { failedGates: r.failedGates } : {}),
    }));
    const res: Record<string, unknown> = {
      kind: m.kind,
      id: m.id,
      rowCount: m.rows.length,
      passRate: roundNum(m.passRate, 4),
      ...(m.referenceRelation ? { referenceRelation: m.referenceRelation } : {}),
      rowOffset: baseOffset,
      rows,
    };
    const omitted = Math.max(0, m.rows.length - (baseOffset + rows.length));
    if (omitted > 0) {
      res.truncated = {
        omitted,
        next: `Pass rowOffset=${baseOffset + rows.length} for remaining rows.`,
      } satisfies McpTruncatedInfo;
    }
    return enforceMcpByteBudget(res, maxBytes, 'rows');
  }

  return summarizeArtifactForMcp(artifact);
}

/**
 * Enforce a strict byte ceiling on MCP JSON payloads by trimming array rows cleanly
 * rather than breaking JSON or dropping top-level metadata fields.
 */
export function enforceMcpByteBudget(
  payload: Record<string, unknown>,
  rawMaxBytes = DEFAULT_MCP_MAX_BYTES,
  trimmableArrayPath?: string,
): Record<string, unknown> {
  const maxBytes = clampMaxBytes(rawMaxBytes);
  if (utf8Bytes(payload) <= maxBytes) return payload;

  const clone = structuredClone(payload);

  const tryTrimArray = (parent: Record<string, unknown>, key: string): boolean => {
    const arr = parent[key];
    if (!Array.isArray(arr) || arr.length === 0) return false;
    const origLen = arr.length;
    while (arr.length > 1 && utf8Bytes(clone) > maxBytes - 140) {
      arr.pop();
    }
    const omitted = origLen - arr.length;
    if (omitted > 0) {
      const prevOmitted =
        typeof (clone.truncated as McpTruncatedInfo | undefined)?.omitted === 'number'
          ? (clone.truncated as McpTruncatedInfo).omitted
          : 0;
      clone.truncated = {
        omitted: prevOmitted + omitted,
        next: `Response trimmed to fit ${maxBytes}B budget — use denovo_inspect_output with narrower slice/columns or higher maxBytes (<= ${HARD_MCP_MAX_BYTES}).`,
      } satisfies McpTruncatedInfo;
      return true;
    }
    return false;
  };

  if (trimmableArrayPath) {
    const parts = trimmableArrayPath.split('.');
    let cur: unknown = clone;
    for (let i = 0; i < parts.length - 1; i++) {
      if (cur && typeof cur === 'object') cur = (cur as Record<string, unknown>)[parts[i]];
    }
    if (cur && typeof cur === 'object') {
      tryTrimArray(cur as Record<string, unknown>, parts[parts.length - 1]);
    }
  }

  // Fallback: trim common top-level arrays (`nodes`, `rows`, `candidates`, `topFavorable`, `topUnfavorable`, `peaks`, `spans`)
  for (const key of ['rows', 'candidates', 'topUnfavorable', 'topFavorable', 'spans', 'peaks', 'nodes']) {
    if (utf8Bytes(clone) <= maxBytes) break;
    tryTrimArray(clone, key);
  }

  return clone;
}

export function summarizeWorkflowResultsForMcp(
  graph: WorkflowGraph,
  outputsByNode: Record<string, Record<string, CanonicalArtifact>>,
  nodeStates: Record<string, NodeProgressEvent>,
  opts?: { nodeId?: string; port?: string; maxBytes?: number },
): Record<string, unknown> {
  const targetNodeId = opts?.nodeId?.trim();
  const targetPort = opts?.port?.trim();
  const filteredNodes = targetNodeId
    ? graph.nodes.filter((n) => n.id === targetNodeId)
    : graph.nodes;

  const nodes = filteredNodes.map((n) => {
    const st = nodeStates[n.id];
    const outs = outputsByNode[n.id];
    const summarizedPorts: Record<string, unknown> = {};
    if (outs) {
      for (const [port, art] of Object.entries(outs)) {
        if (targetPort && port !== targetPort) continue;
        summarizedPorts[port] = summarizeArtifactForMcp(art);
      }
    }
    return {
      id: n.id,
      adapterId: n.adapterId,
      label: n.label || n.id,
      status: st?.status ?? (outs ? 'done' : 'idle'),
      ...(st?.detail ? { detail: st.detail } : {}),
      ...(Object.keys(summarizedPorts).length > 0 ? { outputs: summarizedPorts } : {}),
    };
  });

  const payload: Record<string, unknown> = {
    graphId: graph.id,
    graphRev: computeGraphRev(graph),
    name: graph.name,
    nodeCount: graph.nodes.length,
    edgeCount: graph.edges.length,
    nodes,
    edges: targetNodeId
      ? graph.edges.filter((e) => e.fromNode === targetNodeId || e.toNode === targetNodeId)
      : graph.edges,
  };

  if (opts?.maxBytes !== undefined) {
    return enforceMcpByteBudget(payload, opts.maxBytes, 'nodes');
  }
  return enforceMcpByteBudget(payload, DEFAULT_MCP_MAX_BYTES, 'nodes');
}

/**
 * Connect an open denovo.run tab to a local loopback `denovo-mcp` server via SSE.
 * Uses bounded exponential reconnect backoff (1s -> 15s) and handles single-tab `superseded` events cleanly.
 */
export function connectMcpLiveBridge(
  config: McpLiveBridgeConfig,
  callbacks: McpLiveBridgeCallbacks,
): McpLiveBridgeHandle {
  let closed = false;
  let es: EventSource | null = null;
  let reconnectTimer: ReturnType<typeof setTimeout> | null = null;
  let consecutiveFailures = 0;
  let everOpened = false;

  const BACKOFF_MS = [1000, 2000, 4000, 8000, 15000];

  const postBridge = async (path: string, body: Record<string, unknown>): Promise<void> => {
    if (closed) return;
    try {
      await fetch(`${config.bridgeOrigin}${path}`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Authorization: `Bearer ${config.token}`,
        },
        body: JSON.stringify(body),
      });
    } catch {
      /* ignore transient local loopback errors */
    }
  };

  const handleCommand = async (cmd: McpBridgeCommand) => {
    try {
      let result: Record<string, unknown>;
      if (cmd.type === 'set_workflow') {
        result = await callbacks.onSetWorkflow({ flow: cmd.flow, name: cmd.name });
      } else if (cmd.type === 'get_workflow') {
        result = await callbacks.onGetWorkflow({
          nodeId: cmd.nodeId,
          port: cmd.port,
          maxBytes: cmd.maxBytes,
        });
      } else if (cmd.type === 'run_workflow') {
        result = await callbacks.onRunWorkflow({
          runId: cmd.runId,
          flow: cmd.flow,
          bypassCache: cmd.bypassCache,
          upToNodeId: cmd.upToNodeId,
          waitMs: cmd.waitMs,
        });
      } else if (cmd.type === 'cancel_run') {
        result = await callbacks.onCancelRun();
      } else if (cmd.type === 'patch_node' && callbacks.onPatchNode) {
        result = await callbacks.onPatchNode(cmd);
      } else if (cmd.type === 'inspect_output' && callbacks.onInspectOutput) {
        result = await callbacks.onInspectOutput(cmd);
      } else if (cmd.type === 'focus_view' && callbacks.onFocusView) {
        result = await callbacks.onFocusView(cmd);
      } else if (cmd.type === 'save_snapshot' && callbacks.onSaveSnapshot) {
        result = await callbacks.onSaveSnapshot(cmd);
      } else {
        result = { ok: false, code: 'TAB_OUTDATED', error: 'Unsupported bridge command.' };
      }
      await postBridge('/mcp-bridge/reply', { cmdId: cmd.cmdId, ok: true, result });
    } catch (err) {
      await postBridge('/mcp-bridge/reply', {
        cmdId: cmd.cmdId,
        ok: false,
        error: err instanceof Error ? err.message : String(err),
      });
    }
  };

  const openStream = () => {
    if (closed) return;
    if (
      typeof window !== 'undefined' &&
      isSafariMixedContentBlocked(window.location.protocol, navigator.userAgent, config.bridgeOrigin)
    ) {
      closed = true;
      clearMcpLiveBridgeConfig();
      callbacks.onStatusChange?.(
        'blocked',
        'Safari blocks local HTTP bridges from https://denovo.run — open this link in Chrome or Edge instead.',
      );
      return;
    }
    callbacks.onStatusChange?.('connecting', config.bridgeOrigin);
    const streamUrl = `${config.bridgeOrigin}/mcp-bridge/events?tok=${encodeURIComponent(config.token)}&v=${MCP_BRIDGE_VERSION}`;
    es = new EventSource(streamUrl);
    es.onopen = () => {
      if (closed) return;
      everOpened = true;
      consecutiveFailures = 0;
      callbacks.onStatusChange?.('connected', config.bridgeOrigin);
    };
    es.onmessage = (ev) => {
      if (closed || typeof ev.data !== 'string') return;
      try {
        const parsed = JSON.parse(ev.data) as Record<string, unknown>;
        if (!parsed || typeof parsed !== 'object') return;
        if (parsed.type === 'superseded') {
          closed = true;
          if (reconnectTimer !== null) {
            clearTimeout(reconnectTimer);
            reconnectTimer = null;
          }
          es?.close();
          es = null;
          clearMcpLiveBridgeConfig();
          callbacks.onStatusChange?.(
            'superseded',
            typeof parsed.reason === 'string'
              ? parsed.reason
              : 'Another browser tab took over the denovo-mcp live bridge.',
          );
          return;
        }
        if (parsed.type === 'hello') {
          return;
        }
        if (typeof parsed.cmdId === 'string') {
          void handleCommand(parsed as unknown as McpBridgeCommand);
        }
      } catch {
        /* ignore malformed SSE frames */
      }
    };
    es.onerror = () => {
      if (closed) return;
      es?.close();
      es = null;
      consecutiveFailures += 1;
      const delayMs = BACKOFF_MS[Math.min(consecutiveFailures - 1, BACKOFF_MS.length - 1)];
      const detail =
        !everOpened && consecutiveFailures >= 3 && typeof window !== 'undefined' && window.location.protocol === 'https:'
          ? 'reconnecting… (verify denovo-mcp is running and Chrome/Edge allows local network access)'
          : 'reconnecting…';
      callbacks.onStatusChange?.('disconnected', detail);
      reconnectTimer = setTimeout(openStream, delayMs);
    };
  };

  openStream();

  return {
    config,
    pushState: (state) => postBridge('/mcp-bridge/state', state),
    pushProgress: (update) => postBridge('/mcp-bridge/progress', update as unknown as Record<string, unknown>),
    disconnect: (opts?: { clearPairing?: boolean }) => {
      closed = true;
      if (reconnectTimer !== null) {
        clearTimeout(reconnectTimer);
        reconnectTimer = null;
      }
      es?.close();
      es = null;
      if (opts?.clearPairing) {
        clearMcpLiveBridgeConfig();
      }
      callbacks.onStatusChange?.('disconnected');
    },
  };
}
