// Loopback Live Bridge connecting an open denovo.run browser tab to a local `denovo-mcp`
// stdio server (`?live=http://127.0.0.1:<port>#tok=<token>`).
//
// Security invariants:
// - Strictly opt-in: activates ONLY when `?live=` points to a loopback origin (`127.0.0.1` or `localhost`)
//   AND a non-empty `#tok=` pairing token is provided in the URL fragment.
// - Never connects to remote hosts; never sends raw PDB/mmCIF coordinate dumps in MCP summaries.
// - Never bypasses the `code-transform` ScriptReviewPanel trust gate when `run_workflow` is requested.

import type {
  CanonicalArtifact,
  DesignabilityMetrics,
  FoldedStructure,
  MutationMatrixArtifact,
  NodeProgressEvent,
  PropertyTableArtifact,
  ResidueTrackArtifact,
  SequenceSet,
  StructureArtifact,
  WorkflowGraph,
} from './types';

export interface McpLiveBridgeConfig {
  bridgeOrigin: string;
  token: string;
}

export type McpBridgeCommand =
  | { type: 'set_workflow'; cmdId: string; flow: string; name?: string }
  | { type: 'get_workflow'; cmdId: string }
  | { type: 'run_workflow'; cmdId: string; flow?: string; bypassCache?: boolean; upToNodeId?: string }
  | { type: 'cancel_run'; cmdId: string };

export interface McpLiveBridgeCallbacks {
  onStatusChange?: (status: 'connecting' | 'connected' | 'disconnected' | 'blocked', detail?: string) => void;
  onSetWorkflow: (cmd: { flow: string; name?: string }) => Promise<Record<string, unknown>>;
  onGetWorkflow: () => Promise<Record<string, unknown>>;
  onRunWorkflow: (cmd: {
    flow?: string;
    bypassCache?: boolean;
    upToNodeId?: string;
  }) => Promise<Record<string, unknown>>;
  onCancelRun: () => Promise<Record<string, unknown>>;
}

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

export interface McpLiveBridgeHandle {
  readonly config: McpLiveBridgeConfig;
  pushState: (state: Record<string, unknown>) => Promise<void>;
  disconnect: () => void;
}

const LOOPBACK_HOSTS = new Set(['127.0.0.1', 'localhost', '[::1]']);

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

  let parsed: URL;
  try {
    parsed = new URL(rawLive);
  } catch {
    return null;
  }
  if (parsed.protocol !== 'http:') return null;
  if (!LOOPBACK_HOSTS.has(parsed.hostname.toLowerCase())) return null;
  if (parsed.username || parsed.password) return null;

  const cleanHash = hash.replace(/^#/, '').trim();
  let token = '';
  if (cleanHash.startsWith('tok=')) {
    token = cleanHash.slice(4).split('&')[0]?.trim() ?? '';
  } else if (cleanHash.includes('=')) {
    token = new URLSearchParams(cleanHash).get('tok')?.trim() ?? '';
  }
  if (!token || token.length < 12 || token.length > 128 || /[^A-Za-z0-9_-]/.test(token)) {
    return null;
  }

  return {
    bridgeOrigin: parsed.origin,
    token,
  };
}

function roundNum(v: unknown, decimals = 3): number | null {
  if (typeof v !== 'number' || !Number.isFinite(v)) return null;
  const f = 10 ** decimals;
  return Math.round(v * f) / f;
}

/**
 * Progressive-disclosure artifact summarizer for MCP agents: returns compact quantitative
 * metrics and sequence strings, NEVER raw PDB/mmCIF coordinate blocks or full PAE matrices.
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
      sequencePreview: s.sequence.length > 120 ? `${s.sequence.slice(0, 120)}…` : s.sequence,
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
    return {
      kind: s.kind,
      id: s.id,
      sourceModelId: s.sourceModelId,
      count: s.candidates.length,
      candidates: s.candidates.slice(0, 16).map((c, idx) => ({
        index: idx,
        id: c.id,
        length: c.sequence.length,
        sequence: c.sequence,
        score: roundNum(c.score, 4),
        globalScore: roundNum(c.globalScore, 4),
      })),
      ...(s.candidates.length > 16 ? { truncated: s.candidates.length - 16 } : {}),
    };
  }

  if (artifact.kind === 'FoldedStructure') {
    const f = artifact as FoldedStructure;
    return {
      kind: f.kind,
      id: f.id,
      count: f.folds.length,
      folds: f.folds.slice(0, 16).map((cand, idx) => ({
        index: idx,
        sequenceId: cand.sequenceId,
        length: cand.sequence.length,
        sequence: cand.sequence.length > 160 ? `${cand.sequence.slice(0, 160)}…` : cand.sequence,
        meanPlddt: roundNum(cand.meanPlddt, 2),
        ptm: roundNum(cand.ptm, 4),
        ...(cand.ptmRna !== undefined && cand.ptmRna !== null ? { ptmRna: roundNum(cand.ptmRna, 4) } : {}),
        iptm: roundNum(cand.iptm, 4),
        ipsae: roundNum(cand.ipsae, 4),
        executionTier: cand.provenance?.executionTier,
      })),
      ...(f.folds.length > 16 ? { truncated: f.folds.length - 16 } : {}),
    };
  }

  if (artifact.kind === 'DesignabilityMetrics') {
    const m = artifact as DesignabilityMetrics;
    return {
      kind: m.kind,
      id: m.id,
      rowCount: m.rows.length,
      passRate: roundNum(m.passRate, 4),
      best: m.best
        ? {
            sequenceId: m.best.sequenceId,
            sequence: m.best.sequence,
            scRmsd: roundNum(m.best.scRmsd, 3),
            scTm: roundNum(m.best.scTm, 4),
            meanPlddt: roundNum(m.best.meanPlddt, 2),
            ptm: roundNum(m.best.ptm, 4),
            iptm: roundNum(m.best.iptm, 4),
            ipsae: roundNum(m.best.ipsae, 4),
            designable: m.best.designable,
          }
        : null,
      rows: m.rows.slice(0, 16).map((r) => ({
        sequenceId: r.sequenceId,
        scRmsd: roundNum(r.scRmsd, 3),
        scTm: roundNum(r.scTm, 4),
        meanPlddt: roundNum(r.meanPlddt, 2),
        ptm: roundNum(r.ptm, 4),
        iptm: roundNum(r.iptm, 4),
        ipsae: roundNum(r.ipsae, 4),
        designable: r.designable,
      })),
      ...(m.rows.length > 16 ? { truncated: m.rows.length - 16 } : {}),
    };
  }

  if (artifact.kind === 'ResidueTrack') {
    const t = artifact as ResidueTrackArtifact;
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
          }
        : undefined,
    };
  }

  if (artifact.kind === 'MutationMatrix') {
    const mm = artifact as MutationMatrixArtifact;
    return {
      kind: mm.kind,
      id: mm.id,
      label: mm.label,
      metric: mm.metric,
      direction: mm.direction,
      unit: mm.unit,
      length: mm.residues.length,
    };
  }

  if (artifact.kind === 'PropertyTable') {
    const pt = artifact as PropertyTableArtifact;
    return {
      kind: pt.kind,
      id: pt.id,
      label: pt.label,
      entityKind: pt.entityKind,
      rowCount: pt.rows.length,
      columnCount: pt.columns.length,
      columns: pt.columns.slice(0, 12).map((c) => c.key),
      rows: pt.rows.slice(0, 8).map((r) => ({
        id: r.id,
        label: r.label,
        input: r.input,
        values: Object.fromEntries(
          Object.entries(r.values)
            .slice(0, 12)
            .map(([k, v]) => [k, v === null ? null : roundNum(v, 4)]),
        ),
      })),
      ...(pt.rows.length > 8 ? { truncatedRows: pt.rows.length - 8 } : {}),
    };
  }

  return {
    kind: (artifact as { kind?: string }).kind ?? 'Unknown',
    id: (artifact as { id?: string }).id ?? '',
  };
}

export function summarizeWorkflowResultsForMcp(
  graph: WorkflowGraph,
  outputsByNode: Record<string, Record<string, CanonicalArtifact>>,
  nodeStates: Record<string, NodeProgressEvent>,
): Record<string, unknown> {
  const nodes = graph.nodes.map((n) => {
    const st = nodeStates[n.id];
    const outs = outputsByNode[n.id];
    const summarizedPorts: Record<string, unknown> = {};
    if (outs) {
      for (const [port, art] of Object.entries(outs)) {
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

  return {
    graphId: graph.id,
    name: graph.name,
    nodeCount: graph.nodes.length,
    edgeCount: graph.edges.length,
    nodes,
    edges: graph.edges,
  };
}

/**
 * Connect an open denovo.run tab to a local loopback `denovo-mcp` server via SSE.
 */
export function connectMcpLiveBridge(
  config: McpLiveBridgeConfig,
  callbacks: McpLiveBridgeCallbacks,
): McpLiveBridgeHandle {
  let closed = false;
  let es: EventSource | null = null;
  let reconnectTimer: ReturnType<typeof setTimeout> | null = null;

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
        result = await callbacks.onGetWorkflow();
      } else if (cmd.type === 'run_workflow') {
        result = await callbacks.onRunWorkflow({
          flow: cmd.flow,
          bypassCache: cmd.bypassCache,
          upToNodeId: cmd.upToNodeId,
        });
      } else if (cmd.type === 'cancel_run') {
        result = await callbacks.onCancelRun();
      } else {
        result = { ok: false, error: 'Unsupported bridge command.' };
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
      callbacks.onStatusChange?.(
        'blocked',
        'Safari blocks local HTTP bridges from https://denovo.run — open this link in Chrome instead.',
      );
      return;
    }
    callbacks.onStatusChange?.('connecting', config.bridgeOrigin);
    const streamUrl = `${config.bridgeOrigin}/mcp-bridge/events?tok=${encodeURIComponent(config.token)}`;
    let everOpened = false;
    let fastFails = 0;
    const startedAt = Date.now();
    es = new EventSource(streamUrl);
    es.onopen = () => {
      if (closed) return;
      everOpened = true;
      callbacks.onStatusChange?.('connected', config.bridgeOrigin);
    };
    es.onmessage = (ev) => {
      if (closed || typeof ev.data !== 'string') return;
      try {
        const parsed = JSON.parse(ev.data) as McpBridgeCommand;
        if (parsed && typeof parsed === 'object' && typeof parsed.cmdId === 'string') {
          void handleCommand(parsed);
        }
      } catch {
        /* ignore malformed SSE frames */
      }
    };
    es.onerror = () => {
      if (closed) return;
      es?.close();
      es = null;
      if (!everOpened && Date.now() - startedAt < 1500) {
        fastFails += 1;
        if (fastFails >= 1 && typeof window !== 'undefined' && window.location.protocol === 'https:') {
          closed = true;
          callbacks.onStatusChange?.(
            'blocked',
            'Browser blocked local HTTP bridge (or denovo-mcp is not running) — open in Chrome and verify denovo-mcp is active.',
          );
          return;
        }
      }
      callbacks.onStatusChange?.('disconnected', 'reconnecting…');
      reconnectTimer = setTimeout(openStream, 2000);
    };
  };

  openStream();

  return {
    config,
    pushState: (state) => postBridge('/mcp-bridge/state', state),
    disconnect: () => {
      closed = true;
      if (reconnectTimer !== null) {
        clearTimeout(reconnectTimer);
        reconnectTimer = null;
      }
      es?.close();
      es = null;
      callbacks.onStatusChange?.('disconnected');
    },
  };
}
