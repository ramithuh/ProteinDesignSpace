import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';
import {
  MCP_BRIDGE_VERSION,
  applyMcpGraphPatch,
  computeGraphRev,
  inspectArtifactForMcp,
  isSafariMixedContentBlocked,
  parseMcpLiveBridgeConfig,
  stripMcpLiveParamsFromUrl,
  summarizeArtifactForMcp,
  summarizeWorkflowResultsForMcp,
} from '$lib/engine/mcp-live-bridge';
import { ScriptTrustStore, computeScriptSha256 } from '$lib/sandbox/trust-store';
import { createDenovoMcpBridge } from '../../../../server/denovo-mcp.mjs';
import type {
  CanonicalArtifact,
  FoldedStructure,
  MutationMatrixArtifact,
  PropertyTableArtifact,
  ResidueTrackArtifact,
  SequenceEmbeddingArtifact,
  SequenceSet,
  WorkflowGraph,
} from '$lib/engine/types';

async function readNextSseJson(
  reader: ReadableStreamDefaultReader<Uint8Array>,
  predicate: (obj: Record<string, unknown>) => boolean,
  existingBuf = '',
): Promise<{ msg: Record<string, unknown>; rest: string }> {
  const decoder = new TextDecoder();
  let buf = existingBuf;
  for (;;) {
    let idx = buf.indexOf('\n\n');
    while (idx >= 0) {
      const frame = buf.slice(0, idx);
      buf = buf.slice(idx + 2);
      for (const line of frame.split('\n')) {
        if (line.startsWith('data:')) {
          const parsed = JSON.parse(line.slice(5).trim()) as Record<string, unknown>;
          if (predicate(parsed)) return { msg: parsed, rest: buf };
        }
      }
      idx = buf.indexOf('\n\n');
    }
    const { value, done } = await reader.read();
    if (done) throw new Error('SSE stream ended before expected message.');
    buf += decoder.decode(value, { stream: true });
  }
}

describe('mcp-live-bridge: URL parser, hash preservation, graph patch & trust invariant', () => {
  it('accepts strictly loopback ?live= + valid #tok= and strips ONLY live & tok from URL', () => {
    expect(
      parseMcpLiveBridgeConfig('?live=http%3A%2F%2F127.0.0.1%3A8795', '#tok=abcDEF1234567890'),
    ).toEqual({
      bridgeOrigin: 'http://127.0.0.1:8795',
      token: 'abcDEF1234567890',
    });

    expect(
      parseMcpLiveBridgeConfig('?live=http://localhost:8795', '#k=keepKey123&tok=abcDEF1234567890'),
    ).toEqual({
      bridgeOrigin: 'http://localhost:8795',
      token: 'abcDEF1234567890',
    });

    // Preserve non-tok hash params and non-live query params
    expect(
      stripMcpLiveParamsFromUrl('/', '?s=sess123&live=http://127.0.0.1:8795', '#k=myKey&tok=abcDEF1234567890'),
    ).toBe('/?s=sess123#k=myKey');
    expect(
      stripMcpLiveParamsFromUrl('/', '?live=http://127.0.0.1:8795', '#tok=abcDEF1234567890'),
    ).toBe('/');

    // Reject remote hosts, https, missing/short token
    expect(parseMcpLiveBridgeConfig('?live=https://evil.example:8795', '#tok=abcDEF1234567890')).toBeNull();
    expect(parseMcpLiveBridgeConfig('?live=http://192.168.1.5:8795', '#tok=abcDEF1234567890')).toBeNull();
    expect(parseMcpLiveBridgeConfig('?live=http://127.0.0.1:8795', '#tok=short')).toBeNull();
    expect(parseMcpLiveBridgeConfig('?live=http://127.0.0.1:8795', '')).toBeNull();

    // Safari mixed-content detection (fail-fast instead of endless orange dot)
    const safariUa =
      'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.2 Safari/605.1.15';
    const chromeUa =
      'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/134.0.0.0 Safari/537.36';
    expect(isSafariMixedContentBlocked('https:', safariUa, 'http://127.0.0.1:8795')).toBe(true);
    expect(isSafariMixedContentBlocked('http:', safariUa, 'http://127.0.0.1:8795')).toBe(false);
    expect(isSafariMixedContentBlocked('https:', chromeUa, 'http://127.0.0.1:8795')).toBe(false);
  });

  it('patches nodes with expectedGraphRev concurrency lock and NEVER auto-trusts code-transform scripts', () => {
    const originalCode = 'export default ({ sequences }) => ({ sequences });';
    const patchedCode = 'export default ({ sequences }) => ({ sequences, extra: 1 });';
    const trustStore = new ScriptTrustStore();
    trustStore.trustSession(computeScriptSha256(originalCode), { nodeId: 'ct_1', code: originalCode });
    expect(trustStore.isTrusted(computeScriptSha256(originalCode))).toBe(true);

    const graph: WorkflowGraph = {
      id: 'g-patch',
      name: 'Patch Test',
      description: '',
      nodes: [
        { id: 's1', adapterId: 'sequence-input', label: 'Seq', params: { sequence: 'ACDEFGHIK' } },
        { id: 'ct_1', adapterId: 'code-transform', label: 'Script', params: { code: originalCode, mode: 'sequence' } },
      ],
      edges: [{ fromNode: 's1', fromPort: 'sequences', toNode: 'ct_1', toPort: 'sequences' }],
    };

    const rev0 = computeGraphRev(graph);

    // Wrong expectedGraphRev -> REV_CONFLICT
    const conflict = applyMcpGraphPatch(graph, {
      nodeId: 'ct_1',
      params: { code: patchedCode },
      expectedGraphRev: 'rev_stale',
    });
    expect(conflict.ok).toBe(false);
    if (!conflict.ok) {
      expect(conflict.code).toBe('REV_CONFLICT');
      expect(conflict.graphRev).toBe(rev0);
    }

    // Valid patch updates code, advances graphRev, invalidates ct_1, and leaves new hash UNTRUSTED
    const patched = applyMcpGraphPatch(graph, {
      nodeId: 'ct_1',
      params: { code: patchedCode },
      expectedGraphRev: rev0,
    });
    expect(patched.ok).toBe(true);
    if (patched.ok) {
      expect(patched.graphRev).not.toBe(rev0);
      expect(patched.changed).toContain('code');
      expect(patched.invalidated).toContain('ct_1');
      const newCode = String(patched.nextGraph.nodes.find((n) => n.id === 'ct_1')?.params.code ?? '');
      expect(newCode).toBe(patchedCode);
      expect(trustStore.isTrusted(computeScriptSha256(newCode))).toBe(false);
    }
  });
});

describe('mcp-live-bridge: generalized denovo_inspect_output across all artifact kinds', () => {
  it('inspects PropertyTable (ADMET-AI) with category/column filters and strict byte cap', () => {
    const columns = Array.from({ length: 41 }, (_, i) => ({
      key: i < 10 ? `Tox_${i}` : i < 20 ? `Abs_${i}` : `Phys_${i}`,
      label: `Endpoint ${i}`,
      category: i < 10 ? 'Toxicity' : i < 20 ? 'Absorption' : 'Physicochemical',
      type: (i < 31 ? 'classification' : 'regression') as 'classification' | 'regression',
      ...(i >= 31 ? { units: 'logS' } : {}),
    }));
    const rows = Array.from({ length: 12 }, (_, r) => ({
      id: `mol_${r}`,
      label: `Compound ${r}`,
      input: `CC(=O)Oc1ccccc1C(=O)O_${r}`,
      values: Object.fromEntries(columns.map((c, idx) => [c.key, (r + 1) * 0.01 + idx * 0.001])),
    }));
    const table: PropertyTableArtifact = {
      kind: 'PropertyTable',
      id: 'pt-1',
      label: 'ADMET-AI',
      sourceModelId: 'admet-ai',
      entityKind: 'small-molecule',
      columns,
      rows,
    };

    const summary = summarizeArtifactForMcp(table) as {
      categories: string[];
      truncated?: { omitted: number; next: string };
    };
    expect(summary.categories).toEqual(['Toxicity', 'Absorption', 'Physicochemical']);
    expect(summary.truncated?.omitted).toBeGreaterThan(0);
    expect(typeof summary.truncated?.next).toBe('string');

    const toxInspected = inspectArtifactForMcp(table, {
      category: 'Toxicity',
      rowLimit: 3,
      maxBytes: 4000,
    }) as {
      columns: Array<{ key: string; category?: string }>;
      rows: Array<{ id: string; values: Record<string, number | null> }>;
      truncated?: { omitted: number; next: string };
    };
    expect(toxInspected.columns.every((c) => c.category === 'Toxicity')).toBe(true);
    expect(toxInspected.rows.length).toBe(3);
    expect(Object.keys(toxInspected.rows[0].values).length).toBe(10);
    expect(Buffer.byteLength(JSON.stringify(toxInspected), 'utf8')).toBeLessThanOrEqual(4000);
    expect(toxInspected.truncated?.omitted).toBe(9);
  });

  it('inspects MutationMatrix (StaB-ddG / ThermoMPNN) with topFavorable, topUnfavorable, and queried mutations', () => {
    const alphabet = 'ACDEFGHIKLMNPQRSTVWY';
    const values = new Float32Array(3 * 20).fill(0.5);
    // Position 0 (M, id A1): M->A is -2.4 kcal/mol (most stabilizing), M->P is +3.8 (most destabilizing)
    values[0 * 20 + 0] = -2.4;
    values[0 * 20 + 12] = 3.8;
    // Position 1 (K, id A2): K->E is -1.9
    values[1 * 20 + 3] = -1.9;

    const mm: MutationMatrixArtifact = {
      kind: 'MutationMatrix',
      id: 'mm-1',
      label: 'StaB-ddG',
      sourceModelId: 'stab-ddg',
      metric: 'ddg-kcal-mol',
      unit: 'kcal/mol',
      direction: 'lower-is-better',
      residues: 'MKA',
      residueIds: ['A1', 'A2', 'A3'],
      alphabet,
      values,
    };

    const inspected = inspectArtifactForMcp(mm, {
      topK: 2,
      mutations: ['MA1A', 'KA2E', 'ZZ99X'],
      residueRange: [1, 2],
    }) as {
      topFavorable: Array<{ mutation: string; score: number }>;
      topUnfavorable: Array<{ mutation: string; score: number }>;
      queriedMutations: Array<{ mutation: string; score: number | null; found: boolean }>;
      residueSlice: { positions: Array<{ residueId: string; bestMut: string }> };
    };

    expect(inspected.topFavorable[0]).toMatchObject({ mutation: 'MA1A', score: -2.4 });
    expect(inspected.topFavorable[1]).toMatchObject({ mutation: 'KA2E', score: -1.9 });
    expect(inspected.topUnfavorable[0]).toMatchObject({ mutation: 'MA1P', score: 3.8 });
    expect(inspected.queriedMutations[0]).toEqual({ mutation: 'MA1A', score: -2.4, found: true });
    expect(inspected.queriedMutations[1]).toEqual({ mutation: 'KA2E', score: -1.9, found: true });
    expect(inspected.queriedMutations[2].found).toBe(false);
    expect(inspected.residueSlice.positions[0].bestMut).toBe('MA1A');
  });

  it('inspects ResidueTrack (PALM) with peaks, threshold spans, and residueRange slice', () => {
    const track: ResidueTrackArtifact = {
      kind: 'ResidueTrack',
      id: 'rt-1',
      label: 'PALM Amyloid',
      sourceModelId: 'palm',
      quantity: 'amyloid-prob',
      threshold: 0.5,
      residues: 'ACDEFGHIKL',
      values: new Float32Array([0.1, 0.2, 0.8, 0.92, 0.75, 0.1, 0.1, 0.65, 0.7, 0.1]),
      summary: { mean: 0.442, min: 0.1, max: 0.92 },
    };

    const inspected = inspectArtifactForMcp(track, {
      topK: 3,
      residueRange: [3, 5],
    }) as {
      peaks: Array<{ index: number; value: number }>;
      spans: Array<{ start: number; end: number; max: number }>;
      residueSlice: { items: Array<{ index: number; aa: string; value: number }> };
    };
    expect(inspected.peaks[0]).toMatchObject({ index: 4, value: 0.92 });
    expect(inspected.spans[0]).toMatchObject({ start: 3, end: 5, max: 0.92 });
    expect(inspected.spans[1]).toMatchObject({ start: 8, end: 9, max: 0.7 });
    expect(inspected.residueSlice.items.length).toBe(3);
  });

  it('inspects FoldedStructure with pLDDT quantiles, low-confidence spans, interface contacts & ZERO pdbText leak', () => {
    const fold: FoldedStructure = {
      kind: 'FoldedStructure',
      id: 'fold-1',
      parentStructureId: 'seq-1',
      folds: [
        {
          sequenceId: 'cand-0',
          sequence: 'ACDEGGGG',
          foldModelId: 'nucleo1',
          pdbText: 'ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 90.00           C\nEND\n',
          // Chain A (4 res near origin), Chain B (4 res 5 Å away -> interface contact!)
          caCoords: new Float32Array([
            0, 0, 0, 3.8, 0, 0, 7.6, 0, 0, 11.4, 0, 0,
            0, 5, 0, 3.8, 5, 0, 7.6, 5, 0, 11.4, 5, 0,
          ]),
          plddt: new Float32Array([92, 90, 55, 52, 88, 86, 84, 82]),
          meanPlddt: 74.875,
          ptm: 0.78,
          ptmRna: 0.64,
          iptm: 0.71,
          chainLengths: [4, 4],
          chainIds: ['A', 'B'],
          chainKinds: ['protein', 'rna'],
          elapsedMs: 420,
        },
      ],
    };

    const spansView = inspectArtifactForMcp(fold, { detail: 'spans', residueRange: [2, 4] }) as {
      metrics: { ptmRna: number };
      plddt: { p50: number };
      lowConfidenceSpans: Array<{ chain: string; start: number; end: number }>;
      residueSlice: { items: Array<{ index: number; plddt: number }> };
    };
    const jsonStr = JSON.stringify(spansView);
    expect(jsonStr).not.toContain('ATOM      1');
    expect(spansView.metrics.ptmRna).toBe(0.64);
    expect(spansView.plddt.p50).toBeGreaterThan(50);
    expect(spansView.lowConfidenceSpans[0]).toMatchObject({ chain: 'A', start: 3, end: 4 });
    expect(spansView.residueSlice.items.length).toBe(3);

    const ifaceView = inspectArtifactForMcp(fold, { detail: 'interface' }) as {
      interface: { pairs: Array<{ a: string; b: string; contacts: number }> };
    };
    expect(ifaceView.interface.pairs[0]).toMatchObject({ a: 'A', b: 'B' });
    expect(ifaceView.interface.pairs[0].contacts).toBeGreaterThan(0);

    // SequenceEmbedding summary does not dump raw Float32Array
    const emb: SequenceEmbeddingArtifact = {
      kind: 'SequenceEmbedding',
      id: 'emb-1',
      sourceModelId: 'ablang2',
      sequence: 'EVQLVESGGGLVQ',
      dim: 480,
      pooled: new Float32Array(480).fill(0.1),
      pseudoPerplexity: 4.2,
    };
    const embOut = inspectArtifactForMcp(emb) as { dim: number; pooledNorm: number; pooledPreview: number[] };
    expect(embOut.dim).toBe(480);
    expect(embOut.pooledNorm).toBeGreaterThan(2);
    expect(embOut.pooledPreview.length).toBe(12);
  });

  it('summarizes workflow outputs with graphRev and no raw PDB leak', () => {
    const graph: WorkflowGraph = {
      id: 'g1',
      name: 'Test',
      description: '',
      nodes: [{ id: 's1', adapterId: 'sequence-input', label: 'Seq', params: {} }],
      edges: [],
    };
    const seqOut: SequenceSet = {
      kind: 'SequenceSet',
      id: 'seq-1',
      parentStructureId: 'none',
      sourceModelId: 'sequence-input',
      candidates: [
        {
          id: 'c0',
          sequence: 'ACDEFGHIKLMNPQRSTVWY',
          score: -1.23456,
          globalScore: -1.11111,
          sourceModelId: 'sequence-input',
        },
      ],
    };
    const outputs: Record<string, Record<string, CanonicalArtifact>> = {
      s1: { sequences: seqOut },
    };
    const summary = summarizeWorkflowResultsForMcp(graph, outputs, {});
    expect(typeof summary.graphRev).toBe('string');
    const json = JSON.stringify(summary);
    expect(json).toContain('ACDEFGHIKLMNPQRSTVWY');
    expect(json).toContain('-1.2346');
  });
});

describe('denovo-mcp: protocol hardening, all 11 tools, P0/P1 invariants & single active tab', () => {
  let activeBridge: ReturnType<typeof createDenovoMcpBridge> | null = null;

  afterEach(async () => {
    if (activeBridge) {
      await activeBridge.close();
      activeBridge = null;
    }
  });

  it('keeps server/denovo-mcp.mjs and web/static/denovo-mcp.mjs byte-identical', () => {
    const repoRoot = resolve(import.meta.dirname, '../../../..');
    const serverBytes = readFileSync(resolve(repoRoot, 'server/denovo-mcp.mjs'));
    const staticBytes = readFileSync(resolve(repoRoot, 'web/static/denovo-mcp.mjs'));
    expect(serverBytes.equals(staticBytes)).toBe(true);
  });

  it('enforces protocol version negotiation, instructions, annotations, 11 tools, compact JSON, Origin/Host lock & /health', async () => {
    const notifications: Array<Record<string, unknown>> = [];
    const bridge = createDenovoMcpBridge({
      port: 0,
      token: 'test-bridge-token-0123456789',
      onNotification: (n: Record<string, unknown>) => notifications.push(n),
      validateFlow: async (flow: string) => ({
        ok: true,
        url: `https://denovo.run/?flow=${encodeURIComponent(flow)}`,
        shortUrl: 'https://denovo.run/?g=abc',
        nodes: [{ id: 'n1', adapter: 'sequence-input' }],
        edges: [],
        errors: [],
      }),
      loadCatalog: async () =>
        '## URL Syntax (?flow=)\nfoo -> bar\n## Live Model Catalog\n### `admet-ai` (ADMET-AI)\n41 endpoints\n### `stab-ddg` (StaB-ddG)\nddg predictions\n',
    });
    activeBridge = bridge;
    const urls = await bridge.listen();

    // 1. Protocol version negotiation allowlist + instructions
    const initKnown = await bridge.handleJsonRpcMessage({
      jsonrpc: '2.0',
      id: 1,
      method: 'initialize',
      params: { protocolVersion: '2024-11-05' },
    });
    expect(initKnown?.result?.protocolVersion).toBe('2024-11-05');
    expect(initKnown?.result?.serverInfo?.name).toBe('denovo-mcp');
    expect(typeof initKnown?.result?.instructions).toBe('string');

    const initUnknown = await bridge.handleJsonRpcMessage({
      jsonrpc: '2.0',
      id: 2,
      method: 'initialize',
      params: { protocolVersion: '2099-01-01' },
    });
    expect(initUnknown?.result?.protocolVersion).toBe('2025-03-26');

    // 2. All 11 tools with annotations and additionalProperties: false
    const listResp = await bridge.handleJsonRpcMessage({
      jsonrpc: '2.0',
      id: 3,
      method: 'tools/list',
    });
    const tools = listResp?.result?.tools as Array<{
      name: string;
      annotations?: Record<string, boolean>;
      inputSchema: { additionalProperties?: boolean };
    }>;
    expect(tools.length).toBe(11);
    const expectedNames = [
      'denovo_get_live_url',
      'denovo_list_blocks',
      'denovo_validate_workflow',
      'denovo_set_workflow',
      'denovo_get_workflow',
      'denovo_run_workflow',
      'denovo_cancel_run',
      'denovo_patch_node',
      'denovo_inspect_output',
      'denovo_focus_view',
      'denovo_save_snapshot',
    ];
    for (const expectedName of expectedNames) {
      const t = tools.find((x) => x.name === expectedName);
      expect(t, `Missing tool ${expectedName}`).toBeDefined();
      expect(t?.annotations).toBeDefined();
      expect(t?.inputSchema?.additionalProperties).toBe(false);
    }

    // 3. Unknown tool -> JSON-RPC -32602; unknown arg -> INVALID_ARGS with isError: true
    const unknownTool = await bridge.handleJsonRpcMessage({
      jsonrpc: '2.0',
      id: 4,
      method: 'tools/call',
      params: { name: 'denovo_nonexistent', arguments: {} },
    });
    expect(unknownTool?.error?.code).toBe(-32602);

    const badArgResp = await bridge.handleJsonRpcMessage({
      jsonrpc: '2.0',
      id: 5,
      method: 'tools/call',
      params: { name: 'denovo_run_workflow', arguments: { waitSeconds: 999 } },
    });
    expect(badArgResp?.result?.isError).toBe(true);
    const badArgText = badArgResp?.result?.content?.[0]?.text as string;
    expect(badArgText).not.toContain('\n  '); // Compact JSON
    expect(JSON.parse(badArgText).code).toBe('INVALID_ARGS');

    // 4. denovo_get_live_url has NO stale latestState; denovo_list_blocks returns compact index & block lookup
    const liveUrlData = await bridge.callTool('denovo_get_live_url', {});
    expect(liveUrlData.ok).toBe(true);
    expect(liveUrlData.bridgeVersion).toBe(MCP_BRIDGE_VERSION);
    expect('latestState' in liveUrlData).toBe(false);

    const indexRes = await bridge.callTool('denovo_list_blocks', {});
    expect(indexRes.mode).toBe('index');
    expect(indexRes.blocks.length).toBe(2);

    const blockRes = await bridge.callTool('denovo_list_blocks', { block: 'admet-ai' });
    expect(blockRes.mode).toBe('block');
    expect(blockRes.content).toContain('41 endpoints');

    // 5. GET /health zero-token probe + Origin 403 enforcement
    const healthRes = await fetch(`${urls.bridgeOrigin}/health`);
    expect(healthRes.status).toBe(200);
    const healthJson = (await healthRes.json()) as Record<string, unknown>;
    expect(healthJson.ok).toBe(true);
    expect(healthJson.bridgeVersion).toBe(MCP_BRIDGE_VERSION);
    expect(JSON.stringify(healthJson)).not.toContain(urls.token);

    const okPreflight = await fetch(`${urls.bridgeOrigin}/mcp-bridge/reply`, {
      method: 'OPTIONS',
      headers: { Origin: 'https://denovo.run' },
    });
    expect(okPreflight.status).toBe(204);
    expect(okPreflight.headers.get('access-control-allow-origin')).toBe('https://denovo.run');
    expect(okPreflight.headers.get('access-control-allow-private-network')).toBe('true');

    const badOrigin = await fetch(`${urls.bridgeOrigin}/mcp-bridge/reply`, {
      method: 'OPTIONS',
      headers: { Origin: 'https://evil.example' },
    });
    expect(badOrigin.status).toBe(403);
    expect(badOrigin.headers.get('access-control-allow-origin')).toBeNull();

    // 6. Wrong token rejected with 401
    const unauthEvents = await fetch(`${urls.bridgeOrigin}/mcp-bridge/events?tok=wrong`);
    expect(unauthEvents.status).toBe(401);
  });

  it('verifies P0-1/P0-2 pause & failure codes, P0-3 async waitSeconds + progress + cancel, P1-2 single active tab, and 4 surgical verbs', async () => {
    const notifications: Array<Record<string, unknown>> = [];
    const bridge = createDenovoMcpBridge({
      port: 0,
      token: 'test-bridge-token-9876543210',
      onNotification: (n: Record<string, unknown>) => notifications.push(n),
      validateFlow: async (flow: string) => ({
        ok: true,
        url: `https://denovo.run/?flow=${encodeURIComponent(flow)}`,
        shortUrl: 'https://denovo.run/?g=xyz',
        nodes: [{ id: 'n1', adapter: 'sequence-input' }],
        edges: [],
        errors: [],
      }),
    });
    activeBridge = bridge;
    const urls = await bridge.listen();

    const postReply = (cmdId: string, result: Record<string, unknown>) =>
      fetch(`${urls.bridgeOrigin}/mcp-bridge/reply`, {
        method: 'POST',
        headers: { Authorization: `Bearer ${urls.token}`, 'Content-Type': 'application/json' },
        body: JSON.stringify({ cmdId, ok: true, result }),
      });

    // Connect Tab 1
    const sse1Abort = new AbortController();
    const sse1Res = await fetch(
      `${urls.bridgeOrigin}/mcp-bridge/events?tok=${encodeURIComponent(urls.token)}`,
      { signal: sse1Abort.signal },
    );
    const reader1 = sse1Res.body!.getReader();
    const hello1 = await readNextSseJson(reader1, (m) => m.type === 'hello');
    expect(hello1.msg.bridgeVersion).toBe(MCP_BRIDGE_VERSION);
    expect(bridge.getConnectedTabCount()).toBe(1);

    // Connect Tab 2 -> Tab 1 MUST receive superseded event and single active tab count stays 1
    const sse2Abort = new AbortController();
    const sse2Res = await fetch(
      `${urls.bridgeOrigin}/mcp-bridge/events?tok=${encodeURIComponent(urls.token)}`,
      { signal: sse2Abort.signal },
    );
    const reader2 = sse2Res.body!.getReader();
    const hello2 = await readNextSseJson(reader2, (m) => m.type === 'hello');
    expect(hello2.msg.bridgeVersion).toBe(MCP_BRIDGE_VERSION);

    const sup1 = await readNextSseJson(reader1, (m) => m.type === 'superseded', hello1.rest);
    expect(sup1.msg.type).toBe('superseded');
    expect(bridge.getConnectedTabCount()).toBe(1);
    sse1Abort.abort();
    await reader1.cancel().catch(() => {});

    let buf2 = hello2.rest;

    // P0-1 & P0-2: AWAITING_USER_CONSENT returns ok: false, code: 'AWAITING_USER_CONSENT', isError: false
    const consentCallPromise = bridge.handleJsonRpcMessage({
      jsonrpc: '2.0',
      id: 10,
      method: 'tools/call',
      params: { name: 'denovo_run_workflow', arguments: { flow: 'seq(sequence=ACDEF) -> af2(msaMode=mmseqs2)', waitSeconds: 5 } },
    });
    const cmdConsent = await readNextSseJson(reader2, (m) => m.type === 'run_workflow', buf2);
    buf2 = cmdConsent.rest;
    await postReply(String(cmdConsent.msg.cmdId), {
      ok: false,
      status: 'awaiting_user',
      code: 'AWAITING_USER_CONSENT',
      reasons: ['Remote MSA sequence transfer to api.colabfold.com requires user consent.'],
      error: 'Run paused for user confirmation in the browser.',
    });
    const consentResp = await consentCallPromise;
    expect(consentResp?.result?.isError).toBe(false);
    const consentBody = JSON.parse(consentResp?.result?.content?.[0]?.text as string);
    expect(consentBody.ok).toBe(false);
    expect(consentBody.code).toBe('AWAITING_USER_CONSENT');
    expect(consentBody.reasons[0]).toContain('api.colabfold.com');

    // P0-2: RUN_FAILED returns ok: false, code: 'RUN_FAILED', isError: true
    const failCallPromise = bridge.handleJsonRpcMessage({
      jsonrpc: '2.0',
      id: 11,
      method: 'tools/call',
      params: { name: 'denovo_run_workflow', arguments: { waitSeconds: 5 } },
    });
    const cmdFail = await readNextSseJson(reader2, (m) => m.type === 'run_workflow', buf2);
    buf2 = cmdFail.rest;
    await postReply(String(cmdFail.msg.cmdId), {
      ok: false,
      code: 'RUN_FAILED',
      error: 'WebGPU OOM',
    });
    const failResp = await failCallPromise;
    expect(failResp?.result?.isError).toBe(true);
    expect(JSON.parse(failResp?.result?.content?.[0]?.text as string).code).toBe('RUN_FAILED');

    // P0-3: Async waitSeconds + progress notification (_meta.progressToken)
    const asyncRunPromise = bridge.handleJsonRpcMessage({
      jsonrpc: '2.0',
      id: 12,
      method: 'tools/call',
      params: {
        name: 'denovo_run_workflow',
        arguments: { waitSeconds: 0.1 },
        _meta: { progressToken: 'prog-tok-42' },
      },
    });
    const cmdAsync = await readNextSseJson(reader2, (m) => m.type === 'run_workflow', buf2);
    buf2 = cmdAsync.rest;

    // Push a progress event from the tab while the server is waiting
    const progRes = await fetch(`${urls.bridgeOrigin}/mcp-bridge/progress`, {
      method: 'POST',
      headers: { Authorization: `Bearer ${urls.token}`, 'Content-Type': 'application/json' },
      body: JSON.stringify({
        runId: cmdAsync.msg.runId,
        nodeId: 'af2_1',
        status: 'running',
        progress: 0.5,
        detail: 'Recycle 2/3',
        completedNodes: 1,
        totalNodes: 2,
      }),
    });
    expect(progRes.status).toBe(200);
    expect(notifications.some((n) => n.method === 'notifications/progress' && (n.params as { progressToken?: string })?.progressToken === 'prog-tok-42')).toBe(true);

    // Do NOT reply -> server deadline elapses cleanly and returns ok: true, status: 'running' without cancelling
    const asyncResp = await asyncRunPromise;
    expect(asyncResp?.result?.isError).toBe(false);
    const asyncBody = JSON.parse(asyncResp?.result?.content?.[0]?.text as string);
    expect(asyncBody.ok).toBe(true);
    expect(asyncBody.status).toBe('running');
    expect(asyncBody.runId).toBe(cmdAsync.msg.runId);

    // P0-3: notifications/cancelled sends cancel_run to active tab
    const cancelTargetPromise = bridge.handleJsonRpcMessage({
      jsonrpc: '2.0',
      id: 13,
      method: 'tools/call',
      params: { name: 'denovo_run_workflow', arguments: { waitSeconds: 10 } },
    });
    const cmdToCancel = await readNextSseJson(reader2, (m) => m.type === 'run_workflow', buf2);
    buf2 = cmdToCancel.rest;
    await bridge.handleJsonRpcMessage({
      jsonrpc: '2.0',
      method: 'notifications/cancelled',
      params: { requestId: 13, reason: 'User aborted' },
    });
    const cancelSse = await readNextSseJson(reader2, (m) => m.type === 'cancel_run', buf2);
    buf2 = cancelSse.rest;
    expect(cancelSse.msg.type).toBe('cancel_run');
    expect(await cancelTargetPromise).toBeNull();

    // Round-trip all 4 surgical verbs: patch_node, inspect_output, focus_view, save_snapshot
    const patchPromise = bridge.callTool('denovo_patch_node', {
      nodeId: 'n1',
      params: { sequence: 'GGGAAACCC' },
      expectedGraphRev: 'rev_abc',
    });
    const cmdPatch = await readNextSseJson(reader2, (m) => m.type === 'patch_node', buf2);
    buf2 = cmdPatch.rest;
    await postReply(String(cmdPatch.msg.cmdId), {
      ok: true,
      nodeId: 'n1',
      changed: ['sequence'],
      invalidated: ['n1'],
      graphRev: 'rev_def',
      validation: [],
    });
    const patchRes = await patchPromise;
    expect(patchRes.ok).toBe(true);
    expect(patchRes.graphRev).toBe('rev_def');

    const inspectPromise = bridge.callTool('denovo_inspect_output', {
      nodeId: 'admet_1',
      category: 'Toxicity',
    });
    const cmdInspect = await readNextSseJson(reader2, (m) => m.type === 'inspect_output', buf2);
    buf2 = cmdInspect.rest;
    await postReply(String(cmdInspect.msg.cmdId), {
      ok: true,
      nodeId: 'admet_1',
      port: 'table',
      output: { kind: 'PropertyTable', rowCount: 2 },
    });
    expect((await inspectPromise).port).toBe('table');

    const focusPromise = bridge.callTool('denovo_focus_view', { nodeId: 'admet_1', port: 'table' });
    const cmdFocus = await readNextSseJson(reader2, (m) => m.type === 'focus_view', buf2);
    buf2 = cmdFocus.rest;
    await postReply(String(cmdFocus.msg.cmdId), { ok: true, focusedNodeId: 'admet_1', port: 'table', panel: 'peek', fitted: true });
    expect((await focusPromise).focusedNodeId).toBe('admet_1');

    const snapPromise = bridge.callTool('denovo_save_snapshot', { mode: 'recipe' });
    const cmdSnap = await readNextSseJson(reader2, (m) => m.type === 'save_snapshot', buf2);
    buf2 = cmdSnap.rest;
    await postReply(String(cmdSnap.msg.cmdId), { ok: true, mode: 'recipe', shareUrl: 'https://denovo.run/?flow=admet-ai()' });
    expect((await snapPromise).mode).toBe('recipe');

    // Old tab returning unsupported command -> mapped to TAB_OUTDATED
    const outdatedPromise = bridge.callTool('denovo_focus_view', { fit: true });
    const cmdOutdated = await readNextSseJson(reader2, (m) => m.type === 'focus_view', buf2);
    await postReply(String(cmdOutdated.msg.cmdId), { ok: false, error: 'Unsupported bridge command.' });
    const outdatedRes = await outdatedPromise;
    expect(outdatedRes.ok).toBe(false);
    expect(outdatedRes.code).toBe('TAB_OUTDATED');

    sse2Abort.abort();
    await reader2.cancel().catch(() => {});
  });
});
