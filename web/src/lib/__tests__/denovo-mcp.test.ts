import { afterEach, describe, expect, it } from 'vitest';
import {
  isSafariMixedContentBlocked,
  parseMcpLiveBridgeConfig,
  summarizeWorkflowResultsForMcp,
} from '$lib/engine/mcp-live-bridge';
import { createDenovoMcpBridge } from '../../../../server/denovo-mcp.mjs';
import type { CanonicalArtifact, SequenceSet, WorkflowGraph } from '$lib/engine/types';

describe('mcp-live-bridge: URL parser & progressive-disclosure summarizer', () => {
  it('accepts strictly loopback ?live= + valid #tok= and rejects remote origins or weak tokens', () => {
    expect(
      parseMcpLiveBridgeConfig('?live=http%3A%2F%2F127.0.0.1%3A8795', '#tok=abcDEF1234567890'),
    ).toEqual({
      bridgeOrigin: 'http://127.0.0.1:8795',
      token: 'abcDEF1234567890',
    });

    expect(
      parseMcpLiveBridgeConfig('?live=http://localhost:8795', '#tok=abcDEF1234567890'),
    ).toEqual({
      bridgeOrigin: 'http://localhost:8795',
      token: 'abcDEF1234567890',
    });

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

  it('summarizes workflow outputs without leaking raw PDB text or Float32Arrays', () => {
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
    const json = JSON.stringify(summary);
    expect(json).toContain('ACDEFGHIKLMNPQRSTVWY');
    expect(json).toContain('-1.2346');
    expect((summary.nodes as Array<{ id: string }>)[0]?.id).toBe('s1');
  });
});

describe('denovo-mcp: JSON-RPC 2.0 server, CORS/PNA lock, auth & live SSE round-trip', () => {
  let activeBridge: ReturnType<typeof createDenovoMcpBridge> | null = null;

  afterEach(async () => {
    if (activeBridge) {
      await activeBridge.close();
      activeBridge = null;
    }
  });

  it('handles MCP initialize/tools/list/call, enforces Bearer + Origin lock, and round-trips SSE commands', async () => {
    const bridge = createDenovoMcpBridge({
      port: 0,
      token: 'test-bridge-token-0123456789',
      validateFlow: async (flow: string) => ({
        ok: true,
        url: `https://denovo.run/?flow=${encodeURIComponent(flow)}`,
        shortUrl: 'https://denovo.run/?g=abc',
        nodes: [{ id: 'n1', adapter: 'sequence-input' }],
        edges: [],
        errors: [],
      }),
      loadCatalog: async () => 'pdb: PDB Input\naf2: AlphaFold2\nct: Code Transform\n',
    });
    activeBridge = bridge;
    const urls = await bridge.listen();

    // 1. MCP JSON-RPC initialize & tools/list
    const initResp = await bridge.handleJsonRpcMessage({
      jsonrpc: '2.0',
      id: 1,
      method: 'initialize',
      params: { protocolVersion: '2024-11-05' },
    });
    expect(initResp?.result?.serverInfo?.name).toBe('denovo-run-mcp');

    const listResp = await bridge.handleJsonRpcMessage({
      jsonrpc: '2.0',
      id: 2,
      method: 'tools/list',
    });
    const toolNames = (listResp?.result?.tools as Array<{ name: string }>).map((t) => t.name);
    expect(toolNames).toContain('denovo_set_workflow');
    expect(toolNames).toContain('denovo_run_workflow');
    expect(toolNames).toContain('denovo_get_workflow');

    // 2. CORS + Private Network Access headers locked to denovo.run / localhost
    const okPreflight = await fetch(`${urls.bridgeOrigin}/mcp-bridge/reply`, {
      method: 'OPTIONS',
      headers: { Origin: 'https://denovo.run' },
    });
    expect(okPreflight.status).toBe(204);
    expect(okPreflight.headers.get('access-control-allow-origin')).toBe('https://denovo.run');
    expect(okPreflight.headers.get('access-control-allow-private-network')).toBe('true');

    const badPreflight = await fetch(`${urls.bridgeOrigin}/mcp-bridge/reply`, {
      method: 'OPTIONS',
      headers: { Origin: 'https://evil.example' },
    });
    expect(badPreflight.headers.get('access-control-allow-origin')).toBeNull();

    // 3. Wrong token rejected with 401
    const unauthEvents = await fetch(`${urls.bridgeOrigin}/mcp-bridge/events?tok=wrong`);
    expect(unauthEvents.status).toBe(401);
    const unauthReply = await fetch(`${urls.bridgeOrigin}/mcp-bridge/reply`, {
      method: 'POST',
      headers: { Authorization: 'Bearer wrong', 'Content-Type': 'application/json' },
      body: JSON.stringify({ cmdId: 'x', ok: true }),
    });
    expect(unauthReply.status).toBe(401);

    // 4. Connect simulated SSE browser client & round-trip `denovo_run_workflow`
    const sseAbort = new AbortController();
    const sseRes = await fetch(
      `${urls.bridgeOrigin}/mcp-bridge/events?tok=${encodeURIComponent(urls.token)}`,
      { signal: sseAbort.signal },
    );
    expect(sseRes.status).toBe(200);
    const reader = sseRes.body!.getReader();
    const decoder = new TextDecoder();

    // Consume initial ": connected" comment so SSE client is registered
    await reader.read();

    const runPromise = bridge.callTool('denovo_run_workflow', {
      flow: 'seq(sequence=ACDEFGHIK)',
      timeoutSeconds: 15,
    });

    // Read SSE command pushed to the simulated browser tab and post back a compact result
    let cmdBuf = '';
    let parsedCmd: { cmdId: string; type: string; flow?: string } | null = null;
    while (!parsedCmd) {
      const { value, done } = await reader.read();
      if (done) break;
      cmdBuf += decoder.decode(value, { stream: true });
      const m = /data:\s*(\{[^\n]+\})/.exec(cmdBuf);
      if (m) parsedCmd = JSON.parse(m[1]);
    }
    expect(parsedCmd?.type).toBe('run_workflow');
    expect(parsedCmd?.flow).toBe('seq(sequence=ACDEFGHIK)');

    const replyRes = await fetch(`${urls.bridgeOrigin}/mcp-bridge/reply`, {
      method: 'POST',
      headers: {
        Authorization: `Bearer ${urls.token}`,
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({
        cmdId: parsedCmd!.cmdId,
        ok: true,
        result: {
          isRunning: false,
          nodeCount: 1,
          nodes: [{ id: 'n1', status: 'done', outputs: { sequences: { count: 1 } } }],
        },
      }),
    });
    expect(replyRes.status).toBe(200);

    const runResult = await runPromise;
    expect(runResult.ok).toBe(true);
    expect(runResult.nodeCount).toBe(1);

    sseAbort.abort();
    await reader.cancel().catch(() => {});
  });
});
