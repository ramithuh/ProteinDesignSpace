import { readFileSync } from 'node:fs';
import { spawn } from 'node:child_process';
import { resolve } from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';
import { BENCHMARK_TARGETS } from '$lib/engine/benchmarks';
import {
  decodeFlowQuery,
  encodeCompactShareQuery,
  parseFlowDsl,
} from '$lib/engine/flow-dsl';
import { defaultParamsForAdapter } from '$lib/engine/graph-utils';
import { generateLlmsTxt } from '$lib/engine/llms-txt';
import { ADAPTER_REGISTRY, WORKFLOW_PRESETS } from '$lib/engine/registry';
import {
  decodeHashToGraph,
  encodeGraphToFlow,
  encodeGraphToHash,
} from '$lib/engine/share';
import { handleLinkRequest, type LinkApiResponse } from '$lib/og/cf-worker';
import type { WorkflowGraph } from '$lib/engine/types';
import { createDenovoMcpBridge } from '../../../../server/denovo-mcp.mjs';

const WEB_ROOT = resolve(__dirname, '../../..');
const REPO_ROOT = resolve(WEB_ROOT, '..');
const SKILL_MD_PATH = resolve(WEB_ROOT, 'static/skill.md');
const STATIC_MCP_PATH = resolve(WEB_ROOT, 'static/denovo-mcp.mjs');
const SERVER_MCP_PATH = resolve(REPO_ROOT, 'server/denovo-mcp.mjs');
const ROBOTS_PATH = resolve(WEB_ROOT, 'static/robots.txt');
const APP_HTML_PATH = resolve(WEB_ROOT, 'src/app.html');

function runNodeCli(
  scriptPath: string,
  args: string[],
  stdinPayload?: string,
  timeoutMs = 10_000,
): Promise<{ code: number | null; stdout: string; stderr: string }> {
  return new Promise((resolvePromise, reject) => {
    const child = spawn(process.execPath, [scriptPath, ...args], {
      stdio: ['pipe', 'pipe', 'pipe'],
      env: { ...process.env },
    });
    let stdout = '';
    let stderr = '';
    const timer = setTimeout(() => {
      child.kill('SIGKILL');
      reject(new Error(`CLI timed out after ${timeoutMs}ms: node ${scriptPath} ${args.join(' ')}`));
    }, timeoutMs);
    child.stdout.on('data', (chunk) => {
      stdout += String(chunk);
    });
    child.stderr.on('data', (chunk) => {
      stderr += String(chunk);
    });
    child.on('error', (err) => {
      clearTimeout(timer);
      reject(err);
    });
    child.on('close', (code) => {
      clearTimeout(timer);
      resolvePromise({ code, stdout, stderr });
    });
    if (stdinPayload !== undefined) {
      child.stdin.write(stdinPayload);
    }
    child.stdin.end();
  });
}

describe('Batch 4 QA — P06: Flow DSL strictParams, /api/link strictness & official example parity', () => {
  it('rejects unknown params with did-you-mean hints in strictParams mode and on /api/link, while stripping unknown keys with warnings in legacy non-strict mode', async () => {
    // 1. Strict Flow DSL catches dead keys `id` & `n` instead of silently folding demo_3helix_53aa.pdb
    const strictRes = parseFlowDsl('pdb(id=1ubq) -> mpnn(n=4) -> af2()', { strictParams: true });
    expect(strictRes.ok).toBe(false);
    expect(strictRes.errors.some((e) => e.code === 'UNKNOWN_PARAM' && e.token === 'id' && e.message.includes('pdbId'))).toBe(true);
    expect(strictRes.errors.some((e) => e.code === 'UNKNOWN_PARAM' && e.token === 'n' && e.message.includes('numSequences'))).toBe(true);
    expect(Object.hasOwn(strictRes.nodes[0].params, 'id')).toBe(false);
    expect(Object.hasOwn(strictRes.nodes[1].params, 'n')).toBe(false);

    // 2. /api/link enforces strictParams: true
    const linkRes = await handleLinkRequest(
      new Request('https://denovo.run/api/link', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ flow: 'pdb(id=1ubq) -> mpnn(n=4) -> af2()' }),
      }),
    );
    expect(linkRes.status).toBe(400);
    const linkBody = (await linkRes.json()) as LinkApiResponse;
    expect(linkBody.ok).toBe(false);
    expect(linkBody.errors.some((e) => e.code === 'UNKNOWN_PARAM' && e.message.includes('pdbId'))).toBe(true);
    expect(linkBody.errors.some((e) => e.code === 'UNKNOWN_PARAM' && e.message.includes('numSequences'))).toBe(true);

    // 3. P04 regression guard: bioemu2(numModes=5) rejected on /api/link with numSamples hint
    const bioRes = await handleLinkRequest(
      new Request('https://denovo.run/api/link', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ flow: 'seq(sequence=MKTAYIAKQRQ) -> bioemu2(numModes=5)' }),
      }),
    );
    expect(bioRes.status).toBe(400);
    const bioBody = (await bioRes.json()) as LinkApiResponse;
    expect(bioBody.ok).toBe(false);
    expect(bioBody.errors.some((e) => e.code === 'UNKNOWN_PARAM' && e.message.includes('numSamples'))).toBe(true);

    // 4. Strict ?p= overrides reject cross-invalid preset configs & unknown node IDs on /api/link
    const badPresetCross = await handleLinkRequest(
      new Request('https://denovo.run/api/link?p=genie3-mpnn-af2&gen.taskMode=motif'),
    );
    expect(badPresetCross.status).toBe(400);
    const badPresetCrossBody = (await badPresetCross.json()) as LinkApiResponse;
    expect(badPresetCrossBody.ok).toBe(false);
    expect(badPresetCrossBody.errors.some((e) => e.code === 'CROSS_VALIDATION_ERROR')).toBe(true);

    const badPresetNode = await handleLinkRequest(
      new Request('https://denovo.run/api/link?p=genie3-mpnn-af2&typo.length=110'),
    );
    expect(badPresetNode.status).toBe(400);
    const badPresetNodeBody = (await badPresetNode.json()) as LinkApiResponse;
    expect(badPresetNodeBody.ok).toBe(false);
    expect(badPresetNodeBody.errors.some((e) => e.code === 'UNKNOWN_NODE' && e.token === 'typo')).toBe(true);

    // 5. App-emitted UI tracking keys round-trip cleanly through strict /api/link and ?flow= / ?p=
    const trackedGraph: WorkflowGraph = {
      id: 'tracked-genie3',
      name: 'Tracked Genie 3',
      nodes: [
        {
          id: 'src',
          adapterId: 'pdb-input',
          label: '1PRW',
          params: {
            ...defaultParamsForAdapter('pdb-input'),
            mode: 'pdb-id',
            pdbId: '1PRW',
            benchmarkId: 'rfd_1prw_efhand',
          },
        },
        {
          id: 'gen',
          adapterId: 'genie3',
          label: 'Genie 3',
          params: {
            ...defaultParamsForAdapter('genie3'),
            taskMode: 'unconditional',
            length: 110,
            userEditedTask: true,
            userEditedLength: true,
            autoSeededBenchmarkId: 'rfd_1prw_efhand',
            autoSeededLength: 80,
          },
        },
      ],
      edges: [{ fromNode: 'src', fromPort: 'structure', toNode: 'gen', toPort: 'structure' }],
    };
    const trackedFlow = encodeGraphToFlow(trackedGraph);
    const trackedApiRes = await handleLinkRequest(
      new Request('https://denovo.run/api/link', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ url: `https://denovo.run/?${trackedFlow.query}` }),
      }),
    );
    expect(trackedApiRes.status).toBe(200);
    const trackedApiBody = (await trackedApiRes.json()) as LinkApiResponse;
    expect(trackedApiBody.ok).toBe(true);
    expect(trackedApiBody.nodes[1].params.userEditedTask).toBe(true);
    expect(trackedApiBody.nodes[1].params.userEditedLength).toBe(true);
    expect(trackedApiBody.nodes[1].params.autoSeededBenchmarkId).toBe('rfd_1prw_efhand');
    expect(trackedApiBody.nodes[1].params.autoSeededLength).toBe(80);

    const trackedBrowser = await decodeHashToGraph(`?${trackedFlow.query}`);
    expect(trackedBrowser?.nodes[1].params.userEditedTask).toBe(true);
    expect(trackedBrowser?.nodes[1].params.autoSeededLength).toBe(80);

    const trackedPresetRes = await handleLinkRequest(
      new Request('https://denovo.run/api/link?p=genie3-mpnn-af2&gen.length=110&gen.userEditedLength=true'),
    );
    expect(trackedPresetRes.status).toBe(200);
    const trackedPresetBody = (await trackedPresetRes.json()) as LinkApiResponse;
    expect(trackedPresetBody.ok).toBe(true);
    expect(trackedPresetBody.nodes[0].params.userEditedLength).toBe(true);

    // 6. Legacy browser ?flow= (strictParams: false default) warns & strips unknown keys without polluting params
    const legacyRes = parseFlowDsl('pdb(pdbId=1ubq, deadLegacyKey=foo) -> mpnn(numSequences=4, deadCount=9) -> af2()');
    expect(legacyRes.ok).toBe(true);
    expect(legacyRes.errors).toEqual([]);
    expect(legacyRes.warnings?.length).toBe(2);
    expect(legacyRes.warnings?.every((w) => w.code === 'UNKNOWN_PARAM')).toBe(true);
    expect(legacyRes.graph!.nodes[0].params.mode).toBe('pdb-id');
    expect(legacyRes.graph!.nodes[0].params.pdbId).toBe('1UBQ');
    expect(Object.hasOwn(legacyRes.graph!.nodes[0].params, 'deadLegacyKey')).toBe(false);
    expect(legacyRes.graph!.nodes[1].params.numSequences).toBe(4);
    expect(Object.hasOwn(legacyRes.graph!.nodes[1].params, 'deadCount')).toBe(false);
  });

  it('validates EVERY workflow example & inspect nodeId in web/static/skill.md with strictParams: true and asserts resolved params (P06 + P07)', async () => {
    const skillMd = readFileSync(SKILL_MD_PATH, 'utf8');
    const codeBlocks = [...skillMd.matchAll(/```text\n([\s\S]*?)```/g)].map((m) => m[1].trim());
    expect(codeBlocks).toHaveLength(5);

    const parsedBlocks = codeBlocks.map((flow) => {
      const res = parseFlowDsl(flow, { strictParams: true });
      expect(res.ok, `skill.md flow failed: ${flow} -> ${JSON.stringify(res.errors)}`).toBe(true);
      expect(res.errors).toEqual([]);
      expect(res.warnings).toBeUndefined();
      return { flow, res };
    });

    // Also verify every skill.md example passes POST /api/link
    for (const { flow } of parsedBlocks) {
      const apiRes = await handleLinkRequest(
        new Request('https://denovo.run/api/link', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ flow }),
        }),
      );
      expect(apiRes.status, `POST /api/link failed for ${flow}`).toBe(200);
      const body = (await apiRes.json()) as LinkApiResponse;
      expect(body.ok, `POST /api/link ok=false for ${flow}`).toBe(true);
    }

    // Assert exact resolved params (not merely ok: true!)
    const admet = parsedBlocks[0].res.nodes[0];
    expect(admet.id).toBe('admet-ai');
    expect(admet.adapterId).toBe('admet-ai');
    expect(String(admet.params.smiles ?? '').trim().length).toBeGreaterThan(5);

    const nucleoNodes = parsedBlocks[1].res.nodes;
    expect(nucleoNodes[0].params.sequence).toBe('GGGAAACCC');
    expect(nucleoNodes[1].id).toBe('nucleo');
    expect(nucleoNodes[1].adapterId).toBe('localfold-af2');
    expect(nucleoNodes[1].params.model).toBe('nucleo1');

    const stabNodes = parsedBlocks[2].res.nodes;
    expect(stabNodes[0].adapterId).toBe('pdb-input');
    expect(stabNodes[0].params.mode).toBe('pdb-id');
    expect(stabNodes[0].params.pdbId).toBe('1UBQ');
    expect(stabNodes[1].id).toBe('stab-ddg');
    expect(stabNodes[1].adapterId).toBe('stab-ddg');
    expect(stabNodes[1].params.variant).toBe('stability');
    expect(String(stabNodes[1].params.mutations ?? '').trim()).toBeTruthy();

    const palmNodes = parsedBlocks[3].res.nodes;
    expect(palmNodes[1].id).toBe('palm');
    expect(palmNodes[1].adapterId).toBe('palm');

    const designNodes = parsedBlocks[4].res.nodes;
    expect(designNodes[0].params.mode).toBe('pdb-id');
    expect(designNodes[0].params.pdbId).toBe('1UBQ');
    expect(designNodes[1].params.numSequences).toBe(4);
    expect(designNodes[2].params.model).toBe('monomer');
    expect(designNodes[3].adapterId).toBe('designability-scorer');

    // P07: Every denovo_inspect_output({ nodeId: "..." }) in skill.md matches its workflow's generated node ID
    const inspectNodeIds = [...skillMd.matchAll(/denovo_inspect_output\(\{\s*nodeId:\s*"([^"]+)"/g)].map(
      (m) => m[1],
    );
    expect(inspectNodeIds).toEqual(['admet-ai', 'nucleo', 'stab-ddg', 'palm']);
    for (let i = 0; i < inspectNodeIds.length; i++) {
      const nodeIdsInBlock = parsedBlocks[i].res.nodes.map((n) => n.id);
      expect(nodeIdsInBlock).toContain(inspectNodeIds[i]);
    }
  });

  it('validates EVERY flow example in denovo-mcp.mjs and generateLlmsTxt() with strictParams: true and asserts resolved params', () => {
    const mcpSource = readFileSync(STATIC_MCP_PATH, 'utf8');
    // Byte-for-byte parity between web/static/denovo-mcp.mjs and server/denovo-mcp.mjs
    expect(readFileSync(SERVER_MCP_PATH, 'utf8')).toBe(mcpSource);

    // Extract flow examples from denovo_validate_workflow tool descriptions
    const mcpExamples = [...mcpSource.matchAll(/\(e\.g\. "([^"]*->[^"]*)"\)/g)].map((m) => m[1]);
    expect(mcpExamples.length).toBeGreaterThanOrEqual(2);
    for (const ex of mcpExamples) {
      const parsed = parseFlowDsl(ex, { strictParams: true });
      expect(parsed.ok, `denovo-mcp.mjs example failed: ${ex} -> ${JSON.stringify(parsed.errors)}`).toBe(true);
      expect(parsed.errors).toEqual([]);
      expect(parsed.warnings).toBeUndefined();
    }

    const pdbMpnnAf2 = parseFlowDsl(mcpExamples[0], { strictParams: true });
    expect(pdbMpnnAf2.nodes[0].params.mode).toBe('pdb-id');
    expect(pdbMpnnAf2.nodes[0].params.pdbId).toBe('1UBQ');
    expect(pdbMpnnAf2.nodes[1].params.numSequences).toBe(4);
    expect(pdbMpnnAf2.nodes[2].params.model).toBe('monomer');

    const seqNucleo = parseFlowDsl(mcpExamples[1], { strictParams: true });
    expect(seqNucleo.nodes[0].params.sequence).toBe('GGGAAACCC');
    expect(seqNucleo.nodes[1].params.model).toBe('nucleo1');

    // Every ?flow= URL in generateLlmsTxt() passes strictParams: true with 0 errors and 0 warnings
    const llmsTxt = generateLlmsTxt();
    const urls = (llmsTxt.match(/(?:https:\/\/denovo\.run)?\/\?flow=[^\s`"'<>)\]]+/g) ?? []).map((u) =>
      u.replace(/[.,;:!?]+$/, ''),
    );
    expect(urls.length).toBeGreaterThanOrEqual(21);
    for (const url of urls) {
      const parsed = decodeFlowQuery(url, { strictParams: true });
      expect(parsed.ok, `llms.txt URL failed strictParams: ${url} -> ${JSON.stringify(parsed.errors)}`).toBe(true);
      expect(parsed.errors).toEqual([]);
      expect(parsed.warnings).toBeUndefined();
    }
  });
});

describe('Batch 4 QA — P08, P09, P10: denovo-mcp.mjs CLI, catalog parser & array schema validation', () => {
  let activeBridge: ReturnType<typeof createDenovoMcpBridge> | null = null;

  afterEach(async () => {
    if (activeBridge) {
      await activeBridge.close();
      activeBridge = null;
    }
  });

  it('P09 + P10: denovo_list_blocks returns exact 40 models (0 leaked example headings) and validateToolArgs validates array item types', async () => {
    const llmsTxt = generateLlmsTxt();
    const bridge = createDenovoMcpBridge({
      port: 0,
      loadCatalog: async () => llmsTxt,
    });
    activeBridge = bridge;

    const indexRes = (await bridge.callTool('denovo_list_blocks', {})) as {
      ok: boolean;
      mode: string;
      blocks: string[];
    };
    expect(indexRes.ok).toBe(true);
    expect(indexRes.mode).toBe('index');
    expect(indexRes.blocks).toHaveLength(Object.keys(ADAPTER_REGISTRY).length);
    const parsedIds = indexRes.blocks.map((line) => /^- `([^`]+)`/.exec(line)?.[1] ?? '');
    const leaked = parsedIds.filter((id) => !id || !Object.hasOwn(ADAPTER_REGISTRY, id));
    expect(leaked).toEqual([]);

    // Examples section is still readable via section lookup
    const examplesRes = (await bridge.callTool('denovo_list_blocks', { section: 'Examples' })) as {
      ok: boolean;
      content: string;
    };
    expect(examplesRes.ok).toBe(true);
    expect(examplesRes.content).toContain('Linear Chains');

    // P10: validateToolArgs rejects wrong element types in array parameters
    const badRangeStr = (await bridge.handleJsonRpcMessage({
      jsonrpc: '2.0',
      id: 101,
      method: 'tools/call',
      params: {
        name: 'denovo_inspect_output',
        arguments: { nodeId: 'nucleo', residueRange: ['1', '10'] },
      },
    })) as { result: { isError?: boolean; content: Array<{ text: string }> } };
    expect(badRangeStr.result.isError).toBe(true);
    expect(JSON.parse(badRangeStr.result.content[0].text)).toMatchObject({
      code: 'INVALID_ARGS',
      error: expect.stringContaining('residueRange[0]'),
    });

    const badRangeFloat = (await bridge.handleJsonRpcMessage({
      jsonrpc: '2.0',
      id: 102,
      method: 'tools/call',
      params: {
        name: 'denovo_inspect_output',
        arguments: { nodeId: 'nucleo', residueRange: [1.5, 10] },
      },
    })) as { result: { isError?: boolean; content: Array<{ text: string }> } };
    expect(badRangeFloat.result.isError).toBe(true);
    expect(JSON.parse(badRangeFloat.result.content[0].text).error).toContain('integer');

    const badCols = (await bridge.handleJsonRpcMessage({
      jsonrpc: '2.0',
      id: 103,
      method: 'tools/call',
      params: {
        name: 'denovo_inspect_output',
        arguments: { nodeId: 'admet-ai', columns: ['AMES', 42] },
      },
    })) as { result: { isError?: boolean; content: Array<{ text: string }> } };
    expect(badCols.result.isError).toBe(true);
    expect(JSON.parse(badCols.result.content[0].text).error).toContain('columns[1]');
  });

  it('P10: --help and -h print usage and exit 0 immediately without blocking on stdin', async () => {
    const resLong = await runNodeCli(STATIC_MCP_PATH, ['--help']);
    expect(resLong.code).toBe(0);
    expect(resLong.stdout).toContain('Usage: node denovo-mcp.mjs');
    expect(resLong.stdout).toContain('--port');
    expect(resLong.stdout).toContain('--help');

    const resShort = await runNodeCli(STATIC_MCP_PATH, ['-h']);
    expect(resShort.code).toBe(0);
    expect(resShort.stdout).toContain('Usage: node denovo-mcp.mjs');

    const resAfterFlag = await runNodeCli(STATIC_MCP_PATH, ['--port', '--help']);
    expect(resAfterFlag.code).toBe(0);
    expect(resAfterFlag.stdout).toContain('Usage: node denovo-mcp.mjs');
  });

  it('P08: flushes all in-flight async JSON-RPC responses before exiting on stdin EOF', async () => {
    const payload = [
      JSON.stringify({
        jsonrpc: '2.0',
        id: 1,
        method: 'initialize',
        params: {
          protocolVersion: '2025-03-26',
          capabilities: {},
          clientInfo: { name: 'qa-eof-test', version: '1.0' },
        },
      }),
      JSON.stringify({
        jsonrpc: '2.0',
        id: 2,
        method: 'tools/call',
        params: { name: 'denovo_list_blocks', arguments: {} },
      }),
    ].join('\n') + '\n';

    const res = await runNodeCli(STATIC_MCP_PATH, ['--port', '0'], payload, 15_000);
    expect(res.code).toBe(0);
    const messages = res.stdout
      .trim()
      .split('\n')
      .filter(Boolean)
      .map((line) => JSON.parse(line) as { id: number; result?: { content?: Array<{ text: string }> } });
    expect(messages.map((m) => m.id).sort((a, b) => a - b)).toEqual([1, 2]);
    const listResp = messages.find((m) => m.id === 2)!;
    const listPayload = JSON.parse(listResp.result!.content![0].text) as {
      ok: boolean;
      blocks: Array<{ id: string }>;
    };
    expect(listPayload.ok).toBe(true);
    expect(listPayload.blocks).toHaveLength(Object.keys(ADAPTER_REGISTRY).length);
  });
});

describe('Batch 4 QA — P11 & P12: Documentation parity (ipSAE2, CPU utils, live counts)', () => {
  it('P11: documents ipSAE2 in llms.txt & skill.md and lists molecule-input + code-transform in Self-Hosted CPU utilities', () => {
    const llmsTxt = generateLlmsTxt();
    expect(llmsTxt).toMatch(/ipSAE2/);
    expect(llmsTxt).toMatch(/ipsae2/);
    const selfHostIdx = llmsTxt.indexOf('## Optional Self-Hosted / Headless Host-GPU Runner API');
    const catalogIdx = llmsTxt.indexOf('## Live Model Catalog');
    const selfHostSection = llmsTxt.slice(selfHostIdx, catalogIdx);
    expect(selfHostSection).toContain('`molecule-input`');
    expect(selfHostSection).toContain('`code-transform`');

    const skillMd = readFileSync(SKILL_MD_PATH, 'utf8');
    expect(skillMd).toMatch(/ipSAE2/);
  });

  it('P12: robots.txt and app.html reflect live block, ML model, and benchmark counts', () => {
    const liveBlocks = Object.keys(ADAPTER_REGISTRY).length;
    const liveMlModels = Object.values(ADAPTER_REGISTRY).filter((m) => m.runtime !== 'cpu-ts').length;
    const liveBenchmarks = BENCHMARK_TARGETS.length;
    const robots = readFileSync(ROBOTS_PATH, 'utf8');
    expect(robots).toContain(`${liveBlocks} block`);
    expect(robots).toContain(`${liveMlModels} ML models`);
    expect(robots).toContain(`${liveBenchmarks} benchmarks`);
    expect(robots).not.toContain('29 model');
    expect(robots).not.toContain('16 benchmarks');

    const appHtml = readFileSync(APP_HTML_PATH, 'utf8');
    expect(appHtml).toContain(`${liveBlocks} blocks / ${liveMlModels} ML models`);
    expect(appHtml).toContain(`${liveBenchmarks} benchmark targets`);
    expect(appHtml).not.toContain('27 models');
    expect(appHtml).not.toContain('16 benchmark');
  });
});

describe('Batch 4 QA — V06 & V07: Compact preset-diff URLs & WIP ?flow= decoding', () => {
  it('V06: untouched presets with merged schema defaults emit compact #p=<id> / p=<id> without redundant default params', async () => {
    for (const preset of WORKFLOW_PRESETS) {
      const mergedGraph: WorkflowGraph = {
        ...structuredClone(preset.graph),
        nodes: preset.graph.nodes.map((n) => ({
          ...structuredClone(n),
          params: {
            ...defaultParamsForAdapter(n.adapterId),
            ...n.params,
          },
        })),
      };

      const hashEnc = await encodeGraphToHash(mergedGraph);
      expect(hashEnc.mode, preset.id).toBe('preset-diff');
      expect(hashEnc.hash, preset.id).toBe(`#p=${preset.id}`);

      const compactEnc = await encodeCompactShareQuery(mergedGraph);
      expect(compactEnc.mode, preset.id).toBe('preset-diff');
      expect(compactEnc.query, preset.id).toBe(`p=${preset.id}`);
    }

    // Modifying a single param emits only that single diff param and round-trips cleanly
    const geniePreset = WORKFLOW_PRESETS.find((p) => p.id === 'genie3-mpnn-af2')!;
    const edited: WorkflowGraph = {
      ...structuredClone(geniePreset.graph),
      nodes: geniePreset.graph.nodes.map((n) => ({
        ...structuredClone(n),
        params: { ...defaultParamsForAdapter(n.adapterId), ...n.params },
      })),
    };
    edited.nodes[0].params.length = 110;
    const editedHash = await encodeGraphToHash(edited);
    expect(editedHash.hash).toBe('#p=genie3-mpnn-af2&gen.length=110');
    const decoded = await decodeHashToGraph(editedHash.hash);
    expect(decoded?.nodes[0].params.length).toBe(110);
  });

  it('V07: decodeHashToGraph accepts WIP/incomplete ?flow= graphs while still rejecting structurally invalid flows, and share.ts exports encodeGraphToFlow', async () => {
    expect(typeof encodeGraphToFlow).toBe('function');

    // Exact SHARE-003 repro: seq -> BioEmu2 MD propagation without template yet
    const bioWipUrl =
      'https://denovo.run/?flow=seq:q:_label=Seq,sequence=MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ~bio:f:_label=%22BioEmu2%20MD%22,model=bioemu2,bioemu2Mode=propagation,numSamples=2,propagationSteps=6';
    const bioGraph = await decodeHashToGraph(bioWipUrl);
    expect(bioGraph).not.toBeNull();
    expect(bioGraph!.nodes).toHaveLength(2);
    expect(bioGraph!.edges).toHaveLength(1);
    expect(bioGraph!.nodes[1].params.model).toBe('bioemu2');
    expect(bioGraph!.nodes[1].params.bioemu2Mode).toBe('propagation');

    // Unwired WIP admet-ai & stab-ddg also load onto the canvas
    const admetWip = await decodeHashToGraph('?flow=admet-ai()');
    expect(admetWip).not.toBeNull();
    expect(admetWip!.nodes[0].adapterId).toBe('admet-ai');

    const stabWip = await decodeHashToGraph('?flow=pdb(pdbId=1ubq)->stab-ddg()');
    expect(stabWip).not.toBeNull();
    expect(stabWip!.nodes).toHaveLength(2);

    // Structurally invalid & param-corrupt ?flow= graphs are still rejected
    expect(await decodeHashToGraph('?flow=pdb(pdbId=1ubq)->stab-ddg(mutations="ZZZ")')).toBeNull();
    expect(await decodeHashToGraph('?flow=nonexistent-model')).toBeNull();
    expect(await decodeHashToGraph('?flow=a:r3~b:r3~a')).toBeNull();
    expect(await decodeHashToGraph('?flow=q:sequence=MKTAY~mpnn')).toBeNull();
  });
});
