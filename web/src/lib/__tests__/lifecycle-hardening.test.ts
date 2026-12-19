import { afterEach, describe, expect, it, vi } from 'vitest';
import { mkdtempSync, mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import http from 'node:http';
import { createRequire } from 'node:module';
import os from 'node:os';
import { resolve } from 'node:path';
import {
  ExecutionScheduler,
  RunCancellationError,
  computeCheckpointEntryIntegrity,
  type SchedulerCheckpoint,
} from '$lib/engine/scheduler';
import {
  ArtifactBlobStore,
  MemoryArtifactBackend,
  StorageQuotaError,
  clearCollectionCheckpoints,
  commitCollectionItemAtomic,
  createDefaultArtifactBackend,
  saveCollectionCheckpoint,
  type CollectionCheckpointRecord,
} from '$lib/engine/artifact-store';
import { planGeneratorDesigns } from '$lib/engine/work-plan';
import type { DesignCollection, StructureCollection } from '$lib/engine/collections';
import { PluginRegistry } from '$lib/kernel/plugin-registry';
import { PROTEIN_DOMAIN_ID, proteinBiopolymerDomainPack } from '$lib/domains/protein-biopolymer';
import type { ModelPlugin } from '$lib/kernel/plugin-types';
import type { SequenceSet, StructureArtifact, WorkflowGraph } from '$lib/engine/types';

const WEB_ROOT = resolve(import.meta.dirname, '../../..');
const readSrc = (rel: string) => readFileSync(resolve(WEB_ROOT, rel), 'utf8');

describe('M3 Lifecycle Hardening — scheduler pluginRegistry, destroy(), IDB lifecycle & worker/route contracts', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('uses scheduler.pluginRegistry (not global ADAPTER_REGISTRY alone) in importCheckpoint, run() resume, and runSingleGpuNode', async () => {
    const customGpuPluginId = 'custom-test-gpu-adapter';
    let executeCount = 0;

    // Override built-in 'sequence-input' inside an isolated PluginRegistry with a custom displayOnlyParamKeys
    // and custom optional output port so we can prove importCheckpoint, run() resume, and invalidateEditedGraph
    // consult `this.pluginRegistry` rather than only global ADAPTER_REGISTRY / BUILTIN_CPU_PLUGINS.
    const customSeqPlugin: ModelPlugin = {
      id: 'sequence-input',
      domainId: PROTEIN_DOMAIN_ID,
      manifest: {
        id: 'sequence-input',
        displayName: 'Custom Seq',
        shortName: 'CustomSeq',
        stage: 'source',
        runtime: 'cpu-ts',
        estimatedVramMB: 0,
        approxWeightsMB: 0,
        licenseNote: 'MIT',
        description: 'Custom CPU sequence plugin for registry isolation test',
        inputs: {},
        outputs: { sequences: { type: 'SequenceSet' } },
      },
      execution: {
        runtime: 'cpu-ts',
        fallback: { kind: 'none', reason: '' },
        executeCpu: async (ctx) => {
          executeCount++;
          const seq: SequenceSet = {
            kind: 'SequenceSet',
            id: `custom-seq-${String(ctx.node.params.sequence ?? 'AAAAA')}`,
            parentStructureId: 'none',
            sourceModelId: 'sequence-input',
            candidates: [
              {
                id: 'c1',
                sequence: String(ctx.node.params.sequence ?? 'ACDEFGHIKL'),
                score: null,
                globalScore: null,
                sourceModelId: 'sequence-input',
              },
            ],
          };
          return { sequences: seq as unknown as never };
        },
      },
      catalog: { categoryId: 'input', conciseRole: 'Custom CPU test plugin', searchKeywords: ['custom'] },
      cachePolicy: {},
      preflight: () => ({ estimatedVramMB: 0, estimatedDownloadMB: 0, workItems: 1, outputCardinality: { sequences: 1 } }),
      share: { shortCode: 's' },
      modelCard: { resolveCard: () => ({ summary: 'custom', citation: '', license: 'MIT', tags: [] }) as unknown as never },
      display: {
        displayOnlyParamKeys: ['customUiNote'],
        formatCanvasSummary: () => 'custom',
      },
    };

    const customWorkerCalls: number[] = [];
    class CustomMockWorker {
      private listeners = new Map<string, Set<(ev: MessageEvent) => void>>();
      addEventListener(type: string, cb: (ev: MessageEvent) => void) {
        if (!this.listeners.has(type)) this.listeners.set(type, new Set());
        this.listeners.get(type)!.add(cb);
      }
      removeEventListener(type: string, cb: (ev: MessageEvent) => void) {
        this.listeners.get(type)?.delete(cb);
      }
      postMessage(msg: { id: number; type: string }) {
        if (msg.type === 'dispose') {
          queueMicrotask(() => {
            for (const cb of this.listeners.get('message') ?? []) {
              cb({ data: { id: msg.id, type: 'disposed' } } as MessageEvent);
            }
          });
          return;
        }
        if (msg.type === 'run') {
          customWorkerCalls.push(msg.id);
          queueMicrotask(() => {
            for (const cb of this.listeners.get('message') ?? []) {
              cb({
                data: {
                  id: msg.id,
                  type: 'result',
                  outputs: {
                    sequences: {
                      kind: 'SequenceSet',
                      id: `gpu-out-${msg.id}`,
                      parentStructureId: 'none',
                      sourceModelId: customGpuPluginId,
                      candidates: [
                        {
                          id: 'g1',
                          sequence: 'ACDEFGHIKL',
                          score: null,
                          globalScore: null,
                          sourceModelId: customGpuPluginId,
                        },
                      ],
                    },
                  },
                  elapsedMs: 3,
                },
              } as MessageEvent);
            }
          });
        }
      }
      terminate() {}
    }

    const customGpuPlugin: ModelPlugin = {
      id: customGpuPluginId,
      domainId: PROTEIN_DOMAIN_ID,
      manifest: {
        id: customGpuPluginId,
        displayName: 'Custom GPU',
        shortName: 'CustomGPU',
        stage: 'generate',
        runtime: 'wgsl-custom',
        estimatedVramMB: 128,
        approxWeightsMB: 10,
        licenseNote: 'MIT',
        description: 'Custom GPU plugin for registry isolation test',
        inputs: {},
        outputs: { sequences: { type: 'SequenceSet' } },
      },
      execution: {
        runtime: 'wgsl-custom',
        fallback: { kind: 'none', reason: 'WebGPU' },
        createWorker: async () => new CustomMockWorker() as unknown as Worker,
      },
      cachePolicy: { cacheStoragePrefixes: ['custom-gpu-'] },
      preflight: () => ({ estimatedVramMB: 128, estimatedDownloadMB: 10, workItems: 1, outputCardinality: { sequences: 1 } }),
      share: { shortCode: 'cgp' },
      modelCard: { resolveCard: () => ({ summary: 'custom gpu', citation: '', license: 'MIT', tags: [] }) as unknown as never },
      catalog: { categoryId: 'generate', conciseRole: 'Custom GPU test plugin', searchKeywords: ['custom'] },
      display: { formatCanvasSummary: () => 'custom gpu' },
    };

    const reg = new PluginRegistry();
    reg.registerDomainPack(proteinBiopolymerDomainPack);
    reg.registerPlugin(customSeqPlugin);
    reg.registerPlugin(customGpuPlugin);

    // 1. Custom CPU plugin executes, exports checkpoint, and resumes with displayOnlyParamKeys change via custom registry
    const producer = new ExecutionScheduler({ pluginRegistry: reg, gpuIdleReleaseMs: 0 });
    const g1: WorkflowGraph = {
      id: 'custom-reg-g',
      name: 'Custom Reg',
      nodes: [
        { id: 'c', adapterId: 'sequence-input', params: { sequence: 'MKTAYIAKQR', customUiNote: 'first note' } },
      ],
      edges: [],
    };
    const r1 = await producer.run(g1, () => {});
    expect(executeCount).toBe(1);
    const exported = producer.exportCheckpointObject()!;

    // With pluginRegistry, resume matches cacheKey even when displayOnlyParamKeys (`customUiNote`) changed!
    const consumer = new ExecutionScheduler({ pluginRegistry: reg, gpuIdleReleaseMs: 0 });
    const g2: WorkflowGraph = {
      id: 'custom-reg-g',
      name: 'Custom Reg',
      nodes: [
        { id: 'c', adapterId: 'sequence-input', params: { sequence: 'MKTAYIAKQR', customUiNote: 'edited ui note' } },
      ],
      edges: [],
    };
    const r2 = await consumer.run(g2, () => {}, { resumeCheckpoint: exported as SchedulerCheckpoint });
    expect(executeCount).toBe(1); // resumed from checkpoint without re-running!
    expect(r2.outputsByNode.c.sequences.id).toBe(r1.outputsByNode.c.sequences.id);
    // And invalidateEditedGraph also respects custom pluginRegistry displayOnlyParamKeys
    expect(consumer.invalidateEditedGraph(g1, g2).staleNodeIds).toEqual([]);

    // 2. importCheckpoint and runSingleGpuNode resolve custom GPU plugin via this.pluginRegistry (absent from ADAPTER_REGISTRY)
    const gpuCkptOutputs = {
      sequences: {
        kind: 'SequenceSet' as const,
        id: 'gpu-ckpt-1',
        parentStructureId: 'none',
        sourceModelId: customGpuPluginId,
        candidates: [
          {
            id: 'g1',
            sequence: 'ACDEFGHIKL',
            score: null,
            globalScore: null,
            sourceModelId: customGpuPluginId,
          },
        ],
      },
    };
    const gpuCkpt: SchedulerCheckpoint = {
      schema: 'denovo.checkpoint/v1',
      runId: 'custom-gpu-ckpt',
      graphId: 'g-gpu',
      createdAt: new Date().toISOString(),
      status: 'completed',
      completedNodeIds: ['cg'],
      unfinishedNodeIds: [],
      nodes: {
        cg: {
          nodeId: 'cg',
          adapterId: customGpuPluginId,
          cacheKey: 'k-cg',
          completedAt: new Date().toISOString(),
          outputs: gpuCkptOutputs,
          refs: { sequences: { id: 'gpu-ckpt-1', kind: 'SequenceSet', summary: {} } },
          integrity: computeCheckpointEntryIntegrity({
            nodeId: 'cg',
            adapterId: customGpuPluginId,
            cacheKey: 'k-cg',
            outputs: gpuCkptOutputs,
          }),
        },
      },
    };
    expect(() => new ExecutionScheduler().importCheckpoint(gpuCkpt)).toThrow(/Unknown adapter/);
    expect(consumer.importCheckpoint(gpuCkpt).nodes.cg.nodeId).toBe('cg');

    const singleRes = await consumer.runSingleGpuNode(
      { id: 'cg', adapterId: customGpuPluginId, params: {} },
      {},
      () => {},
    );
    expect((singleRes.outputs.sequences as SequenceSet).id).toMatch(/^gpu-out-/);
    expect(customWorkerCalls).toHaveLength(1);
    await consumer.destroy();
  });

  it('scheduler.destroy() cancels an active run and awaits GPU disposal before resolving', async () => {
    let terminated = false;
    let disposeDone = false;
    let resolveWorkerRunStarted!: () => void;
    const workerRunStarted = new Promise<void>((r) => {
      resolveWorkerRunStarted = r;
    });
    class HangingWorker {
      private listeners = new Map<string, Set<(ev: MessageEvent) => void>>();
      addEventListener(type: string, cb: (ev: MessageEvent) => void) {
        if (!this.listeners.has(type)) this.listeners.set(type, new Set());
        this.listeners.get(type)!.add(cb);
      }
      removeEventListener(type: string, cb: (ev: MessageEvent) => void) {
        this.listeners.get(type)?.delete(cb);
      }
      postMessage(msg: { id: number; type: string }) {
        if (msg.type === 'run') {
          resolveWorkerRunStarted();
        }
        if (msg.type === 'dispose') {
          setTimeout(() => {
            disposeDone = true;
            for (const cb of this.listeners.get('message') ?? []) {
              cb({ data: { id: msg.id, type: 'disposed' } } as MessageEvent);
            }
          }, 25);
        }
      }
      terminate() {
        terminated = true;
      }
    }
    vi.stubGlobal('Worker', HangingWorker);

    const scheduler = new ExecutionScheduler({ gpuIdleReleaseMs: 0 });
    const runPromise = scheduler.run(
      {
        id: 'destroy-active',
        name: 'Destroy Active',
        nodes: [
          { id: 'seq', adapterId: 'sequence-input', params: { sequence: 'ACDEFGHIKLMNPQRSTVWY' } },
          { id: 'fold', adapterId: 'localfold-af2', params: { model: 'monomer', recycles: 1 } },
        ],
        edges: [{ fromNode: 'seq', fromPort: 'sequences', toNode: 'fold', toPort: 'sequences' }],
      },
      () => {},
      { bypassCache: true },
    );
    const runExpect = expect(runPromise).rejects.toThrow(RunCancellationError);

    await workerRunStarted;
    await scheduler.destroy();
    expect(disposeDone).toBe(true);
    expect(terminated).toBe(true);
    await runExpect;
  });

  it('IndexedDbArtifactBackend handles req.onblocked and tx.onabort in deleteBlobBytes/deleteCheckpoint without hanging', async () => {
    const scenarios = {
      mode: 'blocked' as 'blocked' | 'abort-delete-blob' | 'abort-delete-ckpt' | 'quota-delete-abort',
    };

    const fakeDb = {
      objectStoreNames: { contains: () => true },
      createObjectStore: () => {},
      onversionchange: null as null | (() => void),
      onclose: null as null | (() => void),
      close() {},
      transaction() {
        const tx: Record<string, unknown> = {
          error:
            scenarios.mode === 'quota-delete-abort'
              ? Object.assign(new Error('Quota exceeded'), { name: 'QuotaExceededError' })
              : new Error('Transaction aborted'),
          oncomplete: null,
          onerror: null,
          onabort: null,
          objectStore() {
            return {
              delete() {
                queueMicrotask(() => {
                  const fn = tx.onabort as (() => void) | null;
                  fn?.();
                });
              },
            };
          },
        };
        return tx;
      },
    };

    vi.stubGlobal('indexedDB', {
      open() {
        const req: Record<string, unknown> = {
          result: fakeDb,
          error: new Error('Open blocked by older tab'),
          onupgradeneeded: null,
          onsuccess: null,
          onerror: null,
          onblocked: null,
        };
        queueMicrotask(() => {
          if (scenarios.mode === 'blocked') {
            (req.onblocked as (() => void) | null)?.();
          } else {
            (req.onsuccess as (() => void) | null)?.();
          }
        });
        return req;
      },
    });

    // Direct backend test for req.onblocked
    scenarios.mode = 'blocked';
    const blockedBackend = createDefaultArtifactBackend('test-blocked-db');
    await expect(blockedBackend.deleteBlobBytes('deadbeef')).rejects.toThrow(/blocked/i);

    // tx.onabort on deleteBlobBytes
    scenarios.mode = 'abort-delete-blob';
    await expect(blockedBackend.deleteBlobBytes('deadbeef')).rejects.toThrow(/aborted/i);

    // tx.onabort on deleteCheckpoint
    scenarios.mode = 'abort-delete-ckpt';
    await expect(blockedBackend.deleteCheckpoint('run-1')).rejects.toThrow(/aborted/i);

    // StorageQuotaError surfaces cleanly on abort with QuotaExceededError
    scenarios.mode = 'quota-delete-abort';
    await expect(blockedBackend.deleteBlobBytes('deadbeef')).rejects.toThrow(StorageQuotaError);
  });

  it('ArtifactBlobStore.pruneMemberKeyMappings() removes mappings whose backing blobs were deleted directly', async () => {
    const backend = new MemoryArtifactBackend({ isDurable: false });
    const store = new ArtifactBlobStore({ backend });
    const ref1 = await store.putBlob({ a: 1 });
    const ref2 = await store.putBlob({ b: 2 });
    store.registerMemberBlob('k1', ref1);
    store.registerMemberBlob('k2', ref2);
    expect(store.getMemberMappingCount()).toBe(2);

    await backend.deleteBlobBytes(ref1.digest);
    const pruned = await store.pruneMemberKeyMappings();
    expect(pruned).toBe(1);
    expect(store.getMemberMappingCount()).toBe(1);

    store.clearAllState();
    expect(store.getMemberMappingCount()).toBe(0);
  });

  it('preserves M3 worker GPU guard and route lifecycle contracts', () => {
    const rfd4Src = readSrc('src/lib/plugins/rfd4-proteina/rfd4.worker.ts');
    expect(rfd4Src).toContain('requestResilientWebGpuDevice');
    expect(rfd4Src).toContain('createDeviceLostGuard');
    expect(rfd4Src).toContain("exclude: ['chromium-experimental-subgroup-matrix', 'subgroup-size-control']");
    expect(rfd4Src).toContain('deviceLostGuard.watch(');
    expect(rfd4Src).toContain('deviceLostGuard.destroy(gpuDevice)');
    expect(rfd4Src).toContain('releaseRfd4GeneratorActivations(generator)');

    const lfSrc = readSrc('src/lib/plugins/localfold-af2/localfold.worker.ts');
    expect(lfSrc).toMatch(/deviceLostGuard\.watch\(dev,\s*\(\)\s*=>\s*\{\s*if\s*\(gpuDevice\s*===\s*dev\)\s*\{\s*releaseCurrentModel\(\);\s*gpuDevice\s*=\s*null;/);
    expect(lfSrc).toContain('signal: ctx.signal');

    const mainPageSrc = readSrc('src/routes/+page.svelte');
    expect(mainPageSrc).toContain("window.addEventListener('pagehide', handlePageHide)");
    expect(mainPageSrc).toContain("window.addEventListener('pageshow', handlePageShow)");
    expect(mainPageSrc).not.toContain("window.addEventListener('beforeunload'");
    expect(mainPageSrc).toContain('scheduler.destroy({ immediate: true })');
    expect(mainPageSrc).toContain('scheduler.destroy()');
    expect(mainPageSrc).not.toContain('if (!activeRunState.leaseHeld)');

    const runnerSrc = readSrc('src/routes/runner/+page.svelte');
    expect(runnerSrc).toContain("window.addEventListener('pagehide', handleUnload)");
    expect(runnerSrc).toContain("window.addEventListener('beforeunload', handleUnload)");
    expect(runnerSrc).toContain('await scheduler.releaseActiveGpu({ force: true })');
    expect(runnerSrc).toContain('runnerQueueTail');
  });

  it('settles releaseActiveGpu fast on worker error event and leaks zero listeners', async () => {
    const listenerCounts: Record<string, number> = { message: 0, error: 0 };
    let terminated = false;

    class ErrorOnDisposeWorker {
      private listeners = new Map<string, Set<(ev: Event) => void>>();
      addEventListener(type: string, cb: (ev: Event) => void) {
        if (!this.listeners.has(type)) this.listeners.set(type, new Set());
        this.listeners.get(type)!.add(cb);
        listenerCounts[type] = this.listeners.get(type)!.size;
      }
      removeEventListener(type: string, cb: (ev: Event) => void) {
        this.listeners.get(type)?.delete(cb);
        listenerCounts[type] = this.listeners.get(type)!.size;
      }
      postMessage(msg: { id: number; type: string }) {
        if (msg.type === 'run') {
          queueMicrotask(() => {
            for (const cb of this.listeners.get('message') ?? []) {
              cb({
                data: {
                  id: msg.id,
                  type: 'result',
                  outputs: {
                    folds: { kind: 'FoldedStructure', id: 'f-err', parentStructureId: 'none', folds: [] },
                  },
                  elapsedMs: 1,
                },
              } as unknown as MessageEvent);
            }
          });
        } else if (msg.type === 'dispose') {
          queueMicrotask(() => {
            for (const cb of [...(this.listeners.get('error') ?? [])]) {
              cb(new Event('error'));
            }
          });
        }
      }
      terminate() {
        terminated = true;
      }
    }
    vi.stubGlobal('Worker', ErrorOnDisposeWorker);

    const scheduler = new ExecutionScheduler({ gpuIdleReleaseMs: 0 });
    await scheduler.runSingleGpuNode(
      { id: 'f', adapterId: 'localfold-af2', params: { model: 'monomer' } },
      {
        sequences: {
          kind: 'SequenceSet',
          id: 'sq-err',
          parentStructureId: 'none',
          sourceModelId: 'sequence-input',
          candidates: [
            { id: 'c1', sequence: 'ACDEFGHIKL', score: null, globalScore: null, sourceModelId: 'sequence-input' },
          ],
        },
      },
      () => {},
    );

    const t0 = performance.now();
    await scheduler.releaseActiveGpu();
    expect(performance.now() - t0).toBeLessThan(250);
    expect(terminated).toBe(true);
    expect(listenerCounts.message).toBe(0);
    expect(listenerCounts.error).toBe(0);
  });

  it('bounds memoKeysByNode and memoNodeByKey across 150+ LRU evictions', async () => {
    const scheduler = new ExecutionScheduler({
      maxMemoEntries: 8,
      maxMemoBytes: 1024 * 1024,
      gpuIdleReleaseMs: 0,
    });

    for (let i = 0; i < 150; i++) {
      await scheduler.run(
        {
          id: `memo-evict-${i}`,
          name: 'MemoEvict',
          nodes: [
            {
              id: `node-${i % 35}`,
              adapterId: 'sequence-input',
              params: { sequence: 'ACDEFGHIKL', label: `seq-${i}` },
            },
          ],
          edges: [],
        },
        () => {},
      );
    }

    expect(scheduler.getMemoStats().entryCount).toBe(8);
    expect(scheduler.getMemoStats().evictionCount).toBe(142);
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    const internal = scheduler as any;
    expect(internal.memoNodeByKey.size).toBe(8);
    expect(internal.memoKeysByNode.size).toBeLessThanOrEqual(8);

    scheduler.setMaxMemoBytes(0);
    expect(internal.memoNodeByKey.size).toBe(0);
    expect(internal.memoKeysByNode.size).toBe(0);
  });

  it('preserves cancelled=true and all outcomes under concurrent commitCollectionItemAtomic races and clears memberKeyToDigest cleanly', async () => {
    const backend = new MemoryArtifactBackend({ isDurable: true });
    const store = new ArtifactBlobStore({ backend });
    const plan = planGeneratorDesigns({ modelId: 'rfd4-proteina', numDesigns: 8, baseSeed: 99 });
    const plannedKeys = plan.items.map((i) => i.key);
    const makeStruct = (id: string): StructureArtifact => ({
      kind: 'StructureArtifact',
      id,
      label: id,
      sourceModelId: 'rfd4-proteina',
      length: 5,
      sequence: 'AAAAA',
      caCoords: new Float32Array(15),
      backbone4Coords: new Float32Array(60),
      pdbText: 'END\n',
      geometry: { length: 5, rg: 8, meanCaDist: 3.8, chainBreaks: 0, clashes: 0, helixPct: 0, sheetPct: 0, coilPct: 100 },
    });

    const baseCollection: StructureCollection = {
      kind: 'Collection',
      schema: 'denovo.collection/v1',
      id: 'init',
      familyKey: plan.familyKey,
      revision: 0,
      memberKind: 'StructureArtifact',
      collectionKind: 'independent-candidates',
      label: 'Batch',
      sourceModelId: 'rfd4-proteina',
      members: [],
      outcomes: plannedKeys.map((k) => ({ key: k, status: 'pending', attempt: 0 })),
      requestedCount: 8,
      complete: false,
    };

    const results = await Promise.all(
      plan.items.map((item, idx) =>
        commitCollectionItemAtomic(store, {
          runId: 'race-cancel-run',
          nodeId: 'gen',
          baseCollection,
          member: {
            key: item.key,
            ordinal: item.ordinal,
            memberKind: 'StructureArtifact',
            lineage: item.lineage,
            summary: { label: `d-${idx}`, residueCount: 5 },
          },
          payload: makeStruct(`d-${idx}`),
          plannedKeys,
          cancelled: idx === 2,
        }),
      ),
    );

    const last = results[results.length - 1];
    expect(last.checkpoint.cancelled).toBe(true);
    expect(last.checkpoint.collection.complete).toBe(false);
    expect(last.checkpoint.collection.outcomes.filter((o) => o.status === 'completed')).toHaveLength(8);

    await saveCollectionCheckpoint(store, last.checkpoint as CollectionCheckpointRecord);
    await clearCollectionCheckpoints(store, 'race-cancel-run');
    store.clearHydratedCache();
    expect(store.getMemberMappingCount()).toBe(0);
    await clearCollectionCheckpoints(store);
    expect((last.checkpoint.collection as DesignCollection<unknown>).members).toHaveLength(8);
  });

  it('Gate 2 regression: scheduler.run() resolves custom pluginRegistry plugins without failing normalizeWorkflowGraph/validateGraph', async () => {
    const customId = 'isolated-custom-cpu';
    const customPlugin: ModelPlugin = {
      id: customId,
      domainId: PROTEIN_DOMAIN_ID,
      manifest: {
        id: customId,
        displayName: 'Isolated CPU',
        shortName: 'IsoCPU',
        stage: 'source',
        runtime: 'cpu-ts',
        estimatedVramMB: 0,
        approxWeightsMB: 0,
        licenseNote: 'MIT',
        description: 'Isolated plugin',
        inputs: {},
        outputs: { sequences: { type: 'SequenceSet' } },
      },
      execution: {
        runtime: 'cpu-ts',
        fallback: { kind: 'none', reason: '' },
        executeCpu: async () => ({
          sequences: {
            kind: 'SequenceSet',
            id: 'iso-seq-1',
            parentStructureId: 'none',
            sourceModelId: customId,
            candidates: [{ id: 'c1', sequence: 'ACDEFGHIKL', score: null, globalScore: null, sourceModelId: customId }],
          } as unknown as never,
        }),
      },
      catalog: { categoryId: 'input', conciseRole: 'Isolated', searchKeywords: ['iso'] },
      cachePolicy: {},
      preflight: () => ({ estimatedVramMB: 0, estimatedDownloadMB: 0, workItems: 1, outputCardinality: { sequences: 1 } }),
      share: { shortCode: 'icp' },
      modelCard: { resolveCard: () => ({ summary: 'iso', citation: '', license: 'MIT', tags: [] }) as unknown as never },
      display: { formatCanvasSummary: () => 'iso' },
    };

    const reg = new PluginRegistry();
    reg.registerDomainPack(proteinBiopolymerDomainPack);
    reg.registerPlugin(customPlugin);

    const scheduler = new ExecutionScheduler({ pluginRegistry: reg, gpuIdleReleaseMs: 0 });
    const res = await scheduler.run(
      {
        id: 'iso-g',
        name: 'Iso',
        nodes: [{ id: 'n1', adapterId: customId, params: {} }],
        edges: [],
      },
      () => {},
    );
    expect(res.status).toBe('completed');
    expect((res.outputsByNode.n1.sequences as SequenceSet).id).toBe('iso-seq-1');
  });

  it('Gate 2 regression: rapid cancel during async spawnWorker serializes worker creation so maxLiveWorkers <= 1', async () => {
    let liveWorkers = 0;
    let maxLiveWorkers = 0;
    let spawnCall = 0;
    let resolveSpawn1Started!: () => void;
    const spawn1Started = new Promise<void>((r) => {
      resolveSpawn1Started = r;
    });
    let resolveSpawn1!: () => void;

    class DeferredWorker {
      private listeners = new Map<string, Set<(ev: MessageEvent) => void>>();
      private isTerminated = false;
      constructor() {
        liveWorkers++;
        if (liveWorkers > maxLiveWorkers) maxLiveWorkers = liveWorkers;
      }
      addEventListener(type: string, cb: (ev: MessageEvent) => void) {
        if (!this.listeners.has(type)) this.listeners.set(type, new Set());
        this.listeners.get(type)!.add(cb);
      }
      removeEventListener(type: string, cb: (ev: MessageEvent) => void) {
        this.listeners.get(type)?.delete(cb);
      }
      postMessage(msg: { id: number; type: string }) {
        if (msg.type === 'dispose') {
          queueMicrotask(() => {
            for (const cb of this.listeners.get('message') ?? []) {
              cb({ data: { id: msg.id, type: 'disposed' } } as MessageEvent);
            }
          });
        } else if (msg.type === 'run') {
          setTimeout(() => {
            for (const cb of this.listeners.get('message') ?? []) {
              cb({
                data: {
                  id: msg.id,
                  type: 'result',
                  outputs: {
                    sequences: {
                      kind: 'SequenceSet',
                      id: `ok-${msg.id}`,
                      parentStructureId: 'none',
                      sourceModelId: 'deferred-spawn-gpu',
                      candidates: [{ id: 'c1', sequence: 'ACDEFGHIKL', score: null, globalScore: null, sourceModelId: 'deferred-spawn-gpu' }],
                    },
                  },
                  elapsedMs: 1,
                },
              } as MessageEvent);
            }
          }, 30);
        }
      }
      terminate() {
        if (!this.isTerminated) {
          this.isTerminated = true;
          liveWorkers = Math.max(0, liveWorkers - 1);
        }
      }
    }

    const deferredPlugin: ModelPlugin = {
      id: 'deferred-spawn-gpu',
      domainId: PROTEIN_DOMAIN_ID,
      manifest: {
        id: 'deferred-spawn-gpu',
        displayName: 'Deferred Spawn GPU',
        shortName: 'DefGPU',
        stage: 'inverse-fold',
        runtime: 'wgsl-custom',
        estimatedVramMB: 128,
        approxWeightsMB: 10,
        licenseNote: 'MIT',
        description: 'Deferred createWorker test plugin',
        inputs: {},
        outputs: { sequences: { type: 'SequenceSet' } },
      },
      execution: {
        runtime: 'wgsl-custom',
        fallback: { kind: 'none', reason: 'WebGPU' },
        createWorker: async () => {
          spawnCall++;
          if (spawnCall === 1) {
            await new Promise<void>((r) => {
              resolveSpawn1 = r;
              resolveSpawn1Started();
            });
          }
          return new DeferredWorker() as unknown as Worker;
        },
      },
      cachePolicy: { cacheStoragePrefixes: ['deferred-spawn-'] },
      preflight: () => ({ estimatedVramMB: 128, estimatedDownloadMB: 10, workItems: 1, outputCardinality: { sequences: 1 } }),
      share: { shortCode: 'dsg' },
      modelCard: { resolveCard: () => ({ summary: 'def', citation: '', license: 'MIT', tags: [] }) as unknown as never },
      catalog: { categoryId: 'inverse-fold', conciseRole: 'Deferred', searchKeywords: ['def'] },
      display: { formatCanvasSummary: () => 'def' },
    };

    const reg = new PluginRegistry();
    reg.registerDomainPack(proteinBiopolymerDomainPack);
    reg.registerPlugin(deferredPlugin);

    const scheduler = new ExecutionScheduler({ pluginRegistry: reg, gpuIdleReleaseMs: 0 });
    const ctrl1 = new AbortController();
    const p1 = scheduler.runSingleGpuNode(
      { id: 'n1', adapterId: 'deferred-spawn-gpu', params: {} },
      {},
      () => {},
      ctrl1.signal,
    );
    await spawn1Started;
    ctrl1.abort();
    await expect(p1).rejects.toThrow(/cancelled/i);

    // Start run 2 immediately while spawn1 is still pending, then release spawn1 at 10ms
    const p2 = scheduler.runSingleGpuNode(
      { id: 'n2', adapterId: 'deferred-spawn-gpu', params: {} },
      {},
      () => {},
    );
    setTimeout(() => resolveSpawn1(), 10);
    const res2 = await p2;
    expect(res2.outputs.sequences.kind).toBe('SequenceSet');
    expect(maxLiveWorkers).toBe(1);
    await scheduler.destroy();
    expect(liveWorkers).toBe(0);
  });

  it('Gate 2 regression: selfhost-server does not clobber ready:false via refreshObservedHealth after unrecycled hung job', async () => {
    const serverPath = resolve(WEB_ROOT, '../server/selfhost-server.mjs');
    const req = createRequire(import.meta.url);
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    const { createSelfhostServer } = req(serverPath) as any;

    const root = mkdtempSync(resolve(os.tmpdir(), 'denovo-gate2-repro-'));
    const buildDir = resolve(root, 'build');
    mkdirSync(buildDir, { recursive: true });
    writeFileSync(resolve(buildDir, 'index.html'), '<html>ok</html>');

    const TOKEN = 'dnv_gate2_repro_token_123456';
    const startCalls: string[] = [];
    const inst = createSelfhostServer({
      host: '127.0.0.1',
      port: 0,
      buildDir,
      apiToken: TOKEN,
      cancelGraceMs: 50,
    });
    const healthy = {
      ready: true,
      gpu: { vendor: 'nvidia', architecture: 'blackwell', description: 'RTX', fallback: false },
      activeAdapter: null,
      error: null,
    };
    inst.setRunnerBridge(
      {
        getHealth: async () => healthy,
        runNode: async (jobId: string) => {
          startCalls.push(jobId);
          if (startCalls.length === 1) {
            return await new Promise(() => {});
          }
          return { outputs: { ok: true, jobId }, elapsedMs: 1 };
        },
        cancel: async () => await new Promise(() => {}),
        releaseGpu: async () => {},
      },
      healthy,
    );

    await new Promise<void>((r) => inst.server.listen(0, '127.0.0.1', r));
    const port = (inst.server.address() as { port: number }).port;
    const open = (label: string) =>
      new Promise<{ req: http.ClientRequest; finished: Promise<string> }>((resolveReq, rejectReq) => {
        const r = http.request(
          {
            host: '127.0.0.1',
            port,
            method: 'POST',
            path: '/api/run-node',
            headers: { Authorization: `Bearer ${TOKEN}`, 'Content-Type': 'application/json' },
          },
          (res) => {
            let buf = '';
            let done = false;
            let rf!: (s: string) => void;
            const finished = new Promise<string>((x) => {
              rf = x;
            });
            res.on('data', (c) => {
              buf += c.toString();
              if (!done && buf.includes('\n\n')) {
                done = true;
                resolveReq({ req: r, finished });
              }
            });
            res.on('end', () => rf(buf));
            res.on('close', () => rf(buf));
          },
        );
        r.on('error', rejectReq);
        r.write(JSON.stringify({ node: { id: label, adapterId: 'gnina', params: {} }, inputs: {} }));
        r.end();
      });

    try {
      const j1 = await open('j1');
      await new Promise((r) => setTimeout(r, 15));
      const j2 = await open('j2');
      await new Promise((r) => setTimeout(r, 15));

      j1.req.destroy();
      const b2 = await j2.finished;
      expect(b2).toContain('event: error');
      expect(startCalls).toHaveLength(1);
    } finally {
      await new Promise<void>((r) => inst.server.close(() => r()));
      rmSync(root, { recursive: true, force: true });
    }
  }, 3000);
});
