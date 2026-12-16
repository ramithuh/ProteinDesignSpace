// Hash-keyed script trust store for `code-transform`.
// Trust is keyed by exact UTF-8 SHA-256 (`computeUploadDigest(code)`), NEVER by node ID or URL param.
// Session trust is in-memory; device trust is opt-in, persisted in localStorage, capped at 64 hashes.

import { computeUploadDigest } from '$lib/engine/param-validation';

export const TRUSTED_SCRIPTS_STORAGE_KEY = 'denovo-trusted-scripts-v1';
export const MAX_DEVICE_TRUSTED_SCRIPTS = 64;
const SHA256_RE = /^[0-9a-f]{64}$/;

export function computeScriptSha256(code: string): string {
  return computeUploadDigest(code);
}

export interface UntrustedScriptNodeInfo {
  nodeId: string;
  label?: string;
  scriptSha256: string;
}

export class UntrustedScriptError extends Error {
  readonly code = 'UNTRUSTED_SCRIPT';
  readonly nodes: readonly UntrustedScriptNodeInfo[];

  constructor(nodes: readonly UntrustedScriptNodeInfo[], message?: string) {
    const summary =
      message ??
      `Refusing to run ${nodes.length} untrusted code-transform script${nodes.length === 1 ? '' : 's'} (${nodes
        .map((n) => `${n.nodeId}:${n.scriptSha256.slice(0, 12)}`)
        .join(', ')}). Open the Review panel to inspect and explicitly trust before running.`;
    super(summary);
    this.name = 'UntrustedScriptError';
    this.nodes = nodes.map((n) => Object.freeze({ ...n }));
  }
}

export class ScriptTrustStore {
  private readonly sessionHashes = new Set<string>();
  private readonly deviceHashes: string[] = [];
  private readonly lastTrustedSourceByNode = new Map<string, string>();
  private readonly listeners = new Set<() => void>();
  private readonly enableStorage: boolean;

  constructor(opts?: { enableStorage?: boolean }) {
    this.enableStorage = opts?.enableStorage ?? true;
    this.loadDeviceHashes();
  }

  private loadDeviceHashes(): void {
    if (!this.enableStorage || typeof localStorage === 'undefined') return;
    try {
      const raw = localStorage.getItem(TRUSTED_SCRIPTS_STORAGE_KEY);
      if (!raw) return;
      const parsed: unknown = JSON.parse(raw);
      if (!Array.isArray(parsed)) return;
      for (const item of parsed) {
        if (typeof item === 'string' && SHA256_RE.test(item) && !this.deviceHashes.includes(item)) {
          this.deviceHashes.push(item);
          if (this.deviceHashes.length >= MAX_DEVICE_TRUSTED_SCRIPTS) break;
        }
      }
    } catch {
      // Ignore corrupt or unavailable localStorage
    }
  }

  private persistDeviceHashes(): void {
    if (!this.enableStorage || typeof localStorage === 'undefined') return;
    try {
      localStorage.setItem(TRUSTED_SCRIPTS_STORAGE_KEY, JSON.stringify(this.deviceHashes));
    } catch {
      // Ignore quota / privacy mode storage errors
    }
  }

  private notify(): void {
    for (const fn of this.listeners) {
      try {
        fn();
      } catch {
        /* ignore subscriber errors */
      }
    }
  }

  subscribe(fn: () => void): () => void {
    this.listeners.add(fn);
    return () => {
      this.listeners.delete(fn);
    };
  }

  isTrusted(sha256: string): boolean {
    const norm = sha256.trim().toLowerCase();
    if (!SHA256_RE.test(norm)) return false;
    return this.sessionHashes.has(norm) || this.deviceHashes.includes(norm);
  }

  isCodeTrusted(code: string): boolean {
    return this.isTrusted(computeScriptSha256(code));
  }

  getTrustScope(sha256: string): 'device' | 'session' | 'untrusted' {
    const norm = sha256.trim().toLowerCase();
    if (!SHA256_RE.test(norm)) return 'untrusted';
    if (this.deviceHashes.includes(norm)) return 'device';
    if (this.sessionHashes.has(norm)) return 'session';
    return 'untrusted';
  }

  trustSession(sha256: string, opts?: { nodeId?: string; code?: string }): void {
    const norm = sha256.trim().toLowerCase();
    if (!SHA256_RE.test(norm)) {
      throw new Error(`Invalid script SHA-256 digest: "${sha256}"`);
    }
    this.sessionHashes.add(norm);
    if (opts?.nodeId && typeof opts.code === 'string') {
      this.lastTrustedSourceByNode.set(opts.nodeId, opts.code);
    }
    this.notify();
  }

  trustCodeForSession(code: string, nodeId?: string): string {
    const hash = computeScriptSha256(code);
    this.trustSession(hash, nodeId ? { nodeId, code } : undefined);
    return hash;
  }

  trustDevice(sha256: string, opts?: { nodeId?: string; code?: string }): void {
    const norm = sha256.trim().toLowerCase();
    if (!SHA256_RE.test(norm)) {
      throw new Error(`Invalid script SHA-256 digest: "${sha256}"`);
    }
    this.sessionHashes.add(norm);
    const existingIdx = this.deviceHashes.indexOf(norm);
    if (existingIdx !== -1) {
      this.deviceHashes.splice(existingIdx, 1);
    }
    this.deviceHashes.push(norm);
    while (this.deviceHashes.length > MAX_DEVICE_TRUSTED_SCRIPTS) {
      this.deviceHashes.shift();
    }
    if (opts?.nodeId && typeof opts.code === 'string') {
      this.lastTrustedSourceByNode.set(opts.nodeId, opts.code);
    }
    this.persistDeviceHashes();
    this.notify();
  }

  trustCodeForDevice(code: string, nodeId?: string): string {
    const hash = computeScriptSha256(code);
    this.trustDevice(hash, nodeId ? { nodeId, code } : undefined);
    return hash;
  }

  revoke(sha256: string): void {
    const norm = sha256.trim().toLowerCase();
    this.sessionHashes.delete(norm);
    const idx = this.deviceHashes.indexOf(norm);
    if (idx !== -1) {
      this.deviceHashes.splice(idx, 1);
      this.persistDeviceHashes();
    }
    this.notify();
  }

  clearSession(): void {
    this.sessionHashes.clear();
    this.notify();
  }

  getLastTrustedSource(nodeId: string): string | null {
    return this.lastTrustedSourceByNode.get(nodeId) ?? null;
  }
}
