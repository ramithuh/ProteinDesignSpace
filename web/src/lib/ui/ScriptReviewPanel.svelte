<script lang="ts">
  export interface ScriptReviewItem {
    nodeId: string;
    label: string;
    code: string;
    scriptSha256: string;
    bytes: number;
    lines: number;
    previousTrustedCode?: string | null;
  }

  interface Props {
    items: ScriptReviewItem[];
    willRunAfterTrust?: boolean;
    onTrust: (items: ScriptReviewItem[], rememberOnDevice: boolean) => void;
    onCancel: () => void;
  }

  let {
    items,
    willRunAfterTrust = false,
    onTrust,
    onCancel,
  }: Props = $props();

  let rememberOnDevice = $state(false);

  // Reveal BiDi overrides and zero-width invisible characters so visually spoofed scripts are obvious.
  const HIDDEN_CHAR_RE = /[\u200B-\u200F\u202A-\u202E\u2066-\u2069\uFEFF]/g;

  function hasHiddenChars(src: string): boolean {
    HIDDEN_CHAR_RE.lastIndex = 0;
    return HIDDEN_CHAR_RE.test(src);
  }

  function formatScriptForReview(src: string): string {
    return src.replace(HIDDEN_CHAR_RE, (ch) => {
      const hex = ch.codePointAt(0)?.toString(16).toUpperCase().padStart(4, '0') ?? '????';
      return `[U+${hex}]`;
    });
  }
</script>

<div class="sr-backdrop" role="dialog" aria-modal="true" aria-label="Review and trust script">
  <div class="sr-card">
    <header class="sr-head">
      <div>
        <h3 class="sr-title">Review &amp; Trust Sandboxed Script{items.length === 1 ? '' : 's'}</h3>
        <p class="sr-sub">
          Scripts run in an isolated QuickJS-WASM worker (64 MiB heap, deterministic CPU budget, ambient network/storage APIs blocked). Review the exact source before executing.
        </p>
      </div>
      <button type="button" class="sr-close" aria-label="Close" onclick={onCancel}>×</button>
    </header>

    <div class="sr-list">
      {#each items as item (item.nodeId)}
        <section class="sr-item">
          <div class="sr-meta">
            <span class="sr-node">{item.label} (<code>{item.nodeId}</code>)</span>
            <span class="sr-stats">{item.lines} lines · {item.bytes} bytes</span>
          </div>
          <div class="sr-hash">
            SHA-256: <code>{item.scriptSha256}</code>
          </div>
          {#if hasHiddenChars(item.code)}
            <div class="sr-bidi-warn">
              Warning: Script contains invisible or bidirectional Unicode control characters (escaped below as <code>[U+XXXX]</code>).
            </div>
          {/if}
          {#if item.previousTrustedCode && item.previousTrustedCode !== item.code}
            <details class="sr-diff">
              <summary>Changed since last trusted version of this node</summary>
              <pre class="sr-pre sr-prev">{formatScriptForReview(item.previousTrustedCode)}</pre>
            </details>
          {/if}
          <pre class="sr-pre">{formatScriptForReview(item.code)}</pre>
        </section>
      {/each}
    </div>

    <footer class="sr-foot">
      <label class="sr-check">
        <input type="checkbox" bind:checked={rememberOnDevice} />
        <span>Remember trust for this exact SHA-256 on this device (localStorage)</span>
      </label>
      <div class="sr-actions">
        <button type="button" class="sr-btn secondary" onclick={onCancel}>Cancel</button>
        <button
          type="button"
          class="sr-btn primary"
          onclick={() => onTrust(items, rememberOnDevice)}
        >
          {willRunAfterTrust ? 'Trust & Run' : 'Trust Script'}
        </button>
      </div>
    </footer>
  </div>
</div>

<style>
  .sr-backdrop {
    position: fixed;
    inset: 0;
    z-index: 950;
    background: rgba(15, 23, 42, 0.55);
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 16px;
  }
  .sr-card {
    width: min(700px, 100%);
    max-height: 85vh;
    display: flex;
    flex-direction: column;
    background: #ffffff;
    color: #0f172a;
    border: 1px solid #cbd5e1;
    border-radius: 12px;
    box-shadow: 0 20px 50px rgba(15, 23, 42, 0.25);
    overflow: hidden;
  }
  .sr-head {
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 12px;
    padding: 14px 16px;
    border-bottom: 1px solid #e2e8f0;
  }
  .sr-title {
    margin: 0;
    font-size: 15px;
    font-weight: 700;
  }
  .sr-sub {
    margin: 4px 0 0;
    font-size: 12px;
    color: #475569;
    line-height: 1.45;
  }
  .sr-close {
    border: none;
    background: transparent;
    font-size: 20px;
    line-height: 1;
    color: #64748b;
    cursor: pointer;
  }
  .sr-list {
    padding: 12px 16px;
    overflow-y: auto;
    display: flex;
    flex-direction: column;
    gap: 12px;
  }
  .sr-item {
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    padding: 10px 12px;
    background: #f8fafc;
    display: flex;
    flex-direction: column;
    gap: 6px;
  }
  .sr-meta {
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 12px;
    font-weight: 600;
  }
  .sr-stats {
    font-weight: 500;
    color: #475569;
  }
  .sr-hash {
    font-size: 11px;
    color: #334155;
    word-break: break-all;
  }
  .sr-bidi-warn {
    padding: 6px 8px;
    border-radius: 6px;
    border: 1px solid #f59e0b;
    background: #fffbeb;
    color: #92400e;
    font-size: 11px;
    line-height: 1.4;
  }
  .sr-pre {
    margin: 0;
    padding: 10px;
    border-radius: 6px;
    background: #0f172a;
    color: #f8fafc;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 11.5px;
    line-height: 1.45;
    max-height: 240px;
    overflow: auto;
    white-space: pre;
  }
  .sr-diff summary {
    font-size: 11px;
    color: #b45309;
    cursor: pointer;
    margin-bottom: 4px;
  }
  .sr-prev {
    background: #334155;
    max-height: 120px;
  }
  .sr-foot {
    padding: 12px 16px;
    border-top: 1px solid #e2e8f0;
    display: flex;
    flex-direction: column;
    gap: 10px;
    background: #fff;
  }
  .sr-check {
    display: flex;
    align-items: center;
    gap: 8px;
    font-size: 12px;
    color: #334155;
    cursor: pointer;
  }
  .sr-actions {
    display: flex;
    justify-content: flex-end;
    gap: 8px;
  }
  .sr-btn {
    border-radius: 7px;
    padding: 7px 14px;
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
  }
  .sr-btn.secondary {
    border: 1px solid #cbd5e1;
    background: #fff;
    color: #334155;
  }
  .sr-btn.primary {
    border: 1px solid #0f766e;
    background: #0f766e;
    color: #fff;
  }
  .sr-btn.primary:hover {
    background: #115e59;
  }
</style>
