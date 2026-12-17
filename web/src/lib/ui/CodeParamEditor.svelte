<script lang="ts">
  import { ADAPTER_REGISTRY } from '$lib/engine/registry';
  import { computeUploadDigest } from '$lib/engine/param-validation';
  import { SANDBOX_LIMITS } from '$lib/sandbox/limits';
  import type { WorkflowNode } from '$lib/engine/types';

  interface Props {
    node: WorkflowNode;
    disabled?: boolean;
    trustScope?: 'untrusted' | 'session' | 'device';
    onUpdate: (nodeId: string, params: Record<string, unknown>) => void;
    onTrustLocalEdit?: (nodeId: string, code: string) => void;
    onOpenReview?: (nodeId: string) => void;
  }

  let {
    node,
    disabled = false,
    trustScope = 'untrusted',
    onUpdate,
    onTrustLocalEdit = undefined,
    onOpenReview = undefined,
  }: Props = $props();

  const manifest = ADAPTER_REGISTRY['code-transform'];
  const modeOptions =
    manifest.paramSchema?.find((f) => f.key === 'mode')?.options ?? [];
  const defaultCode =
    typeof manifest.paramSchema?.find((f) => f.key === 'code')?.defaultValue === 'string'
      ? String(manifest.paramSchema?.find((f) => f.key === 'code')?.defaultValue)
      : '';

  const mode = $derived(String(node.params?.mode ?? 'filter-sequences'));
  const code = $derived(typeof node.params?.code === 'string' ? node.params.code : '');
  const seed = $derived(Number(node.params?.seed ?? 0) || 0);
  const trackLabel = $derived(String(node.params?.trackLabel ?? 'Custom score'));
  const missingScript = $derived(Boolean(node.params?.missingScript));
  const expectedSha = $derived(String(node.params?.expectedScriptSha256 ?? '').trim().toLowerCase());

  const utf8Enc = new TextEncoder();
  const codeBytes = $derived(utf8Enc.encode(code).byteLength);
  const codeLines = $derived(code ? code.split(/\r?\n/).length : 0);
  const scriptSha = $derived(computeUploadDigest(code));
  const overBytes = $derived(codeBytes > SANDBOX_LIMITS.maxScriptBytes);
  const overLines = $derived(codeLines > SANDBOX_LIMITS.maxScriptLines);
  const digestMismatch = $derived(Boolean(expectedSha && code.trim() && scriptSha !== expectedSha));

  function updateField(patch: Record<string, unknown>) {
    onUpdate(node.id, { ...node.params, ...patch });
  }

  function handleCodeInput(ev: Event) {
    // Capture pre-edit trust & import flags BEFORE mutating node params (prevents 1-keystroke trust bypass).
    const wasMissing = missingScript;
    const hadExpectedSha = Boolean(expectedSha);
    const prevTrustScope = trustScope;
    const prevCode = code;

    const nextCode = (ev.currentTarget as HTMLTextAreaElement).value;
    const nextPatch: Record<string, unknown> = { code: nextCode };
    if (nextCode.trim()) {
      nextPatch.missingScript = false;
      if (expectedSha && computeUploadDigest(nextCode) === expectedSha) {
        nextPatch.expectedScriptSha256 = undefined;
      }
    }
    updateField(nextPatch);
    // Auto-trust local edits ONLY when the script before this edit was already trusted, empty,
    // or the built-in default snippet. Imported inline scripts and pasted matches stay untrusted
    // until explicitly approved in ScriptReviewPanel.
    const canAutoTrust =
      !wasMissing &&
      !hadExpectedSha &&
      (prevTrustScope !== 'untrusted' || !prevCode.trim() || prevCode === defaultCode);
    if (canAutoTrust && nextCode.trim()) {
      onTrustLocalEdit?.(node.id, nextCode);
    }
  }
</script>

<div class="ct-editor">
  <div class="ct-row">
    <label class="ct-label" for={`ct-mode-${node.id}`}>Transform mode</label>
    <select
      id={`ct-mode-${node.id}`}
      class="ct-select"
      value={mode}
      {disabled}
      onchange={(e) => updateField({ mode: (e.currentTarget as HTMLSelectElement).value })}
    >
      {#each modeOptions as opt (opt.value)}
        <option value={opt.value}>{opt.label}</option>
      {/each}
    </select>
  </div>

  <div class="ct-trust-bar" class:trusted={trustScope !== 'untrusted'}>
    <span class="ct-trust-pill">
      {#if trustScope === 'device'}
        Trusted (device)
      {:else if trustScope === 'session'}
        Trusted (session)
      {:else}
        Untrusted script
      {/if}
    </span>
    <code class="ct-sha" title={scriptSha}>sha256:{scriptSha.slice(0, 12)}</code>
    {#if trustScope === 'untrusted' && onOpenReview}
      <button
        type="button"
        class="ct-review-btn"
        {disabled}
        onclick={() => onOpenReview?.(node.id)}
      >
        Review &amp; Trust Script
      </button>
    {/if}
  </div>

  {#if missingScript || digestMismatch}
    <div class="ct-warn">
      {#if missingScript && !code.trim()}
        Script not included in shared link; paste source matching
        <code>{expectedSha.slice(0, 12)}…</code>.
      {:else if digestMismatch}
        Script digest <code>{scriptSha.slice(0, 12)}…</code> does not match expected
        <code>{expectedSha.slice(0, 12)}…</code>.
      {/if}
    </div>
  {/if}

  <div class="ct-row">
    <div class="ct-code-head">
      <label class="ct-label" for={`ct-code-${node.id}`}>Script (QuickJS-WASM)</label>
      <span class="ct-meter" class:over={overBytes || overLines}>
        {codeLines}/{SANDBOX_LIMITS.maxScriptLines}L · {codeBytes}/{SANDBOX_LIMITS.maxScriptBytes} B
      </span>
    </div>
    <textarea
      id={`ct-code-${node.id}`}
      class="ct-textarea"
      rows={10}
      spellcheck="false"
      {disabled}
      value={code}
      oninput={handleCodeInput}
      placeholder="return &#123; keep: input.sequences.map(s => s.index) &#125;;"
    ></textarea>
    <p class="ct-hint">
      Globals: <code>input</code>, <code>bio.seq</code>, <code>bio.pdb</code>,
      <code>bio.math</code>, <code>bio.rng(seed)</code>, <code>console.log</code>. Zero network/storage.
      {#if mode === 'assay'}
        <br />
        Assay receives all wired ports on <code>input</code> (<code>folds</code>, <code>counterFolds</code>,
        <code>structure</code>, <code>sequences</code>, <code>metrics</code>, <code>table</code>,
        <code>mutations</code>, <code>track</code>) and returns <code>&#123; pass, composite?, gates? &#125;</code>
        or <code>&#123; rows, columns?, label? &#125;</code>.
      {/if}
    </p>
  </div>

  {#if mode === 'score-residues'}
    <div class="ct-row">
      <label class="ct-label" for={`ct-track-${node.id}`}>Track label</label>
      <input
        id={`ct-track-${node.id}`}
        type="text"
        class="ct-input"
        {disabled}
        value={trackLabel}
        maxlength={64}
        oninput={(e) => updateField({ trackLabel: (e.currentTarget as HTMLInputElement).value })}
      />
    </div>
  {/if}

  <div class="ct-row">
    <label class="ct-label" for={`ct-seed-${node.id}`}>PRNG seed</label>
    <input
      id={`ct-seed-${node.id}`}
      type="number"
      class="ct-input"
      min={0}
      max={4294967295}
      step={1}
      {disabled}
      value={seed}
      oninput={(e) => {
        const n = Math.max(0, Math.min(4294967295, Math.floor(Number((e.currentTarget as HTMLInputElement).value) || 0)));
        updateField({ seed: n });
      }}
    />
  </div>
</div>

<style>
  .ct-editor {
    display: flex;
    flex-direction: column;
    gap: 10px;
    grid-column: 1 / -1;
  }
  .ct-row {
    display: flex;
    flex-direction: column;
    gap: 4px;
  }
  .ct-code-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
  }
  .ct-label {
    font-size: 11px;
    font-weight: 600;
    color: var(--ink-muted, #556070);
  }
  .ct-meter {
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 10px;
    color: var(--ink-muted, #556070);
  }
  .ct-meter.over {
    color: #b91c1c;
    font-weight: 600;
  }
  .ct-select,
  .ct-input,
  .ct-textarea {
    width: 100%;
    box-sizing: border-box;
    border: 1px solid var(--line, #d5dbe3);
    border-radius: 6px;
    background: var(--surface, #fff);
    color: var(--ink, #17202a);
    font-size: 12px;
    padding: 6px 8px;
  }
  .ct-textarea {
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 11.5px;
    line-height: 1.45;
    resize: vertical;
    min-height: 140px;
  }
  .ct-trust-bar {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 6px;
    padding: 6px 8px;
    border-radius: 6px;
    border: 1px solid #f59e0b;
    background: #fffbeb;
    font-size: 11px;
  }
  .ct-trust-bar.trusted {
    border-color: #10b981;
    background: #ecfdf5;
  }
  .ct-trust-pill {
    font-weight: 600;
    color: #92400e;
  }
  .ct-trust-bar.trusted .ct-trust-pill {
    color: #065f46;
  }
  .ct-sha {
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 10px;
    color: #475569;
  }
  .ct-review-btn {
    margin-left: auto;
    border: 1px solid #d97706;
    background: #d97706;
    color: #fff;
    border-radius: 5px;
    padding: 3px 8px;
    font-size: 11px;
    font-weight: 600;
    cursor: pointer;
  }
  .ct-review-btn:hover:not(:disabled) {
    background: #b45309;
  }
  .ct-warn {
    padding: 6px 8px;
    border-radius: 6px;
    border: 1px solid #fca5a5;
    background: #fef2f2;
    color: #991b1b;
    font-size: 11px;
  }
  .ct-hint {
    margin: 0;
    font-size: 10.5px;
    color: var(--ink-muted, #64748b);
    line-height: 1.4;
  }
</style>
