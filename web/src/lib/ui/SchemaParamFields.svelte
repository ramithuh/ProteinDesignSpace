<script lang="ts">
  import NumericInput from './NumericInput.svelte';
  import {
    fieldToNumericSpec,
    isValidResidueSelectorToken,
    validateResidueMappingSyntax,
  } from '$lib/engine/param-schema';
  import {
    validateContigSyntax,
    validateRfd3HotspotsSyntax,
    validateTiedPositions,
    type NumericFieldSpec,
  } from '$lib/engine/param-validation';
  import { ADAPTER_REGISTRY } from '$lib/engine/registry';
  import { parseSmilesInput } from '$lib/plugins/admet-ai/helpers';
  import { resolveStepRule } from '$lib/engine/step-policy';
  import type {
    AdapterParamField,
    AdapterParamOption,
    ConnectedInputSourceInfo,
  } from '$lib/engine/types';

  interface Props {
    fields: AdapterParamField[];
    params: Record<string, unknown>;
    /** Optional adapter ID enabling Model-Card-backed mode-aware sampling step bounds. */
    adapterId?: string;
    disabled?: boolean;
    /** Optional active mode ID (used to evaluate mode-scoped `warnBelow` guardrails). */
    activeMode?: string | null;
    /** Optional per-field select option overrides (e.g. family-dependent MPNN checkpoints). */
    optionOverrides?: Record<string, AdapterParamOption[]>;
    /** Optional per-field NumericFieldSpec overrides (e.g. dynamic max or warnBelow). */
    numericSpecOverrides?: Record<string, Partial<NumericFieldSpec>>;
    /** Optional field keys to force into disabled/muted state. */
    disabledKeys?: readonly string[];
    /** Active upstream edge metadata keyed by destination input port name. */
    connectedInputSources?: Record<string, ConnectedInputSourceInfo>;
    /** Optional callback to disconnect an upstream edge from an input port. */
    onDisconnectPort?: (portName: string) => void;
    onChange: (key: string, value: unknown) => void;
  }

  let {
    fields,
    params,
    adapterId = undefined,
    disabled = false,
    activeMode = undefined,
    optionOverrides = undefined,
    numericSpecOverrides = undefined,
    disabledKeys = [],
    connectedInputSources = undefined,
    onDisconnectPort = undefined,
    onChange,
  }: Props = $props();

  const VALID_AA_SET = new Set('ACDEFGHIKLMNPQRSTVWYX'.split(''));

  function getBoundPorts(field: AdapterParamField): readonly string[] {
    if (!field.boundByPort) return [];
    return typeof field.boundByPort === 'string' ? [field.boundByPort] : field.boundByPort;
  }

  function resolveBoundSource(field: AdapterParamField): ConnectedInputSourceInfo | null {
    if (!connectedInputSources) return null;
    for (const port of getBoundPorts(field)) {
      const hit = connectedInputSources[port];
      if (hit) return hit;
    }
    return null;
  }

  function shouldRenderField(field: AdapterParamField): boolean {
    if (field.role === 'portExtractor' && getBoundPorts(field).length > 0) {
      return resolveBoundSource(field) !== null;
    }
    return true;
  }

  function isFieldDisabled(key: string): boolean {
    return disabled || disabledKeys.includes(key);
  }

  function resolveCurrentMode(): string | null {
    if (activeMode !== undefined && activeMode !== null && activeMode.trim() !== '') {
      return activeMode.trim();
    }
    for (const key of ['mode', 'taskMode', 'msaMode', 'variant', 'inputMode']) {
      const raw = params[key];
      if (raw !== undefined && raw !== null && String(raw).trim() !== '') {
        return String(raw).trim();
      }
      const field = fields.find((f) => f.key === key);
      if (field && typeof field.defaultValue === 'string' && field.defaultValue.trim()) {
        return field.defaultValue.trim();
      }
    }
    return null;
  }

  function resolveStepRuleForField(field: AdapterParamField) {
    if (!adapterId) return null;
    const resolved = resolveStepRule(adapterId, params);
    if (!resolved || resolved.envelope.paramKey !== field.key) return null;
    return resolved.rule;
  }

  function resolveNumericSpec(field: AdapterParamField): NumericFieldSpec {
    let spec = fieldToNumericSpec(field, resolveCurrentMode());
    const stepRule = resolveStepRuleForField(field);
    if (stepRule) {
      const nextMin = Math.max(spec.min, stepRule.minSafeSteps);
      const nextMax = Math.min(spec.max, stepRule.maxSteps);
      const fixValue = Math.max(nextMin, Math.min(stepRule.upstreamDefault, nextMax));
      const shouldPopulateWarnBelow =
        !spec.warnBelow &&
        (stepRule.recommendedMinSteps > stepRule.minSafeSteps || stepRule.recommendedMinSteps > 0);
      spec = {
        ...spec,
        min: nextMin,
        max: nextMax,
        ...(shouldPopulateWarnBelow
          ? {
              warnBelow: {
                threshold: stepRule.recommendedMinSteps,
                message: stepRule.rationale,
                fixValue,
              },
            }
          : {}),
      };
    }
    const override = numericSpecOverrides?.[field.key];
    return override ? { ...spec, ...override } : spec;
  }

  function resolveNumericFixAction(
    field: AdapterParamField,
    numSpec: NumericFieldSpec,
    curNumVal: number,
  ): { value: number; isError: boolean; label: string } | null {
    if (!Number.isFinite(curNumVal)) return null;
    if (curNumVal < numSpec.min) {
      const stepRule = resolveStepRuleForField(field);
      const preferred =
        stepRule !== null
          ? Math.min(stepRule.upstreamDefault, numSpec.max)
          : (numSpec.warnBelow?.fixValue ?? numSpec.min);
      const target = Math.max(numSpec.min, Math.min(numSpec.max, preferred));
      const isDefaultTarget =
        (stepRule !== null && target === Math.min(stepRule.upstreamDefault, numSpec.max)) ||
        (numSpec.warnBelow?.fixValue !== undefined && target === numSpec.warnBelow.fixValue);
      return {
        value: target,
        isError: true,
        label: isDefaultTarget ? `Reset to ${target}` : `Set ${target}`,
      };
    }
    if (
      numSpec.warnBelow &&
      numSpec.warnBelow.fixValue !== undefined &&
      curNumVal < numSpec.warnBelow.threshold
    ) {
      return {
        value: numSpec.warnBelow.fixValue,
        isError: false,
        label: `Reset to ${numSpec.warnBelow.fixValue}`,
      };
    }
    return null;
  }

  function resolveSelectOptions(field: AdapterParamField): AdapterParamOption[] {
    return optionOverrides?.[field.key] ?? field.options ?? [];
  }

  function resolveSelectValue(field: AdapterParamField, opts: AdapterParamOption[]): string {
    const raw = String(params[field.key] ?? field.defaultValue ?? '');
    if (opts.length === 0 || opts.some((o) => o.value === raw)) {
      return raw;
    }
    return opts[0].value;
  }

  function parseResidueTokens(raw: unknown): string[] {
    return String(raw ?? '')
      .split(/[,\s]+/)
      .map((s) => s.trim())
      .filter(Boolean);
  }

  function removeResidueTokenAt(key: string, idx: number) {
    const tokens = parseResidueTokens(params[key]);
    tokens.splice(idx, 1);
    onChange(key, tokens.join(', '));
  }

  function parseAaTokens(raw: unknown): Array<{ char: string; valid: boolean }> {
    const compact = String(raw ?? '')
      .toUpperCase()
      .replace(/[\s,;]+/g, '');
    const seen = new Set<string>();
    const out: Array<{ char: string; valid: boolean }> = [];
    for (const ch of compact) {
      if (seen.has(ch)) continue;
      seen.add(ch);
      out.push({ char: ch, valid: VALID_AA_SET.has(ch) });
    }
    return out;
  }

  function removeAaChar(key: string, target: string) {
    const next = String(params[key] ?? '')
      .toUpperCase()
      .split('')
      .filter((ch) => ch !== target)
      .join('');
    onChange(key, next);
  }

  function labelWithUnit(field: AdapterParamField): string {
    if (field.unit && !field.label.includes(field.unit)) {
      return `${field.label} (${field.unit})`;
    }
    return field.label;
  }

  let crossValidateErrors = $derived.by((): string[] => {
    if (!adapterId || !Object.hasOwn(ADAPTER_REGISTRY, adapterId)) return [];
    const manifest = ADAPTER_REGISTRY[adapterId];
    if (!manifest?.crossValidate) return [];
    const connectedInputs = new Set(Object.keys(connectedInputSources ?? {}));
    try {
      return manifest.crossValidate(params, { connectedInputs }) ?? [];
    } catch (err) {
      return [err instanceof Error ? err.message : 'Parameter cross-validation failed.'];
    }
  });

  function resolveFieldInlineError(field: AdapterParamField, rawVal: string): string | null {
    if (field.key === 'tiedPositions') return validateTiedPositions(rawVal);
    if (field.key === 'residueMapping') return validateResidueMappingSyntax(rawVal);
    if (field.key === 'ccdCode' && adapterId === 'molecule-input') {
      const trimmed = rawVal.trim().toUpperCase();
      if (!/^[A-Z0-9]{1,5}$/.test(trimmed)) {
        return (
          crossValidateErrors.find((m) => /ccd/i.test(m)) ??
          'Enter a 1–5 character alphanumeric RCSB CCD code (e.g. STI, ATP, BTN).'
        );
      }
      return null;
    }
    if (field.key === 'dockLigandCcd' && adapterId === 'gnina') {
      const trimmed = rawVal.trim().toUpperCase();
      if (trimmed && !/^[A-Z0-9]{1,5}$/.test(trimmed)) {
        return `Invalid Ligand CCD code "${trimmed}" (expected 1–5 alphanumeric characters, e.g. BTN, ATP, I4B).`;
      }
      return null;
    }
    if (field.key === 'contig' && (adapterId === 'rfdiffusion' || adapterId === 'rfd3')) {
      return validateContigSyntax(rawVal, adapterId).error;
    }
    if (field.key === 'smiles' && (adapterId === 'admet-ai' || adapterId === 'molecule-input')) {
      if (rawVal.trim()) {
        try {
          parseSmilesInput(rawVal);
          return null;
        } catch (err) {
          return err instanceof Error ? err.message : String(err);
        }
      }
      return crossValidateErrors.find((m) => /smiles/i.test(m)) ?? null;
    }
    if (field.key === 'molText' && (adapterId === 'aimnet2' || adapterId === 'molecule-input')) {
      if (!rawVal.trim()) {
        return crossValidateErrors.find((m) => /molText|SDF\s*\/\s*XYZ/i.test(m)) ?? null;
      }
      return null;
    }
    if (field.key === 'charge' && adapterId === 'aimnet2') {
      return crossValidateErrors.find((m) => /charge/i.test(m)) ?? null;
    }
    return null;
  }
</script>

{#each fields.filter(shouldRenderField) as field (field.key)}
  {@const boundSource = resolveBoundSource(field)}
  {@const isBoundFallback = field.role === 'inputFallback' && boundSource !== null}
  {@const fieldDisabled = isFieldDisabled(field.key) || isBoundFallback}
  {#if isBoundFallback && boundSource && (field.kind === 'textarea' || field.kind === 'text')}
    {@const savedInline = String(params[field.key] ?? '').trim()}
    <div class="upstream-binding-card full" role="status">
      <div class="ubc-head">
        <span class="ubc-dot" aria-hidden="true"></span>
        <span class="ubc-title">
          {field.label}
        </span>
        <span class="ubc-pill">← {boundSource.portName} · {boundSource.fromLabel}</span>
      </div>
      {#if boundSource.summary}
        <div class="ubc-summary">{boundSource.summary}</div>
      {/if}
      <div class="ubc-foot">
        <span class="field-hint">
          {#if savedInline}
            Saved inline text is bypassed while <code>{boundSource.portName}</code> is connected.
          {:else}
            Driven by connected <code>{boundSource.portName}</code> port (inline input hidden while wired).
          {/if}
        </span>
        <div class="ubc-actions">
          {#if savedInline}
            <button
              type="button"
              class="sample-btn"
              {disabled}
              onclick={() => onChange(field.key, '')}
            >
              Clear saved inline
            </button>
          {/if}
          {#if onDisconnectPort}
            <button
              type="button"
              class="sample-btn"
              {disabled}
              onclick={() => onDisconnectPort(boundSource.portName)}
            >
              Disconnect
            </button>
          {/if}
        </div>
      </div>
    </div>
  {:else if field.kind === 'number' || field.kind === 'integer'}
    {@const numSpec = resolveNumericSpec(field)}
    {@const curNumVal = Number(params[field.key] ?? field.defaultValue ?? numSpec.defaultValue)}
    {@const fixAction = isBoundFallback ? null : resolveNumericFixAction(field, numSpec, curNumVal)}
    <label class="schema-field">
      <span class="label-row">
        <span>{labelWithUnit(field)}</span>
        {#if isBoundFallback && boundSource}
          <span class="bound-badge" title={`Overridden by ${boundSource.fromLabel}`}>
            Derived from ← {boundSource.portName}
          </span>
        {:else if field.upstreamDefaultHint}
          <span class="default-badge" title={field.upstreamDefaultHint}>{field.upstreamDefaultHint}</span>
        {/if}
      </span>
      <NumericInput
        disabled={fieldDisabled}
        id={`param-${field.key}`}
        name={field.key}
        ariaLabel={field.label}
        spec={numSpec}
        value={curNumVal}
        onChange={(v) => onChange(field.key, v)}
      />
      {#if fixAction}
        <button
          type="button"
          class="warn-fix-btn"
          class:err-fix-btn={fixAction.isError}
          disabled={fieldDisabled}
          onclick={() => onChange(field.key, fixAction.value)}
        >
          {fixAction.label}
        </button>
      {/if}
      {#if field.description}
        <span class="field-hint">{field.description}</span>
      {/if}
    </label>
  {:else if field.kind === 'boolean'}
    <div class="bool-wrap full">
      <label class="inline-check" class:is-muted={fieldDisabled}>
        <input
          type="checkbox"
          id={`param-${field.key}`}
          name={field.key}
          disabled={fieldDisabled}
          checked={Boolean(params[field.key] ?? field.defaultValue)}
          onchange={(e) => onChange(field.key, e.currentTarget.checked)}
        />
        <span>{field.label}</span>
        {#if field.upstreamDefaultHint}
          <span class="default-badge" title={field.upstreamDefaultHint}>{field.upstreamDefaultHint}</span>
        {/if}
      </label>
      {#if field.description}
        <span class="field-hint">{field.description}</span>
      {/if}
    </div>
  {:else if field.kind === 'select'}
    {@const opts = resolveSelectOptions(field)}
    <label class="schema-field wide">
      <span class="label-row">
        <span>{field.label}</span>
        {#if field.upstreamDefaultHint}
          <span class="default-badge" title={field.upstreamDefaultHint}>{field.upstreamDefaultHint}</span>
        {/if}
      </span>
      <select
        id={`param-${field.key}`}
        name={field.key}
        disabled={fieldDisabled}
        value={resolveSelectValue(field, opts)}
        onchange={(e) => onChange(field.key, e.currentTarget.value)}
      >
        {#each opts as opt (opt.value)}
          <option value={opt.value}>{opt.label}{opt.hint ? ` — ${opt.hint}` : ''}</option>
        {/each}
      </select>
      {#if field.description}
        <span class="field-hint">{field.description}</span>
      {/if}
    </label>
  {:else if field.kind === 'textarea'}
    {@const rawVal = String(params[field.key] ?? field.defaultValue ?? '')}
    {@const hasText = rawVal.trim().length > 0}
    {@const sampleVal = field.samplePreset !== undefined ? String(field.samplePreset.value ?? '') : null}
    {@const isSampleActive = sampleVal !== null && hasText && rawVal.trim() === sampleVal.trim()}
    {@const textareaErr = resolveFieldInlineError(field, rawVal)}
    <div class="schema-field full">
      <div class="label-row label-row-between">
        <label class="label-row" for={`param-${field.key}`}>
          <span>{field.label}</span>
          {#if isSampleActive}
            <span class="sample-active-badge">Sample active</span>
          {:else if field.upstreamDefaultHint}
            <span class="default-badge" title={field.upstreamDefaultHint}>{field.upstreamDefaultHint}</span>
          {/if}
        </label>
        {#if field.samplePreset || (field.role === 'inputFallback' && hasText)}
          <div class="field-actions">
            {#if field.samplePreset && !isSampleActive}
              <button
                type="button"
                class="sample-btn"
                title={field.samplePreset.label}
                disabled={fieldDisabled}
                onclick={() => onChange(field.key, field.samplePreset!.value)}
              >
                Load sample
              </button>
            {/if}
            {#if hasText && field.role === 'inputFallback'}
              <button
                type="button"
                class="sample-btn"
                disabled={fieldDisabled}
                onclick={() => onChange(field.key, '')}
              >
                Clear
              </button>
            {/if}
          </div>
        {/if}
      </div>
      <textarea
        id={`param-${field.key}`}
        name={field.key}
        rows="3"
        spellcheck="false"
        class:input-error={Boolean(textareaErr)}
        aria-invalid={textareaErr ? 'true' : undefined}
        disabled={fieldDisabled}
        placeholder={field.placeholder ?? ''}
        value={rawVal}
        oninput={(e) => onChange(field.key, e.currentTarget.value)}
      ></textarea>
      {#if textareaErr}
        <span class="field-hint err" role="alert">{textareaErr}</span>
      {:else if field.description}
        <span class="field-hint">{field.description}</span>
      {/if}
    </div>
  {:else if field.kind === 'residue-list'}
    {@const rawListVal = String(params[field.key] ?? field.defaultValue ?? '')}
    {@const tokens = parseResidueTokens(params[field.key])}
    {@const rfd3HotspotErr =
      field.key === 'hotspots' && adapterId === 'rfd3'
        ? validateRfd3HotspotsSyntax(rawListVal).error
        : null}
    {@const invalidListTokens = tokens.filter(
      (tok) =>
        !isValidResidueSelectorToken(tok, {
          allowBareChain: Boolean(field.allowBareChain),
          allowLigandRef: field.studioRole === 'crop',
        }),
    )}
    {@const listErr =
      rfd3HotspotErr ??
      (invalidListTokens.length > 0
        ? `Invalid token${invalidListTokens.length > 1 ? 's' : ''}: ${invalidListTokens.join(', ')} (expected e.g. ${field.allowBareChain ? 'A, A10, or A12-15' : 'A10 or A12-15'}).`
        : null)}
    <div class="chip-field full">
      <label class="schema-field">
        <span class="label-row">
          <span>{field.label}</span>
          {#if field.upstreamDefaultHint}
            <span class="default-badge" title={field.upstreamDefaultHint}>{field.upstreamDefaultHint}</span>
          {/if}
        </span>
        <input
          type="text"
          id={`param-${field.key}`}
          name={field.key}
          class:input-error={Boolean(listErr)}
          aria-invalid={listErr ? 'true' : undefined}
          disabled={fieldDisabled}
          placeholder={field.placeholder ?? 'e.g. A10, A12-15'}
          value={rawListVal}
          oninput={(e) => onChange(field.key, e.currentTarget.value)}
        />
      </label>
      {#if tokens.length > 0}
        <div class="res-chips">
          {#each tokens as tok, i (`res_${field.key}_${tok}_${i}`)}
            {@const badTok =
              (field.key === 'hotspots' && adapterId === 'rfd3'
                ? !validateRfd3HotspotsSyntax(tok).valid
                : false) ||
              !isValidResidueSelectorToken(tok, {
                allowBareChain: Boolean(field.allowBareChain),
                allowLigandRef: field.studioRole === 'crop',
              })}
            <span
              class="res-chip"
              class:invalid-chip={badTok}
              title={badTok
                ? field.allowBareChain
                  ? 'Expected format like A, AA, A10, or A12-15'
                  : 'Expected format like A10 or A12-15'
                : undefined}
            >
              {tok}
              <button
                type="button"
                class="chip-x"
                disabled={fieldDisabled}
                aria-label={`Remove ${tok}`}
                onclick={() => removeResidueTokenAt(field.key, i)}
              >×</button>
            </span>
          {/each}
        </div>
      {/if}
      {#if listErr}
        <span class="field-hint err" role="alert">{listErr}</span>
      {:else if field.description}
        <span class="field-hint">{field.description}</span>
      {/if}
    </div>
  {:else if field.kind === 'aa-set'}
    {@const aaTokens = parseAaTokens(params[field.key])}
    {@const hasInvalidAa = aaTokens.some((t) => !t.valid)}
    <div class="chip-field full">
      <label class="schema-field">
        <span class="label-row">
          <span>{field.label}</span>
          {#if field.upstreamDefaultHint}
            <span class="default-badge" title={field.upstreamDefaultHint}>{field.upstreamDefaultHint}</span>
          {/if}
        </span>
        <input
          type="text"
          id={`param-${field.key}`}
          name={field.key}
          class:input-error={hasInvalidAa}
          disabled={fieldDisabled}
          placeholder={field.placeholder ?? 'e.g. C'}
          value={String(params[field.key] ?? field.defaultValue ?? '')}
          oninput={(e) => onChange(field.key, e.currentTarget.value.toUpperCase())}
        />
      </label>
      {#if aaTokens.length > 0}
        <div class="res-chips">
          {#each aaTokens as tok (`aa_${field.key}_${tok.char}`)}
            <span
              class="res-chip"
              class:invalid-chip={!tok.valid}
              title={tok.valid ? `Omit ${tok.char}` : `"${tok.char}" is not a standard amino acid`}
            >
              {tok.char}
              <button
                type="button"
                class="chip-x"
                disabled={fieldDisabled}
                aria-label={`Remove ${tok.char}`}
                onclick={() => removeAaChar(field.key, tok.char)}
              >×</button>
            </span>
          {/each}
        </div>
      {/if}
      {#if hasInvalidAa}
        <span class="field-hint err">Use standard 1-letter amino acid codes (A–Y).</span>
      {:else if field.description}
        <span class="field-hint">{field.description}</span>
      {/if}
    </div>
  {:else}
    {@const rawVal = String(params[field.key] ?? field.defaultValue ?? '')}
    {@const fieldErr = resolveFieldInlineError(field, rawVal)}
    <label class="schema-field wide">
      <span class="label-row">
        <span>{field.label}</span>
        {#if field.upstreamDefaultHint}
          <span class="default-badge" title={field.upstreamDefaultHint}>{field.upstreamDefaultHint}</span>
        {/if}
      </span>
      <input
        type="text"
        id={`param-${field.key}`}
        name={field.key}
        class:input-error={Boolean(fieldErr)}
        aria-invalid={fieldErr ? 'true' : undefined}
        disabled={fieldDisabled}
        placeholder={field.placeholder ?? ''}
        value={rawVal}
        oninput={(e) => onChange(field.key, e.currentTarget.value)}
      />
      {#if fieldErr}
        <span class="field-hint err" role="alert">{fieldErr}</span>
      {:else if field.description}
        <span class="field-hint">{field.description}</span>
      {/if}
    </label>
  {/if}
{/each}

<style>
  .schema-field {
    display: flex;
    flex-direction: column;
    gap: 4px;
    font-size: 11px;
    color: var(--text-muted);
  }
  .schema-field.wide {
    min-width: 180px;
    flex: 1;
  }
  .full {
    width: 100%;
  }
  .label-row {
    display: flex;
    align-items: center;
    gap: 6px;
    flex-wrap: wrap;
  }
  .default-badge {
    display: inline-block;
    padding: 1px 6px;
    border-radius: 999px;
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 9.5px;
    font-weight: 500;
    background: var(--bg-pill);
    color: var(--text-dim);
    border: 1px solid var(--border);
    line-height: 1.35;
  }
  .bool-wrap {
    display: flex;
    flex-direction: column;
    gap: 3px;
  }
  label.inline-check {
    display: flex;
    flex-direction: row;
    align-items: center;
    gap: 6px;
    font-size: 11px;
    color: var(--text-muted);
    cursor: pointer;
    flex-wrap: wrap;
  }
  label.inline-check.is-muted {
    opacity: 0.72;
    cursor: not-allowed;
  }
  .chip-field {
    display: flex;
    flex-direction: column;
    gap: 5px;
  }
  .res-chips {
    display: flex;
    flex-wrap: wrap;
    gap: 5px;
  }
  .res-chip {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 10.5px;
    color: var(--accent-soft);
    background: var(--bg-pill);
    border: 1px solid var(--border-strong);
    border-radius: 999px;
    padding: 2px 6px 2px 8px;
  }
  .res-chip.invalid-chip {
    border-color: var(--err-strong);
    color: var(--err-strong);
    background: color-mix(in srgb, var(--err-strong) 10%, transparent);
  }
  .chip-x {
    background: none;
    border: none;
    color: var(--text-muted);
    cursor: pointer;
    font-size: 12px;
    line-height: 1;
    padding: 0 2px;
    border-radius: 50%;
  }
  .chip-x:hover:not(:disabled) {
    color: var(--err-strong);
  }
  .chip-x:disabled {
    opacity: 0.5;
    cursor: not-allowed;
  }
  input[type='text'],
  select,
  textarea {
    background: var(--bg-input);
    color: var(--text-primary);
    border: 1px solid var(--border-strong);
    border-radius: 5px;
    padding: 6px 8px;
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 12px;
  }
  textarea {
    width: 100%;
    box-sizing: border-box;
    resize: vertical;
  }
  .input-error {
    border-color: var(--err-strong) !important;
  }
  .field-hint {
    font-size: 10.5px;
    line-height: 1.35;
    color: var(--text-dim);
  }
  .field-hint.err {
    color: var(--err-strong);
  }
  .warn-fix-btn {
    align-self: flex-start;
    margin-top: 2px;
    padding: 2px 7px;
    font-size: 10px;
    font-weight: 500;
    color: var(--warn-text);
    background: var(--warn-bg);
    border: 1px solid var(--warn-border);
    border-radius: 4px;
    cursor: pointer;
  }
  .warn-fix-btn.err-fix-btn {
    color: var(--err-text);
    background: var(--err-bg);
    border-color: var(--err-border);
  }
  .warn-fix-btn:hover:not(:disabled) {
    filter: brightness(1.06);
  }
  .warn-fix-btn:disabled {
    opacity: 0.55;
    cursor: not-allowed;
  }
  .label-row-between {
    justify-content: space-between;
    width: 100%;
  }
  .field-actions {
    display: inline-flex;
    align-items: center;
    gap: 4px;
  }
  .sample-btn {
    padding: 2px 7px;
    font-size: 10px;
    font-weight: 500;
    color: var(--accent-soft);
    background: var(--bg-pill);
    border: 1px solid var(--border-strong);
    border-radius: 4px;
    cursor: pointer;
    line-height: 1.35;
  }
  .sample-btn:hover:not(:disabled) {
    border-color: var(--accent);
    color: var(--accent);
  }
  .sample-btn:disabled {
    opacity: 0.5;
    cursor: not-allowed;
  }
  .sample-active-badge,
  .bound-badge {
    display: inline-block;
    padding: 1px 6px;
    border-radius: 999px;
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 9.5px;
    font-weight: 500;
    background: color-mix(in srgb, var(--accent) 12%, var(--bg-pill));
    color: var(--accent);
    border: 1px solid color-mix(in srgb, var(--accent) 35%, var(--border));
    line-height: 1.35;
  }
  .upstream-binding-card {
    display: flex;
    flex-direction: column;
    gap: 5px;
    padding: 8px 10px;
    border-radius: 6px;
    background: color-mix(in srgb, var(--accent) 7%, var(--bg-surface));
    border: 1px solid color-mix(in srgb, var(--accent) 30%, var(--border));
  }
  .ubc-head {
    display: flex;
    align-items: center;
    gap: 6px;
    flex-wrap: wrap;
    font-size: 11px;
  }
  .ubc-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: var(--accent);
    flex-shrink: 0;
  }
  .ubc-title {
    font-weight: 600;
    color: var(--text-primary);
  }
  .ubc-pill {
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 10px;
    padding: 1px 6px;
    border-radius: 999px;
    background: var(--bg-pill);
    color: var(--accent);
    border: 1px solid color-mix(in srgb, var(--accent) 30%, var(--border));
  }
  .ubc-summary {
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 10.5px;
    color: var(--text-secondary, var(--text-muted));
  }
  .ubc-foot {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    flex-wrap: wrap;
  }
  .ubc-actions {
    display: inline-flex;
    align-items: center;
    gap: 5px;
  }
</style>
