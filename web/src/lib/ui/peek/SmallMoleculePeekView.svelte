<script lang="ts">
  import type { SmallMoleculeArtifact } from '$lib/engine/types';

  interface Props {
    artifact: SmallMoleculeArtifact;
    formatAdapterName: (id: string) => string;
    safeFilename: (raw: string, fallback?: string) => string;
    selectedIdx?: number;
    onSelectIdx?: (idx: number) => void;
    onDownloadText?: (text: string, filename: string) => void;
  }

  let {
    artifact,
    formatAdapterName,
    safeFilename,
    selectedIdx = 0,
    onSelectIdx = undefined,
    onDownloadText,
  }: Props = $props();

  let activeIdx = $derived(
    artifact.items.length > 0
      ? Math.max(0, Math.min(artifact.items.length - 1, selectedIdx))
      : 0,
  );
  let hasAnySdf = $derived(artifact.items.some((it) => Boolean(it.sdfText?.trim())));
  let hasAnySmiles = $derived(artifact.items.some((it) => Boolean(it.smiles?.trim())));

  function downloadAllSdf() {
    if (!onDownloadText) return;
    const chunks = artifact.items
      .map((it) => it.sdfText?.trim())
      .filter((s): s is string => Boolean(s));
    if (chunks.length === 0) return;
    const body = chunks.map((c) => (c.endsWith('$$$$') ? c : `${c}\n$$$$`)).join('\n') + '\n';
    const stem = safeFilename((artifact.label || artifact.id || 'molecules').trim() || 'molecules', 'molecules');
    onDownloadText(body, `${stem}.sdf`);
  }

  function downloadAllSmiles() {
    if (!onDownloadText) return;
    const lines = artifact.items
      .filter((it) => Boolean(it.smiles?.trim()))
      .map((it) => `${it.name}\t${it.smiles!.trim()}`);
    if (lines.length === 0) return;
    const stem = safeFilename((artifact.label || artifact.id || 'molecules').trim() || 'molecules', 'molecules');
    onDownloadText(`${lines.join('\n')}\n`, `${stem}.smi`);
  }
</script>

<div class="sm-wrap">
  <div class="sm-head">
    <div class="sm-title-block">
      <span class="sm-title">{artifact.label || 'Small Molecules'}</span>
      <span class="sm-meta">
        {artifact.items.length} molecule{artifact.items.length === 1 ? '' : 's'} · {artifact.sourceFormat.toUpperCase()} · {formatAdapterName(artifact.sourceModelId)}
      </span>
    </div>
    {#if onDownloadText}
      <div class="sm-actions">
        {#if hasAnySdf}
          <button type="button" class="sm-btn" onclick={downloadAllSdf}>↓ SDF</button>
        {/if}
        {#if hasAnySmiles}
          <button type="button" class="sm-btn" onclick={downloadAllSmiles}>↓ SMILES</button>
        {/if}
      </div>
    {/if}
  </div>

  <div class="sm-list">
    {#each artifact.items as item, idx (item.id)}
      {@const selectable = Boolean(onSelectIdx && artifact.items.length > 1)}
      {@const isSelected = idx === activeIdx}
      {@const has3d = Boolean(item.sdfText?.trim() || item.xyzText?.trim())}
      <!-- svelte-ignore a11y_no_noninteractive_tabindex -->
      <div
        class="sm-card"
        class:selectable
        class:selected={selectable && isSelected}
        role={selectable ? 'button' : undefined}
        tabindex={selectable ? 0 : undefined}
        aria-pressed={selectable ? isSelected : undefined}
        onclick={() => selectable && onSelectIdx?.(idx)}
        onkeydown={(e) => {
          if (selectable && (e.key === 'Enter' || e.key === ' ')) {
            e.preventDefault();
            onSelectIdx?.(idx);
          }
        }}
      >
        <div class="sm-card-top">
          <span class="sm-name">{item.name}</span>
          <div class="sm-badges">
            {#if selectable && isSelected && has3d}
              <span class="sm-pill active-3d">3D</span>
            {/if}
            {#if item.ccdCode}
              <span class="sm-pill ccd">CCD {item.ccdCode}</span>
            {/if}
            {#if item.smiles}
              <span class="sm-pill">SMILES</span>
            {/if}
            {#if item.sdfText}
              <span class="sm-pill">3D SDF</span>
            {:else if item.xyzText}
              <span class="sm-pill">3D XYZ</span>
            {/if}
            {#if item.hasExplicitH === true}
              <span class="sm-pill ok">H✓</span>
            {:else if item.hasExplicitH === false}
              <span class="sm-pill warn">Heavy only</span>
            {/if}
            {#if typeof item.netCharge === 'number' && item.netCharge !== 0}
              <span class="sm-pill">Q={item.netCharge > 0 ? `+${item.netCharge}` : item.netCharge}</span>
            {/if}
          </div>
        </div>
        {#if item.smiles}
          <code class="sm-smiles">{item.smiles}</code>
        {/if}
        {#if item.affinityMeta}
          <div class="sm-stats">
            {#if typeof item.affinityMeta.cnnScore === 'number'}
              <span>CNN <b>{item.affinityMeta.cnnScore.toFixed(2)}</b></span>
            {/if}
            {#if typeof item.affinityMeta.cnnAffinity === 'number'}
              <span>pK <b>{item.affinityMeta.cnnAffinity.toFixed(2)}</b></span>
            {/if}
            {#if typeof item.affinityMeta.minimizedAffinity === 'number'}
              <span>Vina <b>{item.affinityMeta.minimizedAffinity.toFixed(2)}</b></span>
            {/if}
            {#if typeof item.affinityMeta.energyEv === 'number'}
              <span>E <b>{item.affinityMeta.energyEv.toFixed(3)} eV</b></span>
            {/if}
            {#if typeof item.affinityMeta.strainKcalMol === 'number'}
              <span>ΔE_strain <b>{item.affinityMeta.strainKcalMol.toFixed(2)} kcal/mol</b></span>
            {/if}
          </div>
        {/if}
      </div>
    {/each}
  </div>
</div>

<style>
  .sm-wrap {
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  .sm-head {
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 8px;
    flex-wrap: wrap;
  }
  .sm-title-block {
    display: flex;
    flex-direction: column;
    gap: 2px;
  }
  .sm-title {
    font-size: 12px;
    font-weight: 600;
    color: var(--text-primary);
  }
  .sm-meta {
    font-size: 10.5px;
    color: var(--text-dim);
  }
  .sm-actions {
    display: flex;
    gap: 5px;
  }
  .sm-btn {
    padding: 3px 8px;
    font-size: 10.5px;
    font-weight: 500;
    background: var(--bg-pill);
    color: var(--text-primary);
    border: 1px solid var(--border-strong);
    border-radius: 5px;
    cursor: pointer;
  }
  .sm-btn:hover {
    border-color: var(--accent);
    color: var(--accent);
  }
  .sm-list {
    display: flex;
    flex-direction: column;
    gap: 6px;
  }
  .sm-card {
    display: flex;
    flex-direction: column;
    gap: 5px;
    padding: 8px 10px;
    border-radius: 6px;
    background: var(--bg-surface);
    border: 1px solid var(--border);
  }
  .sm-card.selectable {
    cursor: pointer;
    transition: border-color 120ms ease, background-color 120ms ease;
  }
  .sm-card.selectable:hover {
    border-color: var(--accent);
  }
  .sm-card.selected {
    border-color: var(--accent);
    background: color-mix(in srgb, var(--accent) 8%, var(--bg-surface));
  }
  .sm-pill.active-3d {
    background: var(--accent);
    color: #fff;
    border-color: var(--accent);
    font-weight: 600;
  }
  .sm-card-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 6px;
    flex-wrap: wrap;
  }
  .sm-name {
    font-size: 11.5px;
    font-weight: 600;
    color: var(--text-primary);
  }
  .sm-badges {
    display: flex;
    flex-wrap: wrap;
    gap: 4px;
  }
  .sm-pill {
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 9.5px;
    padding: 1px 6px;
    border-radius: 999px;
    background: var(--bg-pill);
    color: var(--text-muted);
    border: 1px solid var(--border);
  }
  .sm-pill.ccd {
    color: var(--accent);
    border-color: color-mix(in srgb, var(--accent) 35%, var(--border));
  }
  .sm-pill.ok {
    color: #16a34a;
    border-color: color-mix(in srgb, #16a34a 35%, var(--border));
  }
  .sm-pill.warn {
    color: var(--warn-text, #d97706);
    border-color: var(--warn-border, #f59e0b);
  }
  .sm-smiles {
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 10.5px;
    color: var(--text-muted);
    word-break: break-all;
    background: var(--bg-input);
    padding: 4px 6px;
    border-radius: 4px;
  }
  .sm-stats {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    font-size: 10.5px;
    color: var(--text-muted);
  }
</style>
