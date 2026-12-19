<script lang="ts">
  import type { PropertyTableArtifact, PropertyTableColumn } from '$lib/engine/types';

  interface Props {
    artifact: PropertyTableArtifact;
    formatAdapterName: (id: string) => string;
    safeFilename: (name: string) => string;
    onDownloadText: (text: string, filename: string) => void;
  }

  let { artifact, formatAdapterName, safeFilename, onDownloadText }: Props = $props();

  let selectedCategory = $state<string>('all');
  let searchQuery = $state<string>('');
  let sortColKey = $state<string | null>(null);
  let sortDesc = $state<boolean>(true);
  let selectedRowIdx = $state<number>(0);

  $effect(() => {
    void artifact.id;
    selectedCategory = 'all';
    searchQuery = '';
    sortColKey = null;
    sortDesc = true;
    selectedRowIdx = 0;
  });

  let categories = $derived.by(() => {
    const seen = new Set<string>();
    const list: string[] = [];
    for (const c of artifact.columns) {
      const cat = c.category?.trim();
      if (cat && !seen.has(cat)) {
        seen.add(cat);
        list.push(cat);
      }
    }
    return list;
  });

  let filteredColumns = $derived.by(() => {
    const q = searchQuery.trim().toLowerCase();
    return artifact.columns.filter((c) => {
      if (selectedCategory !== 'all' && (c.category ?? '') !== selectedCategory) return false;
      if (!q) return true;
      return (
        c.key.toLowerCase().includes(q) ||
        c.label.toLowerCase().includes(q) ||
        (c.category ?? '').toLowerCase().includes(q)
      );
    });
  });

  let sortedRows = $derived.by(() => {
    const base = artifact.rows.slice();
    if (!sortColKey) return base;
    const key = sortColKey;
    return base.sort((a, b) => {
      const va = a.values[key];
      const vb = b.values[key];
      const fa = typeof va === 'number' && Number.isFinite(va);
      const fb = typeof vb === 'number' && Number.isFinite(vb);
      if (!fa && !fb) return 0;
      if (!fa) return 1;
      if (!fb) return -1;
      return sortDesc ? vb - va : va - vb;
    });
  });

  let activeRow = $derived(sortedRows[selectedRowIdx] ?? sortedRows[0] ?? null);

  function toggleSort(key: string) {
    if (sortColKey === key) {
      sortDesc = !sortDesc;
    } else {
      sortColKey = key;
      sortDesc = true;
    }
  }

  function isBooleanMetricColumn(col: PropertyTableColumn): boolean {
    const key = col.key.toLowerCase();
    return (
      key === 'converged' ||
      key === 'pass' ||
      key === 'passed' ||
      key === 'designable' ||
      key.startsWith('is_') ||
      key.startsWith('has_') ||
      key.startsWith('pass_') ||
      key.startsWith('gate_') ||
      col.units?.toLowerCase() === 'bool'
    );
  }

  function formatValue(val: number | null | undefined, col: PropertyTableColumn): string {
    if (val === null || val === undefined || !Number.isFinite(val)) return '—';
    if (isBooleanMetricColumn(col) && (val === 0 || val === 1)) {
      return val >= 0.5 ? 'Yes' : 'No';
    }
    if (col.type === 'classification') {
      return `${(val * 100).toFixed(1)}%`;
    }
    if (col.type === 'metric' && Number.isInteger(val)) {
      return String(val);
    }
    if (Math.abs(val) >= 100) return val.toFixed(1);
    if (Math.abs(val) >= 10) return val.toFixed(2);
    return val.toFixed(3);
  }

  function csvEscape(v: string): string {
    // Neutralize spreadsheet formula injection (=, +, @, tab, CR, or non-numeric leading -)
    const isPlainNum = /^-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?$/.test(v);
    const safe =
      !isPlainNum && /^[=+@\t\r-]/.test(v)
        ? `'${v}`
        : v;
    return /[",\n\r]/.test(safe) ? `"${safe.replace(/"/g, '""')}"` : safe;
  }

  function formatCsv(): string {
    const header = ['id', 'label', 'input', ...artifact.columns.map((c) => c.key)]
      .map(csvEscape)
      .join(',');
    const lines = [header];
    for (const row of artifact.rows) {
      const cells = [
        csvEscape(row.id),
        csvEscape(row.label),
        csvEscape(row.input),
        ...artifact.columns.map((c) => {
          const v = row.values[c.key];
          return v === null || v === undefined || !Number.isFinite(v) ? '' : String(v);
        }),
      ];
      lines.push(cells.join(','));
    }
    return `${lines.join('\n')}\n`;
  }

  function formatJson(): string {
    return (
      JSON.stringify(
        {
          id: artifact.id,
          ...(artifact.label ? { label: artifact.label } : {}),
          sourceModelId: artifact.sourceModelId,
          entityKind: artifact.entityKind,
          columns: artifact.columns,
          rows: artifact.rows,
          ...(artifact.provenance ? { provenance: artifact.provenance } : {}),
        },
        null,
        2,
      ) + '\n'
    );
  }
</script>

<div class="meta-bar">
  <span>
    <b>{artifact.label ?? 'Property Table'}</b> · <span>{formatAdapterName(artifact.sourceModelId)}</span>
  </span>
  <div class="dl-links">
    <button
      type="button"
      class="link-btn"
      onclick={() => onDownloadText(formatCsv(), safeFilename(`${artifact.id}.csv`))}
    >
      ↓ CSV
    </button>
    <button
      type="button"
      class="link-btn"
      onclick={() => onDownloadText(formatJson(), safeFilename(`${artifact.id}.json`))}
    >
      ↓ JSON
    </button>
  </div>
</div>

<div class="stat-chips">
  <span class="stat-chip cond-key">
    {artifact.rows.length} {artifact.entityKind === 'mutation'
      ? artifact.rows.length === 1
        ? 'mutation'
        : 'mutations'
      : artifact.entityKind === 'candidate'
        ? artifact.rows.length === 1
          ? 'candidate'
          : 'candidates'
        : artifact.rows.length === 1
          ? 'molecule'
          : 'molecules'}
  </span>
  <span class="stat-chip">
    {artifact.columns.length} {artifact.columns.length === 1 ? 'endpoint' : 'endpoints'}
  </span>
  {#if artifact.provenance?.quantization}
    <span class="stat-chip">{artifact.provenance.quantization.toUpperCase()}</span>
  {/if}
  {#if artifact.provenance?.degradedFallback}
    <span class="warn-chip">⚠ {artifact.provenance.degradedFallback}</span>
  {/if}
</div>

<div class="toolbar">
  <input
    type="search"
    class="search-input"
    placeholder="Filter endpoints…"
    bind:value={searchQuery}
  />
  {#if categories.length > 0}
    <div class="cat-chips">
      <button
        type="button"
        class="cat-chip"
        class:active={selectedCategory === 'all'}
        onclick={() => (selectedCategory = 'all')}
      >
        All ({artifact.columns.length})
      </button>
      {#each categories as cat (cat)}
        <button
          type="button"
          class="cat-chip"
          class:active={selectedCategory === cat}
          onclick={() => (selectedCategory = cat)}
        >
          {cat}
        </button>
      {/each}
    </div>
  {/if}
</div>

{#if artifact.columns.length > 8 && sortedRows.length > 0}
  <!-- Wide table (e.g. 41 ADMET endpoints): pick entity row and inspect endpoints vertically -->
  <div class="entity-tabs">
    {#each sortedRows as row, idx (row.id)}
      <button
        type="button"
        class="entity-tab"
        class:active={activeRow?.id === row.id}
        onclick={() => (selectedRowIdx = idx)}
        title={row.input}
      >
        {row.label}
      </button>
    {/each}
  </div>
  {#if activeRow}
    <div class="entity-input" title={activeRow.input}>
      <code>{activeRow.input}</code>
    </div>
    <div class="table-wrap">
      <table class="prop-table">
        <thead>
          <tr>
            <th>Endpoint</th>
            <th>Category</th>
            <th class="num">Value</th>
          </tr>
        </thead>
        <tbody>
          {#each filteredColumns as col (col.key)}
            {@const val = activeRow.values[col.key]}
            <tr>
              <td class="ep-name" title={col.key}>
                {col.label}
                {#if col.units}
                  <span class="units">({col.units})</span>
                {/if}
              </td>
              <td class="ep-cat">{col.category ?? '—'}</td>
              <td class="num val">{formatValue(val, col)}</td>
            </tr>
          {/each}
        </tbody>
      </table>
    </div>
  {/if}
{:else}
  <!-- Compact table (e.g. StaB-ddG mutation breakdown): rows × columns -->
  <div class="table-wrap">
    <table class="prop-table">
      <thead>
        <tr>
          <th>{artifact.entityKind === 'mutation' ? 'Mutation' : artifact.entityKind === 'candidate' ? 'Candidate' : 'Item'}</th>
          {#each filteredColumns as col (col.key)}
            <th class="num sortable" onclick={() => toggleSort(col.key)}>
              {col.label}{sortColKey === col.key ? (sortDesc ? ' ↓' : ' ↑') : ''}
            </th>
          {/each}
        </tr>
      </thead>
      <tbody>
        {#each sortedRows as row (row.id)}
          <tr>
            <td class="ep-name" title={row.input ? `${row.label} (${row.input})` : row.label}>
              <code class="row-lbl">{row.label}</code>
            </td>
            {#each filteredColumns as col (col.key)}
              <td class="num val">{formatValue(row.values[col.key], col)}</td>
            {/each}
          </tr>
        {/each}
      </tbody>
    </table>
  </div>
{/if}

<style>
  .meta-bar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
    font-size: 12px;
    color: var(--text-secondary);
  }
  .dl-links {
    display: flex;
    gap: 10px;
    flex-wrap: wrap;
  }
  .link-btn {
    background: transparent;
    border: none;
    color: var(--accent-soft);
    font-size: 11px;
    cursor: pointer;
    padding: 0;
    font-family: 'JetBrains Mono', ui-monospace, monospace;
  }
  .link-btn:hover {
    text-decoration: underline;
  }
  .stat-chips {
    display: flex;
    flex-wrap: wrap;
    gap: 5px;
    margin-bottom: 6px;
  }
  .stat-chip {
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 10px;
    color: var(--text-muted);
    background: var(--bg-surface-2);
    border: 1px solid var(--border-subtle);
    padding: 2px 7px;
    border-radius: 4px;
  }
  .stat-chip.cond-key {
    color: var(--accent-soft);
    background: var(--bg-pill);
    border-color: var(--border-strong);
  }
  .warn-chip {
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 10px;
    color: var(--warn-text);
    background: var(--warn-bg);
    border: 1px solid var(--warn-border);
    padding: 2px 7px;
    border-radius: 4px;
  }
  .toolbar {
    display: flex;
    flex-direction: column;
    gap: 6px;
    margin-bottom: 8px;
  }
  .search-input {
    width: 100%;
    box-sizing: border-box;
    padding: 5px 8px;
    font-size: 11px;
    border-radius: 5px;
    border: 1px solid var(--border-subtle);
    background: var(--bg-surface-2);
    color: var(--text-primary);
  }
  .cat-chips,
  .entity-tabs {
    display: flex;
    flex-wrap: wrap;
    gap: 4px;
  }
  .cat-chip,
  .entity-tab {
    font-size: 10px;
    padding: 2px 7px;
    border-radius: 4px;
    border: 1px solid var(--border-subtle);
    background: var(--bg-surface-2);
    color: var(--text-muted);
    cursor: pointer;
  }
  .cat-chip.active,
  .entity-tab.active {
    color: var(--accent-soft);
    background: var(--bg-pill);
    border-color: var(--border-strong);
  }
  .entity-tabs {
    margin-bottom: 6px;
  }
  .entity-input {
    font-size: 10px;
    color: var(--text-muted);
    background: var(--bg-surface-2);
    border: 1px solid var(--border-subtle);
    border-radius: 4px;
    padding: 4px 7px;
    margin-bottom: 6px;
    overflow-x: auto;
    white-space: nowrap;
  }
  .table-wrap {
    max-height: 360px;
    overflow: auto;
    border: 1px solid var(--border-subtle);
    border-radius: 6px;
  }
  .prop-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 11px;
  }
  .prop-table th,
  .prop-table td {
    padding: 5px 8px;
    border-bottom: 1px solid var(--border-subtle);
    text-align: left;
  }
  .prop-table th {
    position: sticky;
    top: 0;
    background: var(--bg-surface-2);
    color: var(--text-muted);
    font-weight: 600;
    font-size: 10px;
    text-transform: none;
    letter-spacing: 0.02em;
  }
  .row-lbl {
    display: inline-block;
    max-width: 220px;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
    vertical-align: bottom;
  }
  .prop-table th.sortable {
    cursor: pointer;
  }
  .prop-table th.num,
  .prop-table td.num {
    text-align: right;
    font-family: 'JetBrains Mono', ui-monospace, monospace;
  }
  .ep-name {
    color: var(--text-primary);
  }
  .ep-cat {
    color: var(--text-muted);
    font-size: 10px;
  }
  .units {
    color: var(--text-muted);
    font-size: 10px;
    margin-left: 3px;
  }
  code {
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 10px;
  }
</style>
