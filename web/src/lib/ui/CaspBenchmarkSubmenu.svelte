<script lang="ts">
  import { tick } from 'svelte';
  import {
    CASP_BENCHMARK_EDITIONS,
    formatCaspLengthMeta,
    type CaspEditionSpec,
    type CaspTargetMeta,
    type CaspTrackSpec,
  } from '$lib/engine/casp-benchmarks';
  import { claimActiveNestedFlyout, releaseActiveNestedFlyout } from './nested-flyout';

  interface Props {
    disabled?: boolean;
    compact?: boolean;
    triggerLabel?: string;
    editions?: readonly CaspEditionSpec[];
    onSelect: (target: CaspTargetMeta) => void;
    onDragStart?: (ev: DragEvent, target: CaspTargetMeta) => void;
    onFlyoutMouseEnter?: () => void;
    onFlyoutMouseLeave?: () => void;
  }

  let {
    disabled = false,
    compact = true,
    triggerLabel = 'CASP',
    editions = CASP_BENCHMARK_EDITIONS,
    onSelect,
    onDragStart = undefined,
    onFlyoutMouseEnter = undefined,
    onFlyoutMouseLeave = undefined,
  }: Props = $props();

  let open = $state(false);
  let pinnedByClick = $state(false);
  let activeEditionId = $state<string | null>(null);
  let activeTrackId = $state<string | null>(null);
  let filterQuery = $state('');

  let wrapEl: HTMLDivElement | null = $state(null);
  let triggerEl: HTMLButtonElement | null = $state(null);
  let editionFlyoutEl: HTMLDivElement | null = $state(null);
  let trackFlyoutEl: HTMLDivElement | null = $state(null);
  let targetFlyoutEl: HTMLDivElement | null = $state(null);
  let searchEl: HTMLInputElement | null = $state(null);

  let editionStyle = $state('');
  let trackStyle = $state('');
  let targetStyle = $state('');
  let editionSide = $state<'right' | 'left'>('right');
  let trackSide = $state<'right' | 'left'>('right');
  let targetSide = $state<'right' | 'left'>('right');

  let closeTimer: ReturnType<typeof setTimeout> | null = null;

  /** Portal fixed flyouts to document.body so ancestor transform/backdrop-filter cannot offset them. */
  function portal(node: HTMLElement) {
    if (typeof document !== 'undefined') document.body.appendChild(node);
    return {
      destroy() {
        node.remove();
      },
    };
  }

  let totalTargets = $derived(
    editions.reduce(
      (acc, ed) => acc + ed.tracks.reduce((tAcc, tr) => tAcc + tr.targets.length, 0),
      0,
    ),
  );

  let activeEdition = $derived<CaspEditionSpec | null>(
    activeEditionId ? editions.find((e) => e.id === activeEditionId) ?? null : null,
  );

  let activeTrack = $derived<CaspTrackSpec | null>(
    activeEdition && activeTrackId
      ? activeEdition.tracks.find((t) => t.id === activeTrackId) ?? null
      : null,
  );

  let filteredTargets = $derived.by(() => {
    if (!activeTrack) return [];
    const q = filterQuery.trim().toLowerCase();
    if (!q) return activeTrack.targets;
    const tokens = q.split(/\s+/).filter(Boolean);
    return activeTrack.targets.filter((t) => {
      const blob = [
        t.edition,
        t.track,
        t.id,
        t.category,
        t.stoichiometry,
        t.stoichiometry === 'A2' ? 'dimer homodimer' : 'monomer',
        `${t.length} nt`,
        t.tier,
        t.description,
      ]
        .join(' ')
        .toLowerCase();
      return tokens.every((tok) => blob.includes(tok));
    });
  });

  function editionTargetCount(ed: CaspEditionSpec): number {
    return ed.tracks.reduce((sum, tr) => sum + tr.targets.length, 0);
  }

  function supportsHover(): boolean {
    if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') return true;
    return window.matchMedia('(hover: hover)').matches;
  }

  function clearCloseTimer() {
    if (closeTimer !== null) {
      clearTimeout(closeTimer);
      closeTimer = null;
    }
  }

  function scheduleClose() {
    if (pinnedByClick) return;
    clearCloseTimer();
    closeTimer = setTimeout(() => {
      closeTimer = null;
      closeMenu();
    }, 180);
  }

  function clamp(val: number, min: number, max: number): number {
    return Math.max(min, Math.min(val, Math.max(min, max)));
  }

  function computePositions() {
    if (typeof window === 'undefined' || !triggerEl) return;
    const vw = window.innerWidth;
    const vh = window.innerHeight;
    const margin = 10;
    const gap = 6;

    const trigRect = triggerEl.getBoundingClientRect();
    const spaceRight = vw - trigRect.right - margin;
    const spaceLeft = trigRect.left - margin;

    const editionW = Math.min(148, Math.max(132, vw - margin * 2));
    const trackW = Math.min(144, Math.max(132, vw - margin * 2));
    const targetPrefW = Math.min(368, Math.max(240, vw - margin * 2));
    const minTargetW = 260;
    const maxH = Math.min(460, Math.max(240, vh - margin * 2));

    // Prefer the side that can accommodate the full 3-level cascade without colliding with the viewport edge.
    const fullNeeded = editionW + gap + trackW + gap + minTargetW;
    let preferredDir: 'right' | 'left';
    if (spaceRight >= fullNeeded) {
      preferredDir = 'right';
    } else if (spaceLeft >= fullNeeded) {
      preferredDir = 'left';
    } else {
      preferredDir = spaceRight >= spaceLeft ? 'right' : 'left';
    }

    // Level 1: Editions panel
    let edLeft: number;
    let edDir: 'right' | 'left' = preferredDir;
    if (preferredDir === 'right' && spaceRight >= editionW + gap) {
      edLeft = trigRect.right + gap;
      edDir = 'right';
    } else if (preferredDir === 'left' && spaceLeft >= editionW + gap) {
      edLeft = trigRect.left - gap - editionW;
      edDir = 'left';
    } else if (spaceRight >= editionW + gap) {
      edLeft = trigRect.right + gap;
      edDir = 'right';
    } else if (spaceLeft >= editionW + gap) {
      edLeft = trigRect.left - gap - editionW;
      edDir = 'left';
    } else {
      edLeft = clamp(trigRect.left, margin, vw - editionW - margin);
      edDir = preferredDir;
    }
    const estEdH = Math.min(maxH, editions.length * 46 + 44);
    const edTop = clamp(trigRect.top - 8, margin, vh - estEdH - margin);
    editionSide = edDir;
    editionStyle = `left:${Math.round(edLeft)}px;top:${Math.round(edTop)}px;width:${Math.round(editionW)}px;max-height:${Math.round(maxH)}px;`;

    // Level 2: Tracks panel
    if (activeEdition) {
      const edRight = edLeft + editionW;
      const edRowEl = editionFlyoutEl?.querySelector<HTMLElement>(
        `[data-casp-edition="${activeEdition.id}"]`,
      );
      const anchorTop = edRowEl ? edRowEl.getBoundingClientRect().top : edTop + 32;

      let trLeft: number;
      let trDir: 'right' | 'left' = edDir;
      if (edDir === 'right' && vw - edRight - margin >= trackW + gap) {
        trLeft = edRight + gap;
        trDir = 'right';
      } else if (edDir === 'left' && edLeft - margin >= trackW + gap) {
        trLeft = edLeft - gap - trackW;
        trDir = 'left';
      } else if (vw - edRight - margin >= trackW + gap) {
        trLeft = edRight + gap;
        trDir = 'right';
      } else if (edLeft - margin >= trackW + gap) {
        trLeft = edLeft - gap - trackW;
        trDir = 'left';
      } else {
        trLeft = clamp(edLeft + 24, margin, vw - trackW - margin);
        trDir = edDir;
      }
      const estTrH = Math.min(maxH, activeEdition.tracks.length * 46 + 44);
      const trTop = clamp(anchorTop - 8, margin, vh - estTrH - margin);
      trackSide = trDir;
      trackStyle = `left:${Math.round(trLeft)}px;top:${Math.round(trTop)}px;width:${Math.round(trackW)}px;max-height:${Math.round(maxH)}px;`;

      // Level 3: Targets panel
      if (activeTrack) {
        const trRight = trLeft + trackW;
        const trRowEl = trackFlyoutEl?.querySelector<HTMLElement>(
          `[data-casp-track="${activeTrack.id}"]`,
        );
        const tgAnchorTop = trRowEl ? trRowEl.getBoundingClientRect().top : trTop + 32;
        const rightAvail = vw - trRight - margin - gap;
        const leftAvail = trLeft - margin - gap;

        let tgW = targetPrefW;
        let tgLeft: number;
        let tgDir: 'right' | 'left' = trDir;

        if (trDir === 'right' && rightAvail >= minTargetW) {
          tgW = Math.min(targetPrefW, rightAvail);
          tgLeft = trRight + gap;
          tgDir = 'right';
        } else if (trDir === 'left' && leftAvail >= minTargetW) {
          tgW = Math.min(targetPrefW, leftAvail);
          tgLeft = trLeft - gap - tgW;
          tgDir = 'left';
        } else if (rightAvail >= minTargetW) {
          tgW = Math.min(targetPrefW, rightAvail);
          tgLeft = trRight + gap;
          tgDir = 'right';
        } else if (leftAvail >= minTargetW) {
          tgW = Math.min(targetPrefW, leftAvail);
          tgLeft = trLeft - gap - tgW;
          tgDir = 'left';
        } else {
          tgW = Math.min(targetPrefW, vw - margin * 2);
          tgLeft = clamp(
            trDir === 'right' ? vw - margin - tgW : margin,
            margin,
            vw - tgW - margin,
          );
          tgDir = trDir;
        }
        const tgTop = clamp(tgAnchorTop - 12, margin, vh - maxH - margin);
        targetSide = tgDir;
        targetStyle = `left:${Math.round(tgLeft)}px;top:${Math.round(tgTop)}px;width:${Math.round(tgW)}px;max-height:${Math.round(maxH)}px;`;
      }
    }
  }

  function openMenu(pin: boolean) {
    if (disabled) return;
    clearCloseTimer();
    claimActiveNestedFlyout(closeMenu);
    open = true;
    if (pin) pinnedByClick = true;
    void tick().then(() => computePositions());
  }

  function closeMenu() {
    clearCloseTimer();
    releaseActiveNestedFlyout(closeMenu);
    open = false;
    pinnedByClick = false;
    activeEditionId = null;
    activeTrackId = null;
    filterQuery = '';
  }

  function activateEdition(edId: string, pin = false) {
    clearCloseTimer();
    if (pin) pinnedByClick = true;
    if (activeEditionId !== edId) {
      activeEditionId = edId;
      activeTrackId = null;
      filterQuery = '';
    }
    void tick().then(() => computePositions());
  }

  function activateTrack(trId: string, pin = false) {
    clearCloseTimer();
    if (pin) pinnedByClick = true;
    if (activeTrackId !== trId) {
      activeTrackId = trId;
      filterQuery = '';
    }
    void tick().then(() => {
      computePositions();
      if (pin && supportsHover()) searchEl?.focus();
    });
  }

  function handleTriggerClick(ev: MouseEvent) {
    ev.stopPropagation();
    if (disabled) return;
    if (open && pinnedByClick) {
      closeMenu();
    } else {
      openMenu(true);
    }
  }

  function handleSelectTarget(target: CaspTargetMeta) {
    if (disabled) return;
    onSelect(target);
    closeMenu();
  }

  function handleFlyoutEnter() {
    clearCloseTimer();
    onFlyoutMouseEnter?.();
  }

  function handleFlyoutLeave() {
    if (!supportsHover()) return;
    scheduleClose();
    onFlyoutMouseLeave?.();
  }

  function handleTriggerKeydown(ev: KeyboardEvent) {
    if (ev.key === 'Escape' && open) {
      ev.preventDefault();
      ev.stopPropagation();
      closeMenu();
      triggerEl?.focus();
      return;
    }
    if (ev.key === 'ArrowRight') {
      ev.preventDefault();
      ev.stopPropagation();
      openMenu(true);
      const firstEd = editions[0];
      if (firstEd) {
        void tick().then(() => {
          editionFlyoutEl?.querySelector<HTMLButtonElement>('[data-casp-edition]')?.focus();
        });
      }
    }
  }

  function handleEditionKeydown(ev: KeyboardEvent, ed: CaspEditionSpec, idx: number) {
    if (ev.key === 'Escape') {
      ev.preventDefault();
      ev.stopPropagation();
      closeMenu();
      triggerEl?.focus();
      return;
    }
    if (ev.key === 'ArrowLeft') {
      ev.preventDefault();
      ev.stopPropagation();
      activeEditionId = null;
      activeTrackId = null;
      triggerEl?.focus();
      return;
    }
    if (ev.key === 'ArrowRight' || ev.key === 'Enter') {
      ev.preventDefault();
      ev.stopPropagation();
      activateEdition(ed.id, true);
      void tick().then(() => {
        trackFlyoutEl?.querySelector<HTMLButtonElement>('[data-casp-track]')?.focus();
      });
      return;
    }
    if (ev.key === 'ArrowDown' || ev.key === 'ArrowUp') {
      ev.preventDefault();
      const btns = Array.from(
        editionFlyoutEl?.querySelectorAll<HTMLButtonElement>('[data-casp-edition]') ?? [],
      );
      if (btns.length > 0) {
        const nextIdx =
          ev.key === 'ArrowDown'
            ? (idx + 1) % btns.length
            : (idx - 1 + btns.length) % btns.length;
        btns[nextIdx]?.focus();
      }
    }
  }

  function handleTrackKeydown(ev: KeyboardEvent, tr: CaspTrackSpec, idx: number) {
    if (ev.key === 'Escape') {
      ev.preventDefault();
      ev.stopPropagation();
      closeMenu();
      triggerEl?.focus();
      return;
    }
    if (ev.key === 'ArrowLeft') {
      ev.preventDefault();
      ev.stopPropagation();
      activeTrackId = null;
      const edBtn = editionFlyoutEl?.querySelector<HTMLButtonElement>(
        `[data-casp-edition="${activeEditionId}"]`,
      );
      edBtn?.focus();
      return;
    }
    if (ev.key === 'ArrowRight' || ev.key === 'Enter') {
      ev.preventDefault();
      ev.stopPropagation();
      activateTrack(tr.id, true);
      void tick().then(() => {
        if (searchEl) {
          searchEl.focus();
        } else {
          targetFlyoutEl?.querySelector<HTMLButtonElement>('[data-casp-target]')?.focus();
        }
      });
      return;
    }
    if (ev.key === 'ArrowDown' || ev.key === 'ArrowUp') {
      ev.preventDefault();
      const btns = Array.from(
        trackFlyoutEl?.querySelectorAll<HTMLButtonElement>('[data-casp-track]') ?? [],
      );
      if (btns.length > 0) {
        const nextIdx =
          ev.key === 'ArrowDown'
            ? (idx + 1) % btns.length
            : (idx - 1 + btns.length) % btns.length;
        btns[nextIdx]?.focus();
      }
    }
  }

  function handleTargetPaneKeydown(ev: KeyboardEvent) {
    if (ev.key === 'Escape') {
      ev.preventDefault();
      ev.stopPropagation();
      closeMenu();
      triggerEl?.focus();
      return;
    }
    if (ev.key === 'ArrowLeft') {
      const target = ev.target as HTMLElement | null;
      if (target === searchEl && searchEl && searchEl.selectionStart !== 0) return;
      ev.preventDefault();
      ev.stopPropagation();
      const trBtn = trackFlyoutEl?.querySelector<HTMLButtonElement>(
        `[data-casp-track="${activeTrackId}"]`,
      );
      activeTrackId = null;
      trBtn?.focus();
    }
  }

  $effect(() => {
    if (!open) return;
    void activeEditionId;
    void activeTrackId;
    void tick().then(() => computePositions());
  });

  $effect(() => {
    if (!open) return;
    function onPointerDown(ev: PointerEvent) {
      const target = ev.target as Node | null;
      if (!target) return;
      if (
        wrapEl?.contains(target) ||
        editionFlyoutEl?.contains(target) ||
        trackFlyoutEl?.contains(target) ||
        targetFlyoutEl?.contains(target)
      ) {
        return;
      }
      closeMenu();
    }
    function onResizeOrScroll() {
      computePositions();
    }
    window.addEventListener('pointerdown', onPointerDown, true);
    window.addEventListener('resize', onResizeOrScroll);
    window.addEventListener('scroll', onResizeOrScroll, true);
    return () => {
      window.removeEventListener('pointerdown', onPointerDown, true);
      window.removeEventListener('resize', onResizeOrScroll);
      window.removeEventListener('scroll', onResizeOrScroll, true);
      clearCloseTimer();
    };
  });
</script>

<!-- svelte-ignore a11y_no_static_element_interactions -->
<div
  class="casp-submenu-wrap"
  class:compact
  bind:this={wrapEl}
  onmouseenter={() => {
    if (supportsHover()) openMenu(false);
  }}
  onmouseleave={() => {
    if (supportsHover()) scheduleClose();
  }}
>
  <button
    bind:this={triggerEl}
    type="button"
    class="casp-trigger"
    class:is-open={open}
    data-casp-trigger="true"
    {disabled}
    aria-haspopup="menu"
    aria-expanded={open}
    onclick={handleTriggerClick}
    onkeydown={handleTriggerKeydown}
    title={`Hover or click to browse ${totalTargets} verified CASP benchmark targets`}
  >
    <span class="casp-trigger-main">
      <span class="casp-trigger-title">{triggerLabel}</span>
      <span class="casp-trigger-count">{totalTargets}</span>
    </span>
    <span class="casp-trigger-chev" aria-hidden="true">▸</span>
  </button>

  {#if open}
    <!-- Level 1: Editions (e.g. CASP17) -->
    <!-- svelte-ignore a11y_no_noninteractive_element_interactions -->
    <div
      use:portal
      bind:this={editionFlyoutEl}
      data-casp-flyout="editions"
      class="casp-flyout casp-level-1"
      class:side-right={editionSide === 'right'}
      class:side-left={editionSide === 'left'}
      style={editionStyle}
      role="menu"
      tabindex="-1"
      aria-label="CASP editions"
      onmouseenter={handleFlyoutEnter}
      onmouseleave={handleFlyoutLeave}
    >
      <div class="casp-flyout-hdr">
        <div class="casp-flyout-title-row">
          <span class="casp-flyout-title">CASP</span>
          <span class="casp-flyout-sub">{editions.length} edition{editions.length === 1 ? '' : 's'}</span>
        </div>
      </div>

      <div class="casp-nav-list">
        {#each editions as ed, edIdx (ed.id)}
          {@const isActive = activeEditionId === ed.id}
          {@const edCount = editionTargetCount(ed)}
          <button
            type="button"
            class="casp-nav-row"
            class:is-active={isActive}
            data-casp-edition={ed.id}
            role="menuitem"
            aria-haspopup="menu"
            aria-expanded={isActive}
            onmouseenter={() => {
              if (supportsHover()) activateEdition(ed.id, false);
            }}
            onclick={(e) => {
              e.stopPropagation();
              activateEdition(ed.id, true);
            }}
            onkeydown={(e) => handleEditionKeydown(e, ed, edIdx)}
          >
            <span class="casp-nav-main">
              <span class="casp-nav-label">{ed.label}</span>
              <span class="casp-nav-sub">{ed.subtitle}</span>
            </span>
            <span class="casp-nav-right">
              <span class="casp-count-pill">{edCount}</span>
              <span class="casp-row-chev" aria-hidden="true">▸</span>
            </span>
          </button>
        {/each}
      </div>
    </div>

    {#if activeEdition}
      <!-- Level 2: Tracks (e.g. RNA, Protein, Hybrid) -->
      <!-- svelte-ignore a11y_no_noninteractive_element_interactions -->
      <div
        use:portal
        bind:this={trackFlyoutEl}
        data-casp-flyout="tracks"
        class="casp-flyout casp-level-2"
        class:side-right={trackSide === 'right'}
        class:side-left={trackSide === 'left'}
        style={trackStyle}
        role="menu"
        tabindex="-1"
        aria-label={`${activeEdition.label} tracks`}
        onmouseenter={handleFlyoutEnter}
        onmouseleave={handleFlyoutLeave}
      >
        <div class="casp-flyout-hdr">
          <div class="casp-flyout-title-row">
            <span class="casp-flyout-title">{activeEdition.label}</span>
            <span class="casp-flyout-sub">{activeEdition.tracks.length} track{activeEdition.tracks.length === 1 ? '' : 's'}</span>
          </div>
        </div>

        <div class="casp-nav-list">
          {#each activeEdition.tracks as tr, trIdx (tr.id)}
            {@const isTrackActive = activeTrackId === tr.id}
            <button
              type="button"
              class="casp-nav-row"
              class:is-active={isTrackActive}
              data-casp-track={tr.id}
              role="menuitem"
              aria-haspopup="listbox"
              aria-expanded={isTrackActive}
              onmouseenter={() => {
                if (supportsHover()) activateTrack(tr.id, false);
              }}
              onclick={(e) => {
                e.stopPropagation();
                activateTrack(tr.id, true);
              }}
              onkeydown={(e) => handleTrackKeydown(e, tr, trIdx)}
            >
              <span class="casp-nav-main">
                <span class="casp-nav-label">{tr.label}</span>
                <span class="casp-nav-sub">{tr.description}</span>
              </span>
              <span class="casp-nav-right">
                <span class="casp-count-pill">{tr.targets.length}</span>
                <span class="casp-row-chev" aria-hidden="true">▸</span>
              </span>
            </button>
          {/each}
        </div>
      </div>

      {#if activeTrack}
        <!-- Level 3: Targets list -->
        <!-- svelte-ignore a11y_no_noninteractive_element_interactions -->
        <div
          use:portal
          bind:this={targetFlyoutEl}
          data-casp-flyout="targets"
          class="casp-flyout casp-level-3"
          class:side-right={targetSide === 'right'}
          class:side-left={targetSide === 'left'}
          style={targetStyle}
          role="dialog"
          tabindex="-1"
          aria-label={`${activeEdition.label} ${activeTrack.label} targets`}
          onmouseenter={handleFlyoutEnter}
          onmouseleave={handleFlyoutLeave}
          onkeydown={handleTargetPaneKeydown}
        >
          <div class="casp-flyout-hdr">
            <div class="casp-flyout-title-row">
              <span class="casp-flyout-title">{activeEdition.label} · {activeTrack.label}</span>
              <span class="casp-flyout-sub">
                {filteredTargets.length} / {activeTrack.targets.length} target{activeTrack.targets.length === 1 ? '' : 's'}
              </span>
            </div>
            {#if activeTrack.targets.length > 6}
              <div class="casp-search-wrap">
                <span class="casp-search-ico" aria-hidden="true">⌕</span>
                <input
                  bind:this={searchEl}
                  type="text"
                  class="casp-search-input"
                  placeholder={`Filter ${activeEdition.label} ${activeTrack.label} (ID, aptamer, dimer…)`}
                  bind:value={filterQuery}
                  aria-label={`Filter ${activeEdition.label} ${activeTrack.label} targets`}
                  onclick={(e) => e.stopPropagation()}
                />
                {#if filterQuery}
                  <button
                    type="button"
                    class="casp-search-clear"
                    aria-label="Clear filter"
                    onclick={(e) => {
                      e.stopPropagation();
                      filterQuery = '';
                      searchEl?.focus();
                    }}
                  >
                    ×
                  </button>
                {/if}
              </div>
            {/if}
          </div>

          <div class="casp-target-list" role="listbox" aria-label={`${activeEdition.label} ${activeTrack.label} targets`}>
            {#if filteredTargets.length === 0}
              <div class="casp-empty">No {activeEdition.label} {activeTrack.label} targets match “{filterQuery}”.</div>
            {:else}
              {#each filteredTargets as target (target.id)}
                <button
                  type="button"
                  class="casp-target-row"
                  data-casp-target={target.id}
                  role="option"
                  aria-selected="false"
                  draggable={!disabled && Boolean(onDragStart)}
                  onclick={(e) => {
                    e.stopPropagation();
                    handleSelectTarget(target);
                  }}
                  ondragstart={(e) => onDragStart?.(e, target)}
                >
                  <div class="casp-target-top">
                    <span class="casp-id-pill">{target.id}</span>
                    <span class="casp-target-desc" title={target.description}>{target.description}</span>
                    <span
                      class="casp-cat-pill"
                      class:dimer={target.category === 'RNA dimer'}
                      class:ligand={target.category === 'RNA + ligand'}
                    >
                      {target.category}
                    </span>
                  </div>
                  <div class="casp-target-meta">
                    <span class="casp-len">{formatCaspLengthMeta(target)}</span>
                    <span class="casp-tier-pill" class:fast={target.tier === 'fast'}>
                      {target.tier === 'fast' ? 'Fast' : 'Standard'}
                    </span>
                  </div>
                </button>
              {/each}
            {/if}
          </div>
        </div>
      {/if}
    {/if}
  {/if}
</div>

<style>
  .casp-submenu-wrap {
    position: relative;
    width: 100%;
  }
  .casp-trigger {
    width: 100%;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    padding: 6px 8px;
    border-radius: 6px;
    border: 1px solid var(--border-subtle);
    background: var(--bg-surface-2);
    color: var(--text-primary);
    font-size: 11px;
    font-weight: 600;
    cursor: pointer;
    text-align: left;
    transition: background 120ms ease, border-color 120ms ease, color 120ms ease;
  }
  .casp-submenu-wrap.compact .casp-trigger {
    margin-top: 4px;
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 10px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.5px;
    color: var(--text-secondary);
  }
  .casp-trigger:hover:not(:disabled),
  .casp-trigger.is-open {
    background: var(--bg-surface-hover, rgba(99, 102, 241, 0.1));
    border-color: var(--accent, #6366f1);
    color: var(--text-primary);
  }
  .casp-trigger:disabled {
    opacity: 0.45;
    cursor: not-allowed;
  }
  .casp-trigger-main {
    display: flex;
    align-items: center;
    gap: 6px;
    min-width: 0;
    flex: 1;
  }
  .casp-trigger-title {
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .casp-trigger-count,
  .casp-count-pill {
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 9.5px;
    font-weight: 600;
    padding: 1px 5px;
    border-radius: 999px;
    background: rgba(99, 102, 241, 0.14);
    color: var(--accent, #818cf8);
    text-transform: none;
    letter-spacing: 0;
    white-space: nowrap;
  }
  .casp-trigger-chev,
  .casp-row-chev {
    color: var(--text-dim);
    font-size: 11px;
    flex-shrink: 0;
    transition: color 120ms ease;
  }
  .casp-trigger.is-open .casp-trigger-chev,
  .casp-nav-row.is-active .casp-row-chev {
    color: var(--accent, #818cf8);
  }

  .casp-flyout {
    position: fixed;
    background: var(--bg-surface);
    border: 1px solid var(--border-strong);
    border-radius: 10px;
    box-shadow: 0 10px 28px rgba(15, 23, 42, 0.16), 0 2px 6px rgba(15, 23, 42, 0.08);
    display: flex;
    flex-direction: column;
    overflow: visible;
  }
  .casp-level-1 {
    z-index: 120;
  }
  .casp-level-2 {
    z-index: 121;
  }
  .casp-level-3 {
    z-index: 122;
  }
  /* Invisible 8px hover bridge spanning the 6px gap to the parent level */
  .casp-flyout.side-right::before,
  .casp-flyout.side-left::before {
    content: '';
    position: absolute;
    top: -8px;
    bottom: -8px;
    width: 10px;
  }
  .casp-flyout.side-right::before {
    left: -10px;
  }
  .casp-flyout.side-left::before {
    right: -10px;
  }

  .casp-flyout-hdr {
    padding: 8px 10px;
    border-bottom: 1px solid var(--border);
    background: var(--bg-surface-2);
    border-radius: 9px 9px 0 0;
    display: flex;
    flex-direction: column;
    gap: 6px;
    flex-shrink: 0;
  }
  .casp-flyout-title-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
  }
  .casp-flyout-title {
    font-size: 11.5px;
    font-weight: 700;
    color: var(--text-primary);
  }
  .casp-flyout-sub {
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 9.5px;
    color: var(--text-dim);
  }

  .casp-nav-list {
    padding: 5px;
    display: flex;
    flex-direction: column;
    gap: 2px;
    overflow-y: auto;
  }
  .casp-nav-row {
    width: 100%;
    border: 1px solid transparent;
    border-radius: 6px;
    background: transparent;
    padding: 7px 8px;
    text-align: left;
    cursor: pointer;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    transition: background 100ms ease, border-color 100ms ease;
  }
  .casp-nav-row:hover,
  .casp-nav-row.is-active {
    background: var(--bg-surface-2);
    border-color: var(--accent, #6366f1);
  }
  .casp-nav-main {
    display: flex;
    flex-direction: column;
    gap: 2px;
    min-width: 0;
    flex: 1;
  }
  .casp-nav-label {
    font-size: 11.5px;
    font-weight: 700;
    color: var(--text-primary);
    line-height: 1.2;
  }
  .casp-nav-sub {
    font-size: 10px;
    color: var(--text-dim);
    line-height: 1.25;
    display: -webkit-box;
    -webkit-line-clamp: 2;
    line-clamp: 2;
    -webkit-box-orient: vertical;
    overflow: hidden;
  }
  .casp-nav-right {
    display: flex;
    align-items: center;
    gap: 5px;
    flex-shrink: 0;
  }

  .casp-search-wrap {
    display: flex;
    align-items: center;
    gap: 6px;
    padding: 4px 8px;
    border-radius: 6px;
    border: 1px solid var(--border);
    background: var(--bg-surface);
  }
  .casp-search-wrap:focus-within {
    border-color: var(--accent, #6366f1);
  }
  .casp-search-ico {
    color: var(--text-dim);
    font-size: 12px;
    line-height: 1;
    user-select: none;
  }
  .casp-search-input {
    flex: 1;
    min-width: 0;
    border: none;
    outline: none;
    background: transparent;
    color: var(--text-primary);
    font-size: 11px;
    font-family: inherit;
  }
  .casp-search-input::placeholder {
    color: var(--text-dim);
  }
  .casp-search-clear {
    border: none;
    background: transparent;
    color: var(--text-dim);
    cursor: pointer;
    font-size: 13px;
    line-height: 1;
    padding: 0 2px;
  }
  .casp-search-clear:hover {
    color: var(--text-primary);
  }

  .casp-target-list {
    overflow-y: auto;
    padding: 5px;
    display: flex;
    flex-direction: column;
    gap: 2px;
    flex: 1;
    min-height: 0;
    border-radius: 0 0 9px 9px;
  }
  .casp-empty {
    padding: 18px 12px;
    text-align: center;
    font-size: 11px;
    color: var(--text-dim);
  }
  .casp-target-row {
    width: 100%;
    border: 1px solid transparent;
    border-radius: 6px;
    background: transparent;
    padding: 6px 8px;
    text-align: left;
    cursor: pointer;
    display: flex;
    flex-direction: column;
    gap: 4px;
    transition: background 100ms ease, border-color 100ms ease;
  }
  .casp-target-row:hover {
    background: var(--bg-surface-2);
    border-color: var(--border);
  }
  .casp-target-top {
    display: flex;
    align-items: center;
    gap: 6px;
    min-width: 0;
  }
  .casp-id-pill {
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 10px;
    font-weight: 700;
    padding: 1px 5px;
    border-radius: 4px;
    background: rgba(99, 102, 241, 0.14);
    color: var(--accent, #818cf8);
    flex-shrink: 0;
  }
  .casp-target-desc {
    font-size: 11px;
    font-weight: 600;
    color: var(--text-primary);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    min-width: 0;
    flex: 1;
  }
  .casp-cat-pill {
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 9px;
    font-weight: 600;
    padding: 1px 5px;
    border-radius: 3px;
    background: rgba(14, 165, 233, 0.14);
    color: #38bdf8;
    border: 1px solid rgba(14, 165, 233, 0.25);
    white-space: nowrap;
    flex-shrink: 0;
  }
  .casp-cat-pill.dimer {
    background: rgba(168, 85, 247, 0.14);
    color: #c084fc;
    border-color: rgba(168, 85, 247, 0.28);
  }
  .casp-cat-pill.ligand {
    background: rgba(16, 185, 129, 0.14);
    color: #34d399;
    border-color: rgba(16, 185, 129, 0.25);
  }
  .casp-target-meta {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
  }
  .casp-len {
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 9.5px;
    color: var(--text-dim);
  }
  .casp-tier-pill {
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 9px;
    font-weight: 600;
    padding: 0 5px;
    border-radius: 3px;
    background: var(--bg-surface-2);
    border: 1px solid var(--border);
    color: var(--text-muted);
  }
  .casp-tier-pill.fast {
    background: rgba(16, 185, 129, 0.12);
    color: #34d399;
    border-color: rgba(16, 185, 129, 0.24);
  }
</style>
