<script lang="ts">
  import { onMount, tick } from 'svelte';
  import {
    GIST_SESSION_FILENAME,
    buildGistShareUrl,
    extractGistQueryParam,
    parseGistReference,
    type SerializedGistSession,
    type SessionMetadataEstimate,
  } from '$lib/engine/gist-session';
  import {
    ALLOWED_CLOUD_TTLS,
    DEFAULT_CLOUD_TTL_DAYS,
    MAX_CLOUD_SESSION_BYTES,
    deleteCloudSession,
    parseCloudSessionInput,
    uploadCloudSession,
    type CloudSessionTtlDays,
    type PreparedCloudSession,
    type UploadedCloudSession,
  } from '$lib/engine/r2-session';

  export interface RecipeShareLinkData {
    url: string;
    mode: string;
    strippedPdb: boolean;
    strippedScript?: boolean;
  }

  interface Props {
    meta: SessionMetadataEstimate | null;
    cloudEnabled: boolean;
    isRunning: boolean;
    hasComputedResults?: boolean;
    scriptBlockCount?: number;
    initialTab?: 'pipeline' | 'results' | 'load';
    onPrepareRecipeShare?: () => Promise<RecipeShareLinkData>;
    onOpenRecipeDrawer?: () => void;
    onPrepareGistSnapshot: () => Promise<SerializedGistSession>;
    onPrepareCloudSession: () => Promise<PreparedCloudSession>;
    onLoadCloud: (refOrUrl: string) => Promise<void>;
    onLoadGist: (refInput: string) => Promise<void>;
    onLoadLocalJson: (rawText: string) => Promise<void>;
    onNotify?: (msg: string, tone?: 'ok' | 'error') => void;
    onClose: () => void;
  }

  let {
    meta,
    cloudEnabled,
    isRunning,
    hasComputedResults = false,
    scriptBlockCount = 0,
    initialTab = undefined,
    onPrepareRecipeShare = undefined,
    onOpenRecipeDrawer = undefined,
    onPrepareGistSnapshot,
    onPrepareCloudSession,
    onLoadCloud,
    onLoadGist,
    onLoadLocalJson,
    onNotify = undefined,
    onClose,
  }: Props = $props();

  let popEl = $state<HTMLDivElement | null>(null);
  let nudgeX = $state(0);
  let activeTab = $state<'pipeline' | 'results' | 'load'>('results');
  let saveMethod = $state<'cloud' | 'gist' | 'download'>('cloud');

  // Pipeline-only stateless URL state
  let recipeLoading = $state(false);
  let recipeData = $state<RecipeShareLinkData | null>(null);
  let recipeError = $state<string | null>(null);
  let copiedRecipeUrl = $state(false);
  let copyRecipeError = $state<string | null>(null);

  // Local Download / Gist lazy serialization state
  let gistBusy = $state(false);
  let gistError = $state<string | null>(null);
  let lastGistSnap = $state<SerializedGistSession | null>(null);
  let copiedJson = $state(false);
  let copyJsonError = $state<string | null>(null);
  let gistUrlInput = $state('');
  let copiedShareLink = $state(false);
  let copyLinkError = $state<string | null>(null);

  // Quick Cloud Link (Always-E2E-Encrypted R2) state
  let ttlDays = $state<CloudSessionTtlDays>(DEFAULT_CLOUD_TTL_DAYS);
  let cloudConsentAck = $state(false);
  let cloudState = $state<'idle' | 'preparing' | 'uploading' | 'done' | 'error'>('idle');
  let cloudError = $state<string | null>(null);
  let cloudTooLargeBytes = $state<number | null>(null);
  let uploadedCloud = $state<UploadedCloudSession | null>(null);
  let copiedCloudLink = $state(false);
  let copyCloudLinkError = $state<string | null>(null);
  let deleteBusy = $state(false);
  let deleteConfirm = $state(false);
  let cloudDeletedNotice = $state(false);
  let uploadInFlight: Promise<void> | null = null;

  // Unified Load view state
  let loadInput = $state('');
  let loadBusy = $state(false);
  let loadError = $state<string | null>(null);
  let pendingReplaceConfirm = $state(false);
  let fileInputEl = $state<HTMLInputElement | null>(null);

  const parsedShareRef = $derived(parseGistReference(gistUrlInput));
  const readyShareUrl = $derived.by(() => {
    if (!parsedShareRef) return '';
    const origin =
      typeof window !== 'undefined' ? window.location.origin : 'https://denovo.run';
    const pathname = typeof window !== 'undefined' ? window.location.pathname : '/';
    return buildGistShareUrl(origin, parsedShareRef, pathname);
  });

  const parsedCloudLoad = $derived(parseCloudSessionInput(loadInput));
  const resolvedGistLoadRef = $derived(extractGistQueryParam(loadInput));
  const loadTargetKind = $derived.by<'cloud' | 'cloud-missing-key' | 'gist' | 'none'>(() => {
    if (parsedCloudLoad.kind === 'valid') return 'cloud';
    if (parsedCloudLoad.kind === 'missing-key') return 'cloud-missing-key';
    if (resolvedGistLoadRef) return 'gist';
    return 'none';
  });

  function formatBytesLabel(bytes: number): string {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / 1024 / 1024).toFixed(2)} MB`;
  }

  function formatExpiryDate(iso: string): string {
    const ms = Date.parse(iso);
    if (!Number.isFinite(ms)) return iso;
    try {
      return new Date(ms).toLocaleDateString(undefined, {
        month: 'short',
        day: 'numeric',
        year: 'numeric',
      });
    } catch {
      return iso.slice(0, 10);
    }
  }

  function updateViewportClamping() {
    if (!popEl || typeof window === 'undefined') return;
    nudgeX = 0;
    const rect = popEl.getBoundingClientRect();
    const margin = 12;
    if (rect.left < margin) {
      nudgeX = Math.round(margin - rect.left);
    } else if (rect.right > window.innerWidth - margin) {
      nudgeX = Math.round(window.innerWidth - margin - rect.right);
    }
  }

  async function ensureRecipeShareLink() {
    if (recipeData || recipeLoading || !onPrepareRecipeShare) return;
    recipeLoading = true;
    recipeError = null;
    try {
      recipeData = await onPrepareRecipeShare();
    } catch (err) {
      recipeError = err instanceof Error ? err.message : String(err);
    } finally {
      recipeLoading = false;
      void tick().then(updateViewportClamping);
    }
  }

  async function copyRecipeShareUrl() {
    if (!recipeData?.url) return;
    copyRecipeError = null;
    try {
      if (!navigator.clipboard?.writeText) {
        throw new Error('Clipboard API unavailable');
      }
      await navigator.clipboard.writeText(recipeData.url);
      copiedRecipeUrl = true;
      onNotify?.(
        recipeData.strippedPdb
          ? `Copied ${recipeData.url.length}-char pipeline link (${recipeData.mode}; large PDB omitted)`
          : `Copied ${recipeData.url.length}-char pipeline link (${recipeData.mode})`,
        'ok',
      );
      setTimeout(() => {
        copiedRecipeUrl = false;
      }, 2200);
    } catch {
      copyRecipeError = 'Clipboard blocked — select and copy the URL above.';
    }
  }

  onMount(() => {
    const startTab =
      initialTab ??
      (onPrepareRecipeShare ? (hasComputedResults ? 'results' : 'pipeline') : 'results');
    activeTab = startTab;
    if (!cloudEnabled) {
      saveMethod = 'download';
    }
    if (startTab === 'pipeline') {
      void ensureRecipeShareLink();
    }
    void tick().then(updateViewportClamping);
  });

  async function ensureGistSnapshot(): Promise<SerializedGistSession | null> {
    if (lastGistSnap) return lastGistSnap;
    gistBusy = true;
    gistError = null;
    try {
      const snap = await onPrepareGistSnapshot();
      lastGistSnap = snap;
      return snap;
    } catch (err) {
      gistError = err instanceof Error ? err.message : String(err);
      return null;
    } finally {
      gistBusy = false;
    }
  }

  async function downloadSessionJson() {
    if (gistBusy) return;
    const snap = await ensureGistSnapshot();
    if (!snap) return;
    const blob = new Blob([snap.json], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = GIST_SESSION_FILENAME;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    onNotify?.(`Downloaded ${GIST_SESSION_FILENAME} (${formatBytesLabel(snap.bytes)})`, 'ok');
  }

  async function copySessionJson() {
    if (gistBusy) return;
    copyJsonError = null;
    const snap = await ensureGistSnapshot();
    if (!snap) return;
    try {
      if (!navigator.clipboard?.writeText) {
        throw new Error('Clipboard API unavailable');
      }
      await navigator.clipboard.writeText(snap.json);
      copiedJson = true;
      onNotify?.(`Copied ${GIST_SESSION_FILENAME} (${formatBytesLabel(snap.bytes)})`, 'ok');
      setTimeout(() => {
        copiedJson = false;
      }, 2200);
    } catch {
      copyJsonError = 'Clipboard blocked — use Download .json instead.';
      onNotify?.('Clipboard blocked — download .json instead', 'error');
    }
  }

  async function copyGeneratedShareLink() {
    if (!readyShareUrl) return;
    copyLinkError = null;
    try {
      if (!navigator.clipboard?.writeText) {
        throw new Error('Clipboard API unavailable');
      }
      await navigator.clipboard.writeText(readyShareUrl);
      copiedShareLink = true;
      onNotify?.('Copied shareable ?gist= link', 'ok');
      setTimeout(() => {
        copiedShareLink = false;
      }, 2200);
    } catch {
      copyLinkError = 'Clipboard blocked — select and copy the URL below.';
    }
  }

  async function handleCloudUpload() {
    if (uploadInFlight || !cloudEnabled || !cloudConsentAck || isRunning) return;
    cloudError = null;
    cloudTooLargeBytes = null;
    cloudDeletedNotice = false;
    deleteConfirm = false;
    cloudState = 'preparing';

    const task = (async () => {
      try {
        const prepared = await onPrepareCloudSession();
        if (prepared.exceedsLimit) {
          cloudTooLargeBytes = prepared.bytes;
          cloudState = 'error';
          cloudError = `Encrypted snapshot is ${formatBytesLabel(prepared.bytes)} (limit ${formatBytesLabel(MAX_CLOUD_SESSION_BYTES)}). Use GitHub Secret Gist or Download .json instead.`;
          return;
        }
        cloudState = 'uploading';
        const uploaded = await uploadCloudSession(prepared, {
          ttlDays,
        });
        uploadedCloud = uploaded;
        cloudState = 'done';
        copiedCloudLink = false;
        copyCloudLinkError = null;
        onNotify?.(`Uploaded encrypted snapshot (${formatBytesLabel(uploaded.bytes)})`, 'ok');
        void tick().then(updateViewportClamping);
      } catch (err) {
        cloudState = 'error';
        cloudError = err instanceof Error ? err.message : String(err);
      } finally {
        uploadInFlight = null;
      }
    })();

    uploadInFlight = task;
    await task;
  }

  async function copyCloudShareLink() {
    if (!uploadedCloud?.shareUrl) return;
    copyCloudLinkError = null;
    try {
      if (!navigator.clipboard?.writeText) {
        throw new Error('Clipboard API unavailable');
      }
      await navigator.clipboard.writeText(uploadedCloud.shareUrl);
      copiedCloudLink = true;
      onNotify?.('Copied E2E-encrypted cloud link', 'ok');
      setTimeout(() => {
        copiedCloudLink = false;
      }, 2200);
    } catch {
      copyCloudLinkError = 'Clipboard blocked — select and copy the full URL above.';
    }
  }

  async function handleDeleteCloudSnapshot() {
    if (!uploadedCloud || deleteBusy) return;
    if (!deleteConfirm) {
      deleteConfirm = true;
      return;
    }
    deleteBusy = true;
    cloudError = null;
    try {
      await deleteCloudSession(uploadedCloud.id, uploadedCloud.deleteToken);
      uploadedCloud = null;
      deleteConfirm = false;
      cloudState = 'idle';
      cloudDeletedNotice = true;
      onNotify?.('Deleted encrypted snapshot from denovo.run', 'ok');
    } catch (err) {
      cloudError = err instanceof Error ? err.message : String(err);
    } finally {
      deleteBusy = false;
    }
  }

  async function executeLoadTarget() {
    if (loadBusy || isRunning) return;
    if (loadTargetKind === 'cloud-missing-key') {
      loadError =
        'Missing decryption key (#k=...) — paste the full encrypted cloud link including the #k= fragment.';
      return;
    }
    if (loadTargetKind === 'none') {
      loadError =
        'Paste a denovo.run/?s=...#k=... link, a gist.github.com URL, a ?gist= link, or a Gist ID.';
      return;
    }
    loadBusy = true;
    loadError = null;
    pendingReplaceConfirm = false;
    try {
      if (loadTargetKind === 'cloud') {
        await onLoadCloud(loadInput.trim());
      } else if (resolvedGistLoadRef) {
        await onLoadGist(resolvedGistLoadRef);
      }
      onClose();
    } catch (err) {
      loadError = err instanceof Error ? err.message : String(err);
    } finally {
      loadBusy = false;
    }
  }

  async function handleLoadSubmit(ev?: SubmitEvent) {
    ev?.preventDefault();
    if (loadBusy || isRunning) return;
    if (loadTargetKind === 'cloud-missing-key' || loadTargetKind === 'none') {
      await executeLoadTarget();
      return;
    }
    if (hasComputedResults && !pendingReplaceConfirm) {
      pendingReplaceConfirm = true;
      return;
    }
    await executeLoadTarget();
  }

  async function handleLocalFileChange(ev: Event) {
    const input = ev.currentTarget as HTMLInputElement;
    const file = input.files?.[0];
    input.value = '';
    if (!file || loadBusy || isRunning) return;
    loadBusy = true;
    loadError = null;
    try {
      const text = await file.text();
      await onLoadLocalJson(text);
      onClose();
    } catch (err) {
      loadError = err instanceof Error ? err.message : String(err);
    } finally {
      loadBusy = false;
    }
  }
</script>

<div
  bind:this={popEl}
  class="hdr-popover gist-pop"
  style:transform={nudgeX !== 0 ? `translateX(${nudgeX}px)` : undefined}
  role="dialog"
  aria-label="Share workflow or save and load results"
>
  <div class="gp-head">
    <div class="gp-tabs" role="tablist" aria-label="Share or load mode">
      {#if onPrepareRecipeShare}
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === 'pipeline'}
          class="gp-tab"
          class:active={activeTab === 'pipeline'}
          onclick={() => {
            activeTab = 'pipeline';
            void ensureRecipeShareLink();
            void tick().then(updateViewportClamping);
          }}
        >
          Pipeline
        </button>
      {/if}
      <button
        type="button"
        role="tab"
        aria-selected={activeTab === 'results'}
        class="gp-tab"
        class:active={activeTab === 'results'}
        onclick={() => {
          activeTab = 'results';
          void tick().then(updateViewportClamping);
        }}
      >
        With Results
      </button>
      <button
        type="button"
        role="tab"
        aria-selected={activeTab === 'load'}
        class="gp-tab"
        class:active={activeTab === 'load'}
        onclick={() => {
          activeTab = 'load';
          pendingReplaceConfirm = false;
          void tick().then(updateViewportClamping);
        }}
      >
        Load
      </button>
    </div>
    <button
      type="button"
      class="gp-close"
      aria-label="Close share popover"
      onclick={onClose}
    >
      ×
    </button>
  </div>

  {#if activeTab === 'pipeline'}
    <div class="gp-pipeline">
      <div class="gp-pipe-head">
        <span class="gp-card-title">Stateless pipeline link</span>
        {#if recipeData?.url}
          <span class="gp-badge gp-badge-local">{recipeData.url.length} chars · Never expires</span>
        {:else}
          <span class="gp-badge gp-badge-local">URL only · Never expires</span>
        {/if}
      </div>
      <p class="gp-note">
        <strong>Only the workflow pipeline is shared</strong> (blocks, wiring &amp; parameters).
        Nothing is uploaded — recipients run it locally in their browser.
      </p>
      {#if recipeData?.strippedPdb}
        <p class="gp-warn">
          Uploaded local PDB coordinates were omitted to keep the URL compact; recipients will need to re-attach that file.
        </p>
      {/if}
      {#if recipeData?.strippedScript}
        <p class="gp-warn">
          A script exceeded the 2,048-byte ?flow= inline limit; its SHA-256 digest was preserved. Use an encrypted snapshot or #g= link to include full script source.
        </p>
      {/if}
      {#if recipeError}
        <p class="gp-err" role="alert">{recipeError}</p>
      {:else if recipeData?.url}
        <div class="gp-url-row">
          <input
            type="text"
            class="gp-input gp-input-ro"
            readonly
            value={recipeData.url}
            title={recipeData.url}
            aria-label="Shareable workflow pipeline URL"
            onclick={(e) => e.currentTarget.select()}
          />
          <button
            type="button"
            class="gp-btn-primary"
            class:copied={copiedRecipeUrl}
            onclick={() => void copyRecipeShareUrl()}
          >
            {copiedRecipeUrl ? '✓ Copied!' : 'Copy'}
          </button>
        </div>
        {#if copyRecipeError}
          <p class="gp-warn">{copyRecipeError}</p>
        {/if}
      {:else}
        <p class="gp-hint">Generating compact pipeline link…</p>
      {/if}
      {#if hasComputedResults}
        <div class="gp-pipe-upsell">
          <span>Want to include computed 3D structures &amp; scores?</span>
          <button
            type="button"
            class="gp-link-btn"
            onclick={() => {
              activeTab = 'results';
              void tick().then(updateViewportClamping);
            }}
          >
            Share with results →
          </button>
        </div>
      {/if}
      {#if onOpenRecipeDrawer}
        <div class="gp-pipe-foot">
          <button
            type="button"
            class="gp-link-btn"
            onclick={() => {
              onClose();
              onOpenRecipeDrawer?.();
            }}
          >
            Open &lt;/&gt; YAML / JSON Recipe
          </button>
        </div>
      {/if}
    </div>
  {:else if activeTab === 'results'}
    {#if meta}
      <div class="gp-stats">
        {meta.nodeCount} node{meta.nodeCount === 1 ? '' : 's'} ·
        {meta.resultCount} cached result{meta.resultCount === 1 ? '' : 's'} ·
        ~{formatBytesLabel(meta.estimatedRawBytes)} raw
      </div>

      {#if meta.warnings.length > 0}
        <p class="gp-warn">{meta.warnings.join(' ')}</p>
      {/if}
    {/if}

    <div class="gp-cards" role="radiogroup" aria-label="Save destination">
      <!-- Card 1: Quick Cloud Link (Default on denovo.run, Always E2E Encrypted on Cloudflare R2) -->
      <div class="gp-card" class:selected={saveMethod === 'cloud'}>
        <button
          type="button"
          role="radio"
          aria-checked={saveMethod === 'cloud'}
          class="gp-card-head"
          onclick={() => {
            saveMethod = 'cloud';
            void tick().then(updateViewportClamping);
          }}
        >
          <span class="gp-radio-dot" class:checked={saveMethod === 'cloud'}></span>
          <span class="gp-card-title">Quick Cloud Link</span>
          <span class="gp-badge gp-badge-e2e">E2E Encrypted</span>
        </button>
        {#if saveMethod === 'cloud'}
          <div class="gp-card-body">
            <p class="gp-note">
              Encrypted in your browser (<code>AES-256-GCM</code>) before upload. The decryption key stays in <code>#k=</code> — <strong>denovo.run never sees your structures</strong>.
            </p>

            {#if !cloudEnabled}
              <p class="gp-hint">
                Quick Cloud Links are enabled on <strong>denovo.run</strong>. On local/self-hosted builds, use <strong>GitHub Secret Gist</strong> or <strong>Download .json</strong>.
              </p>
            {:else if uploadedCloud}
              <div class="gp-cloud-done">
                <div class="gp-url-row">
                  <input
                    type="text"
                    class="gp-input gp-input-ro"
                    readonly
                    aria-label="Encrypted denovo.run cloud snapshot URL"
                    value={uploadedCloud.shareUrl}
                    title={uploadedCloud.shareUrl}
                    onclick={(e) => e.currentTarget.select()}
                  />
                  <button
                    type="button"
                    class="gp-btn-primary"
                    class:copied={copiedCloudLink}
                    onclick={() => void copyCloudShareLink()}
                  >
                    {copiedCloudLink ? '✓ Copied!' : 'Copy Link'}
                  </button>
                </div>
                {#if copyCloudLinkError}
                  <p class="gp-warn">{copyCloudLinkError}</p>
                {/if}
                <div class="gp-cloud-meta">
                  <span>
                    {formatBytesLabel(uploadedCloud.bytes)} · Expires {formatExpiryDate(uploadedCloud.expiresAt)} ({uploadedCloud.ttlDays}d)
                  </span>
                  <button
                    type="button"
                    class="gp-link-danger"
                    disabled={deleteBusy}
                    onclick={() => void handleDeleteCloudSnapshot()}
                  >
                    {deleteBusy
                      ? 'Deleting…'
                      : deleteConfirm
                        ? 'Confirm delete?'
                        : 'Delete from cloud'}
                  </button>
                </div>
                <div class="gp-btn-row">
                  <button
                    type="button"
                    class="gp-btn-ghost gp-btn-full"
                    onclick={() => {
                      uploadedCloud = null;
                      cloudState = 'idle';
                      deleteConfirm = false;
                    }}
                  >
                    Upload new snapshot
                  </button>
                </div>
              </div>
            {:else}
              <div class="gp-ttl-row">
                <span class="gp-ttl-lbl">Expires after</span>
                <div class="gp-ttl-pills" role="group" aria-label="Snapshot expiry">
                  {#each ALLOWED_CLOUD_TTLS as days}
                    <button
                      type="button"
                      class="gp-ttl-pill"
                      class:active={ttlDays === days}
                      disabled={cloudState === 'preparing' || cloudState === 'uploading'}
                      onclick={() => (ttlDays = days)}
                    >
                      {days}d
                    </button>
                  {/each}
                </div>
              </div>
              <p class="gp-hint">
                Unlisted auto-expiring link (max 4 MiB compressed). Need a permanent archive? Use GitHub Secret Gist or Download .json.
              </p>

              <label class="gp-consent">
                <input
                  type="checkbox"
                  checked={cloudConsentAck}
                  disabled={cloudState === 'preparing' || cloudState === 'uploading'}
                  onchange={(e) => (cloudConsentAck = e.currentTarget.checked)}
                />
                <span>Anyone with the full link (including <code>#k=</code>) can decrypt these results.</span>
              </label>

              <button
                type="button"
                class="gp-btn-primary gp-btn-full"
                disabled={
                  !cloudConsentAck ||
                  isRunning ||
                  cloudState === 'preparing' ||
                  cloudState === 'uploading'
                }
                onclick={() => void handleCloudUpload()}
              >
                {#if cloudState === 'preparing'}
                  Encrypting locally…
                {:else if cloudState === 'uploading'}
                  Uploading ciphertext…
                {:else}
                  Encrypt &amp; Upload to denovo.run ({ttlDays}d)
                {/if}
              </button>

              {#if cloudDeletedNotice}
                <p class="gp-hint">Previous cloud snapshot was permanently deleted.</p>
              {/if}
            {/if}

            <div class="gp-live" aria-live="polite">
              {#if cloudError}
                <p class="gp-err" role="alert">{cloudError}</p>
                {#if cloudTooLargeBytes !== null && meta && meta.topNodes.length > 0}
                  <p class="gp-hint">
                    Largest nodes: {meta.topNodes
                      .map((n) => `${n.label} (~${formatBytesLabel(n.estimatedBytes)})`)
                      .join(', ')}.
                  </p>
                {/if}
                <div class="gp-btn-row">
                  <button
                    type="button"
                    class="gp-btn-ghost"
                    onclick={() => void downloadSessionJson()}
                  >
                    Download .json instead
                  </button>
                  <button
                    type="button"
                    class="gp-btn-ghost"
                    onclick={() => (saveMethod = 'gist')}
                  >
                    Use GitHub Gist
                  </button>
                </div>
              {/if}
            </div>
          </div>
        {/if}
      </div>

      <!-- Card 2: GitHub Secret Gist (Permanent, user's own account) -->
      <div class="gp-card" class:selected={saveMethod === 'gist'}>
        <button
          type="button"
          role="radio"
          aria-checked={saveMethod === 'gist'}
          class="gp-card-head"
          onclick={() => {
            saveMethod = 'gist';
            void tick().then(updateViewportClamping);
          }}
        >
          <span class="gp-radio-dot" class:checked={saveMethod === 'gist'}></span>
          <span class="gp-card-title">GitHub Secret Gist</span>
          <span class="gp-badge gp-badge-perm">Permanent</span>
        </button>
        {#if saveMethod === 'gist'}
          <div class="gp-card-body">
            <p class="gp-note">
              Hosted on your own GitHub account (up to 15 MiB). Secret Gists are unlisted — anyone with the link can view them.
            </p>
            {#if scriptBlockCount > 0}
              <p class="gp-warn">
                This session contains {scriptBlockCount} script block{scriptBlockCount === 1 ? '' : 's'}; the source will be readable by anyone with the Gist link.
              </p>
            {/if}

            <div class="gp-step">
              <div class="gp-step-lbl">
                <span class="gp-step-num">1</span>
                <span>Grab session snapshot</span>
              </div>
              <div class="gp-btn-row">
                <button
                  type="button"
                  class="gp-btn-primary"
                  class:copied={copiedJson}
                  disabled={gistBusy}
                  onclick={() => void copySessionJson()}
                >
                  {gistBusy ? 'Preparing…' : copiedJson ? '✓ Copied!' : 'Copy Session'}
                </button>
                <button
                  type="button"
                  class="gp-btn-ghost"
                  disabled={gistBusy}
                  onclick={() => void downloadSessionJson()}
                >
                  Download .json
                </button>
              </div>
              {#if lastGistSnap}
                <p class="gp-hint">Compressed snapshot: {formatBytesLabel(lastGistSnap.bytes)}</p>
              {/if}
              {#if copyJsonError}
                <p class="gp-warn">{copyJsonError}</p>
              {/if}
              {#if gistError}
                <p class="gp-err" role="alert">{gistError}</p>
              {/if}
            </div>

            <div class="gp-step">
              <div class="gp-step-lbl">
                <span class="gp-step-num">2</span>
                <span>Create a secret Gist</span>
              </div>
              <a
                class="gp-gh-link"
                href="https://gist.github.com/"
                target="_blank"
                rel="noopener noreferrer"
              >
                Open gist.github.com ↗
              </a>
              <p class="gp-hint">
                Name the file <code>{GIST_SESSION_FILENAME}</code>, paste, and click <strong>Create secret gist</strong>.
              </p>
            </div>

            <div class="gp-step">
              <label class="gp-step-lbl" for="gist-share-url-input">
                <span class="gp-step-num">3</span>
                <span>Paste your Gist URL for a denovo.run link</span>
              </label>
              <input
                id="gist-share-url-input"
                type="text"
                class="gp-input"
                placeholder="https://gist.github.com/user/..."
                value={gistUrlInput}
                oninput={(e) => {
                  gistUrlInput = e.currentTarget.value;
                  copiedShareLink = false;
                  copyLinkError = null;
                }}
              />
              {#if readyShareUrl}
                <div class="gp-url-row">
                  <input
                    type="text"
                    class="gp-input gp-input-ro"
                    readonly
                    aria-label="Ready to share denovo.run Gist URL"
                    value={readyShareUrl}
                    title={readyShareUrl}
                    onclick={(e) => e.currentTarget.select()}
                  />
                  <button
                    type="button"
                    class="gp-btn-primary"
                    class:copied={copiedShareLink}
                    onclick={() => void copyGeneratedShareLink()}
                  >
                    {copiedShareLink ? '✓ Copied!' : 'Copy Link'}
                  </button>
                </div>
                {#if copyLinkError}
                  <p class="gp-warn">{copyLinkError}</p>
                {/if}
              {:else if gistUrlInput.trim().length > 0}
                <p class="gp-warn">Enter a valid GitHub Gist URL or Gist ID (20+ hex chars).</p>
              {/if}
            </div>
          </div>
        {/if}
      </div>

      <!-- Card 3: Local Download (Zero network, permanent local file) -->
      <div class="gp-card" class:selected={saveMethod === 'download'}>
        <button
          type="button"
          role="radio"
          aria-checked={saveMethod === 'download'}
          class="gp-card-head"
          onclick={() => {
            saveMethod = 'download';
            void tick().then(updateViewportClamping);
          }}
        >
          <span class="gp-radio-dot" class:checked={saveMethod === 'download'}></span>
          <span class="gp-card-title">Download <code>.json</code></span>
          <span class="gp-badge gp-badge-local">Local · Permanent</span>
        </button>
        {#if saveMethod === 'download'}
          <div class="gp-card-body">
            <p class="gp-hint">
              Saves blocks, parameters, and computed outputs directly to disk. Zero network upload.
            </p>
            <div class="gp-btn-row">
              <button
                type="button"
                class="gp-btn-primary gp-btn-full"
                disabled={gistBusy}
                onclick={() => void downloadSessionJson()}
              >
                {gistBusy ? 'Preparing snapshot…' : 'Download denovo-session.json'}
              </button>
            </div>
            {#if gistError}
              <p class="gp-err" role="alert">{gistError}</p>
            {/if}
          </div>
        {/if}
      </div>
    </div>
  {:else}
    <form class="gp-load-form" onsubmit={handleLoadSubmit}>
      <p class="gp-note">
        Hydrates workflow blocks and cached 3D/score results directly into memory without running GPU models.
      </p>
      <label class="gp-load-lbl" for="gist-load-input">
        Encrypted <code>?s=...#k=...</code> link or GitHub Gist URL
      </label>
      <input
        id="gist-load-input"
        type="text"
        class="gp-input"
        placeholder="https://denovo.run/?s=...#k=... or gist.github.com/..."
        disabled={loadBusy}
        value={loadInput}
        oninput={(e) => {
          loadInput = e.currentTarget.value;
          loadError = null;
          pendingReplaceConfirm = false;
        }}
      />
      {#if loadTargetKind === 'cloud-missing-key'}
        <p class="gp-warn">
          Missing <code>#k=</code> decryption key — paste the full encrypted link including <code>#k=...</code>.
        </p>
      {/if}
      {#if isRunning}
        <p class="gp-warn">Cancel the active workflow run before loading a saved session.</p>
      {/if}
      {#if loadError}
        <p class="gp-err" role="alert">{loadError}</p>
      {/if}
      {#if pendingReplaceConfirm}
        <div class="gp-warn">
          Replace current canvas and computed results? Click again to confirm.
        </div>
      {/if}
      <div class="gp-load-actions">
        <button
          type="submit"
          class="gp-btn-primary gp-btn-full"
          disabled={
            loadBusy ||
            isRunning ||
            (loadTargetKind !== 'cloud' && loadTargetKind !== 'gist')
          }
        >
          {#if loadBusy}
            {loadTargetKind === 'cloud' ? 'Decrypting snapshot…' : 'Loading Gist…'}
          {:else if pendingReplaceConfirm}
            Replace Canvas &amp; Load
          {:else if loadTargetKind === 'cloud'}
            Decrypt &amp; Load Cloud Link
          {:else}
            Load Results
          {/if}
        </button>
      </div>

      <div class="gp-divider"><span>or load local file</span></div>
      <input
        bind:this={fileInputEl}
        type="file"
        accept=".json,application/json"
        class="gp-file-hidden"
        onchange={(e) => void handleLocalFileChange(e)}
      />
      <button
        type="button"
        class="gp-btn-ghost gp-btn-full"
        disabled={loadBusy || isRunning}
        onclick={() => fileInputEl?.click()}
      >
        Open denovo-session.json…
      </button>
    </form>
  {/if}
</div>

<style>
  .gist-pop {
    position: absolute;
    top: calc(100% + 6px);
    right: 0;
    z-index: 65;
    width: min(356px, calc(100vw - 24px));
    max-width: calc(100vw - 24px);
    min-height: 220px;
    box-sizing: border-box;
    padding: 12px;
    background: var(--bg-surface);
    border: 1px solid var(--border-strong);
    border-radius: 9px;
    box-shadow: 0 14px 34px rgba(0, 0, 0, 0.38), var(--node-shadow);
    color: var(--text-body);
    display: flex;
    flex-direction: column;
    gap: 9px;
  }

  .gp-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
  }

  .gp-tabs {
    display: inline-flex;
    align-items: center;
    gap: 2px;
    padding: 2px;
    border-radius: 7px;
    background: var(--bg-surface-2);
    border: 1px solid var(--border);
  }

  .gp-tab {
    border: 1px solid transparent;
    background: transparent;
    color: var(--text-muted);
    font-size: 11px;
    font-weight: 500;
    padding: 3px 9px;
    border-radius: 5px;
    cursor: pointer;
    font-family: inherit;
    white-space: nowrap;
  }

  .gp-tab:hover:not(.active) {
    color: var(--text-primary);
    background: var(--bg-surface-hover);
  }

  .gp-tab.active {
    background: var(--bg-pill);
    color: var(--accent-bright);
    border-color: var(--accent);
    font-weight: 600;
  }

  .gp-close {
    width: 24px;
    height: 24px;
    border-radius: 5px;
    border: 1px solid transparent;
    background: transparent;
    color: var(--text-muted);
    font-size: 16px;
    line-height: 1;
    cursor: pointer;
    display: inline-flex;
    align-items: center;
    justify-content: center;
  }

  .gp-close:hover {
    background: var(--bg-surface-hover);
    color: var(--text-primary);
    border-color: var(--border);
  }

  .gp-stats {
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 11px;
    font-weight: 600;
    color: var(--text-primary);
    background: var(--bg-surface-2);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 5px 8px;
  }

  .gp-cards {
    display: flex;
    flex-direction: column;
    gap: 6px;
  }

  .gp-card {
    border: 1px solid var(--border);
    border-radius: 7px;
    background: var(--bg-surface-2);
    overflow: hidden;
  }

  .gp-card.selected {
    border-color: var(--accent);
    background: var(--bg-surface);
  }

  .gp-card-head {
    width: 100%;
    display: flex;
    align-items: center;
    gap: 7px;
    padding: 7px 9px;
    border: none;
    background: transparent;
    color: var(--text-primary);
    font-size: 11.5px;
    font-weight: 600;
    cursor: pointer;
    text-align: left;
    font-family: inherit;
  }

  .gp-card-head:hover {
    background: var(--bg-surface-hover);
  }

  .gp-card-title {
    flex: 1;
    min-width: 0;
  }

  .gp-card-title code {
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 11px;
  }

  .gp-radio-dot {
    width: 12px;
    height: 12px;
    border-radius: 999px;
    border: 1.5px solid var(--border-strong);
    flex-shrink: 0;
    position: relative;
  }

  .gp-radio-dot.checked {
    border-color: var(--accent);
  }

  .gp-radio-dot.checked::after {
    content: '';
    position: absolute;
    inset: 2px;
    border-radius: 999px;
    background: var(--accent);
  }

  .gp-badge {
    font-size: 9.5px;
    font-weight: 600;
    padding: 1.5px 6px;
    border-radius: 999px;
    white-space: nowrap;
  }

  .gp-badge-local {
    background: rgba(148, 163, 184, 0.14);
    color: var(--text-secondary);
  }

  .gp-badge-e2e {
    background: rgba(16, 185, 129, 0.14);
    color: #34d399;
  }

  .gp-badge-perm {
    background: var(--bg-pill);
    color: var(--accent-bright);
  }

  .gp-card-body {
    padding: 0 9px 9px;
    display: flex;
    flex-direction: column;
    gap: 7px;
  }

  .gp-ttl-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
  }

  .gp-ttl-lbl {
    font-size: 11px;
    font-weight: 600;
    color: var(--text-secondary);
  }

  .gp-ttl-pills {
    display: inline-flex;
    gap: 3px;
  }

  .gp-ttl-pill {
    border: 1px solid var(--border-strong);
    background: var(--bg-surface-2);
    color: var(--text-secondary);
    font-size: 11px;
    font-weight: 600;
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    padding: 2px 8px;
    border-radius: 5px;
    cursor: pointer;
  }

  .gp-ttl-pill.active {
    background: var(--bg-pill);
    color: var(--accent-bright);
    border-color: var(--accent);
  }

  .gp-ttl-pill:disabled {
    opacity: 0.5;
    cursor: not-allowed;
  }

  .gp-consent {
    display: flex;
    align-items: flex-start;
    gap: 6px;
    font-size: 10.5px;
    line-height: 1.38;
    color: var(--text-secondary);
    cursor: pointer;
  }

  .gp-consent input {
    margin-top: 2px;
    flex-shrink: 0;
  }

  .gp-cloud-done {
    display: flex;
    flex-direction: column;
    gap: 7px;
  }

  .gp-cloud-meta {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 6px;
    font-size: 10.5px;
    color: var(--text-muted);
  }

  .gp-link-danger {
    border: none;
    background: transparent;
    color: var(--err-text);
    font-size: 10.5px;
    font-weight: 600;
    cursor: pointer;
    padding: 0;
    text-decoration: underline;
    font-family: inherit;
  }

  .gp-link-danger:disabled {
    opacity: 0.5;
    cursor: not-allowed;
  }

  .gp-live {
    display: flex;
    flex-direction: column;
    gap: 6px;
  }

  .gp-note {
    margin: 0;
    font-size: 11px;
    line-height: 1.42;
    color: var(--text-secondary);
    background: rgba(148, 163, 184, 0.08);
    border: 1px solid var(--border-subtle);
    border-radius: 6px;
    padding: 6px 8px;
  }

  .gp-warn {
    margin: 0;
    font-size: 11px;
    line-height: 1.4;
    color: var(--warn-text);
    background: var(--warn-bg);
    border: 1px solid var(--warn-border);
    border-radius: 6px;
    padding: 5px 8px;
  }

  .gp-err {
    margin: 0;
    font-size: 11px;
    line-height: 1.4;
    color: var(--err-text);
    background: var(--err-bg);
    border: 1px solid var(--err-border);
    border-radius: 6px;
    padding: 6px 8px;
  }

  .gp-step {
    display: flex;
    flex-direction: column;
    gap: 5px;
  }

  .gp-step-lbl,
  .gp-load-lbl {
    display: flex;
    align-items: center;
    gap: 6px;
    font-size: 11.5px;
    font-weight: 600;
    color: var(--text-primary);
  }

  .gp-step-num {
    width: 17px;
    height: 17px;
    border-radius: 999px;
    background: var(--bg-pill);
    border: 1px solid var(--accent);
    color: var(--accent-bright);
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 10px;
    font-weight: 700;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
  }

  .gp-btn-row,
  .gp-url-row {
    display: flex;
    align-items: center;
    gap: 6px;
  }

  .gp-btn-primary {
    height: 28px;
    padding: 0 10px;
    border-radius: 6px;
    border: 1px solid var(--accent);
    background: var(--accent);
    color: #ffffff;
    font-size: 11.5px;
    font-weight: 600;
    cursor: pointer;
    white-space: nowrap;
    font-family: inherit;
  }

  .gp-btn-primary:hover:not(:disabled) {
    filter: brightness(1.08);
  }

  .gp-btn-primary:disabled {
    opacity: 0.48;
    cursor: not-allowed;
  }

  .gp-btn-primary.copied {
    background: #10b981;
    border-color: #10b981;
  }

  .gp-btn-full {
    width: 100%;
    height: 30px;
  }

  .gp-btn-ghost {
    height: 28px;
    padding: 0 10px;
    border-radius: 6px;
    border: 1px solid var(--border-strong);
    background: var(--bg-surface-2);
    color: var(--text-body);
    font-size: 11.5px;
    font-weight: 500;
    cursor: pointer;
    white-space: nowrap;
    font-family: inherit;
  }

  .gp-btn-ghost:hover:not(:disabled) {
    background: var(--bg-surface-hover);
    border-color: var(--accent);
  }

  .gp-btn-ghost:disabled {
    opacity: 0.48;
    cursor: not-allowed;
  }

  .gp-gh-link {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    height: 28px;
    padding: 0 10px;
    border-radius: 6px;
    border: 1px solid var(--border-strong);
    background: var(--bg-surface-2);
    color: var(--accent-bright);
    font-size: 11.5px;
    font-weight: 600;
    text-decoration: none;
    align-self: flex-start;
  }

  .gp-gh-link:hover {
    background: var(--bg-surface-hover);
    border-color: var(--accent);
  }

  .gp-hint {
    margin: 0;
    font-size: 11px;
    line-height: 1.4;
    color: var(--text-muted);
  }

  .gp-hint code,
  .gp-note code,
  .gp-warn code,
  .gp-consent code,
  .gp-load-lbl code {
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 10.5px;
    color: var(--accent-bright);
  }

  .gp-input {
    width: 100%;
    min-width: 0;
    box-sizing: border-box;
    height: 28px;
    padding: 0 8px;
    font-size: 11px;
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    color: var(--text-primary);
    background: var(--bg-input);
    border: 1px solid var(--border-strong);
    border-radius: 6px;
    outline: none;
  }

  .gp-input:focus {
    border-color: var(--accent);
  }

  .gp-input-ro {
    flex: 1;
  }

  .gp-load-form {
    display: flex;
    flex-direction: column;
    gap: 8px;
    margin: 0;
  }

  .gp-load-actions {
    display: flex;
    padding-top: 2px;
  }

  .gp-divider {
    display: flex;
    align-items: center;
    gap: 8px;
    font-size: 10.5px;
    color: var(--text-muted);
    margin: 2px 0;
  }

  .gp-divider::before,
  .gp-divider::after {
    content: '';
    flex: 1;
    height: 1px;
    background: var(--border);
  }

  .gp-file-hidden {
    display: none;
  }

  .gp-pipeline {
    display: flex;
    flex-direction: column;
    gap: 8px;
  }

  .gp-pipe-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    font-size: 11.5px;
    font-weight: 600;
    color: var(--text-primary);
  }

  .gp-pipe-upsell {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 6px;
    font-size: 10.5px;
    color: var(--text-muted);
    padding-top: 2px;
  }

  .gp-pipe-foot {
    display: flex;
    justify-content: flex-start;
    padding-top: 4px;
    border-top: 1px solid var(--border);
  }

  .gp-link-btn {
    border: none;
    background: transparent;
    color: var(--accent-bright);
    font-size: 11px;
    font-weight: 600;
    padding: 0;
    cursor: pointer;
    font-family: inherit;
    white-space: nowrap;
  }

  .gp-link-btn:hover {
    text-decoration: underline;
  }
</style>
