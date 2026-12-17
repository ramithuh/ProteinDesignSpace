// Client-side SvelteKit hooks — graceful recovery from stale hashed chunks after a deploy.

const RELOAD_GUARD_KEY = 'denovo-chunk-reload-ts';
const RELOAD_COOLDOWN_MS = 15_000;

function reloadOnceForStaleChunk(): boolean {
  if (typeof window === 'undefined') return false;
  try {
    const last = Number(sessionStorage.getItem(RELOAD_GUARD_KEY) ?? '0');
    const now = Date.now();
    if (Number.isFinite(last) && now - last < RELOAD_COOLDOWN_MS) {
      return false;
    }
    sessionStorage.setItem(RELOAD_GUARD_KEY, String(now));
  } catch {
    /* private mode or storage unavailable: proceed with single reload */
  }
  window.location.reload();
  return true;
}

if (typeof window !== 'undefined') {
  window.addEventListener('vite:preloadError', (event) => {
    event.preventDefault();
    reloadOnceForStaleChunk();
  });
}

export function handleError({ error }: { error: unknown }) {
  const msg = error instanceof Error ? error.message : String(error ?? '');
  if (/Unable to preload CSS|Failed to fetch dynamically imported module|Importing a module script failed/i.test(msg)) {
    reloadOnceForStaleChunk();
  }
  console.error(error);
}
