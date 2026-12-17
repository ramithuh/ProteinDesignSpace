// Shared coordinator so at most one nested benchmark flyout is open at a time (no stacked shadows).
let closeActiveNestedFlyout: (() => void) | null = null;

export function claimActiveNestedFlyout(closer: () => void): void {
  if (closeActiveNestedFlyout && closeActiveNestedFlyout !== closer) {
    closeActiveNestedFlyout();
  }
  closeActiveNestedFlyout = closer;
}

export function releaseActiveNestedFlyout(closer: () => void): void {
  if (closeActiveNestedFlyout === closer) {
    closeActiveNestedFlyout = null;
  }
}
