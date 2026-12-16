/** Safe PWA Service Worker auto-upgrade decision helpers.
 *
 * Ensures deployed workbench updates propagate automatically without:
 *  - reloading during the very first Service Worker install;
 *  - interrupting an active quantum chemistry calculation or SMILES import; or
 *  - entering a reload loop if the same SW version fires controllerchange twice.
 */

export const SW_RELOAD_GUARD_KEY = "gqc.sw.lastReload";
export const SW_RELOAD_COOLDOWN_MS = 15_000;

/** Read the last auto-reload guard record from sessionStorage (safe in private mode). */
export function readReloadGuard(storage) {
  try {
    const raw = storage?.getItem?.(SW_RELOAD_GUARD_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw);
    if (parsed && typeof parsed === "object" && Number.isFinite(parsed.timestamp)) {
      return {version: String(parsed.version ?? ""), timestamp: Number(parsed.timestamp)};
    }
  } catch {
    // Ignore unavailable or malformed sessionStorage.
  }
  return null;
}

/** Persist the version and timestamp of an automatic update reload. */
export function writeReloadGuard(storage, version, nowMs = Date.now()) {
  try {
    storage?.setItem?.(SW_RELOAD_GUARD_KEY, JSON.stringify({
      version: String(version ?? ""),
      timestamp: Number(nowMs),
    }));
  } catch {
    // Private browsing or quota.
  }
}

/** Decide how the page should react when a new Service Worker takes control.
 *
 * Returns:
 *  - "ignore": first-ever Service Worker activation (no prior controller).
 *  - "reload": safe to reload immediately to apply the new release.
 *  - "banner": calculation in progress or reload guard tripped; show non-blocking banner.
 */
export function decideSwUpdateAction({
  hadInitialController,
  isBusy,
  nextVersion = "",
  lastReloadRecord = null,
  nowMs = Date.now(),
  cooldownMs = SW_RELOAD_COOLDOWN_MS,
}) {
  if (!hadInitialController) return "ignore";
  if (isBusy) return "banner";
  if (lastReloadRecord) {
    const sameStampedVersion = Boolean(nextVersion && nextVersion !== "dev" && lastReloadRecord.version === nextVersion);
    const withinCooldown = Number.isFinite(lastReloadRecord.timestamp) &&
      (nowMs - lastReloadRecord.timestamp) >= 0 &&
      (nowMs - lastReloadRecord.timestamp) < cooldownMs;
    if (sameStampedVersion || withinCooldown) return "banner";
  }
  return "reload";
}
