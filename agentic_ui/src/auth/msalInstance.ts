import { PublicClientApplication } from "@azure/msal-browser";
import { msalConfig } from "./msalConfig";

/**
 * MSAL needs Web Crypto, which browsers only expose in a secure context
 * (HTTPS or localhost). Constructing it over plain HTTP throws
 * `crypto_nonexistent` and would take the whole app down, so fall back to
 * API password login instead.
 */
export const msalSupported: boolean =
  typeof window !== "undefined" && Boolean(window.crypto?.subtle);

function createMsalInstance(): PublicClientApplication | null {
  if (!msalSupported) {
    console.warn(
      "[MSAL] disabled: no Web Crypto in this context. Serve the UI over HTTPS or localhost to enable Microsoft sign-in.",
    );
    return null;
  }
  try {
    return new PublicClientApplication(msalConfig);
  } catch (e) {
    console.error("[MSAL] initialization failed; Microsoft sign-in disabled:", e);
    return null;
  }
}

/** Shared MSAL instance — must be initialized before redirect/login APIs (MSAL v5). */
export const msalInstance = createMsalInstance();

/** Await once at app startup before handleRedirectPromise / loginRedirect. */
export const msalReady: Promise<void> = msalInstance
  ? msalInstance.initialize()
  : Promise.resolve();
