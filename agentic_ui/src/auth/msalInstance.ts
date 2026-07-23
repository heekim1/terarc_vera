import { PublicClientApplication } from "@azure/msal-browser";
import { msalConfig } from "./msalConfig";

/** Shared MSAL instance — must be initialized before redirect/login APIs (MSAL v5). */
export const msalInstance = new PublicClientApplication(msalConfig);

/** Await once at app startup before handleRedirectPromise / loginRedirect. */
export const msalReady: Promise<void> = msalInstance.initialize();
