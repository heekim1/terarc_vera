import { type Configuration, LogLevel } from "@azure/msal-browser";

/**
 * Microsoft Entra ID (Azure AD) MSAL Configuration
 *
 * To set up your app registration:
 * 1. Go to https://entra.microsoft.com → App registrations → New registration
 * 2. Set Redirect URI to: http://localhost:5173 (SPA)
 * 3. Copy the Application (client) ID and Directory (tenant) ID below
 * 4. Under "Authentication" → enable "ID tokens" and "Access tokens"
 */

// ⚠️ Replace these with your own Azure App Registration values
const CLIENT_ID = import.meta.env.VITE_AZURE_CLIENT_ID || "YOUR_CLIENT_ID";
const TENANT_ID = import.meta.env.VITE_AZURE_TENANT_ID || "YOUR_TENANT_ID";

/** Use the current host so SSO aliases (e.g. pq-dev vs sciquery-dev) stay on the same origin. */
const REDIRECT_URI =
  typeof window !== "undefined"
    ? window.location.origin
    : import.meta.env.VITE_REDIRECT_URI || "http://localhost:5173";

if (typeof window !== "undefined") {
  console.info("[MSAL] effective redirectUri:", REDIRECT_URI, "| host:", window.location.host);
}

export const msalConfig: Configuration = {
  auth: {
    clientId: CLIENT_ID,
    authority: `https://login.microsoftonline.com/${TENANT_ID}`,
    redirectUri: REDIRECT_URI,
    postLogoutRedirectUri: REDIRECT_URI,
  },
  cache: {
    cacheLocation: "sessionStorage", // "sessionStorage" or "localStorage"
  },
  system: {
    loggerOptions: {
      loggerCallback: (level, message, containsPii) => {
        if (containsPii) return;
        switch (level) {
          case LogLevel.Error:
            console.error(message);
            break;
          case LogLevel.Warning:
            console.warn(message);
            break;
          case LogLevel.Info:
            // console.info(message);  // Uncomment for debugging
            break;
          case LogLevel.Verbose:
            // console.debug(message); // Uncomment for debugging
            break;
        }
      },
      logLevel: LogLevel.Warning,
    },
  },
};

/**
 * Scopes to request during login.
 * - "openid" and "profile" are required for SSO
 * - "User.Read" allows reading the signed-in user's profile from MS Graph
 * - Add custom API scopes as needed (e.g., "api://YOUR_API_CLIENT_ID/access")
 */
/** Redirect login — openid + profile ensures a usable ID token for backend exchange. */
export const loginRequest = {
  scopes: ["openid", "profile"],
};

/** Silent token refresh for backend exchange (avoid extra Graph consent on repeat visits). */
export const workTokenRequest = {
  scopes: ["openid", "profile"],
};

const B2C_TENANT = import.meta.env.VITE_AZURE_B2C_TENANT_ID || "";
const B2C_CLIENT = import.meta.env.VITE_AZURE_B2C_CLIENT_ID || "";
const B2C_POLICY = import.meta.env.VITE_AZURE_B2C_POLICY || "B2C_1_signupsignin";

export const b2cAuthority =
  B2C_TENANT && B2C_CLIENT
    ? `https://${B2C_TENANT}.b2clogin.com/${B2C_TENANT}/${B2C_POLICY}`
    : "";

/** External self-sign-up (B2C / External ID). Requires VITE_AZURE_B2C_* env vars. */
export const b2cLoginRequest = b2cAuthority
  ? {
      authority: b2cAuthority,
      scopes: ["openid", "profile"],
    }
  : null;

/**
 * MS Graph API endpoint for fetching user profile
 */
export const graphConfig = {
  graphMeEndpoint: "https://graph.microsoft.com/v1.0/me",
};
