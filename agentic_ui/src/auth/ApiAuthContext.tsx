import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
  type ReactNode,
} from "react";
import { InteractionStatus, type AccountInfo } from "@azure/msal-browser";
import { useMsal } from "@azure/msal-react";
import { exchangeIdpToken, loginWithPassword, logoutApi, registerAccount } from "./apiAuth";
import { msalReady, msalSupported } from "./msalInstance";
import { b2cLoginRequest, loginRequest, workTokenRequest } from "./msalConfig";
import {
  getStoredUser,
  isSessionPresent,
  SESSION_ENDED_EVENT,
  type AuthUser,
  type SessionEndReason,
  type TokenPair,
} from "./session";

type ApiAuthContextValue = {
  user: AuthUser | null;
  isAuthenticated: boolean;
  loading: boolean;
  error: string | null;
  loginLocal: (email: string, password: string) => Promise<void>;
  registerLocal: (email: string, password: string, displayName?: string) => Promise<void>;
  loginWorkMicrosoft: () => Promise<void>;
  loginExternalMicrosoft: () => Promise<void>;
  logout: () => Promise<void>;
  clearError: () => void;
  microsoftAvailable: boolean;
};

const ApiAuthContext = createContext<ApiAuthContextValue | null>(null);

const MSAL_UNAVAILABLE_MESSAGE =
  "Microsoft sign-in requires a secure connection (HTTPS). Use email and password, or open this site over HTTPS.";

export function useApiAuth(): ApiAuthContextValue {
  const ctx = useContext(ApiAuthContext);
  if (!ctx) {
    throw new Error("useApiAuth must be used within ApiAuthProvider");
  }
  return ctx;
}

function providerFromAccount(account: { environment?: string; homeAccountId?: string } | null) {
  const env = (account?.environment || "").toLowerCase();
  const home = (account?.homeAccountId || "").toLowerCase();
  if (env.includes("b2clogin") || home.includes("b2clogin")) {
    return "entra_external" as const;
  }
  return "entra_work" as const;
}

export default function ApiAuthProvider({ children }: { children: ReactNode }) {
  const { instance, inProgress } = useMsal();
  const [user, setUser] = useState<AuthUser | null>(() => getStoredUser());
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const onSessionEnded = (event: Event) => {
      const reason = (event as CustomEvent<{ reason?: SessionEndReason }>).detail?.reason;
      setUser(null);
      if (reason === "replaced") {
        setError("session_replaced");
      }
    };
    window.addEventListener(SESSION_ENDED_EVENT, onSessionEnded);
    return () => window.removeEventListener(SESSION_ENDED_EVENT, onSessionEnded);
  }, []);

  const applyPair = useCallback((pair: TokenPair) => {
    setUser(pair.user);
    setError(null);
  }, []);

  const exchangeMicrosoftSession = useCallback(
    async (idToken: string, provider: "entra_work" | "entra_external") => {
      const pair = await exchangeIdpToken(provider, idToken);
      applyPair(pair);
    },
    [applyPair],
  );

  const acquireIdTokenForAccount = useCallback(
    async (provider: "entra_work" | "entra_external", account: AccountInfo) => {
      const request =
        provider === "entra_external" && b2cLoginRequest ? b2cLoginRequest : workTokenRequest;
      const result = await instance.acquireTokenSilent({ ...request, account });
      if (!result.idToken) {
        throw new Error("Microsoft did not return an ID token.");
      }
      return result.idToken;
    },
    [instance],
  );

  const tryExchangeExistingMsalAccount = useCallback(async () => {
    const accounts = instance.getAllAccounts();
    if (!accounts.length) return;

    const account = accounts[0];
    instance.setActiveAccount(account);
    const provider = providerFromAccount(account);

    const attempts: Array<"entra_work" | "entra_external"> =
      provider === "entra_external" ? ["entra_external", "entra_work"] : ["entra_work"];

    let lastErr: unknown;
    for (const p of attempts) {
      try {
        const idToken = await acquireIdTokenForAccount(p, account);
        await exchangeMicrosoftSession(idToken, p);
        return;
      } catch (e) {
        lastErr = e;
      }
    }
    const msg =
      lastErr instanceof Error
        ? lastErr.message
        : "Could not complete sign-in with Microsoft. Check API Azure settings and JWT_SECRET_KEY.";
    setError(msg);
    console.error("[auth] Microsoft token exchange failed:", lastErr);
  }, [instance, acquireIdTokenForAccount, exchangeMicrosoftSession]);

  useEffect(() => {
    if (inProgress !== InteractionStatus.None) {
      return;
    }

    let cancelled = false;

    (async () => {
      try {
        if (!msalSupported) {
          if (isSessionPresent()) setUser(getStoredUser());
          return;
        }

        await msalReady;

        const redirectResult = await instance.handleRedirectPromise();
        if (cancelled) return;

        if (redirectResult?.idToken) {
          const provider = providerFromAccount(redirectResult.account);
          try {
            await exchangeMicrosoftSession(redirectResult.idToken, provider);
            return;
          } catch (e) {
            const msg = e instanceof Error ? e.message : "Sign-in exchange failed after Microsoft redirect.";
            setError(msg);
            console.error("[auth] redirect exchange failed:", e);
            return;
          }
        }

        if (isSessionPresent()) {
          setUser(getStoredUser());
          return;
        }

        await tryExchangeExistingMsalAccount();
      } finally {
        if (!cancelled) setLoading(false);
      }
    })();

    return () => {
      cancelled = true;
    };
  }, [inProgress, instance, exchangeMicrosoftSession, tryExchangeExistingMsalAccount]);

  const loginLocal = useCallback(
    async (email: string, password: string) => {
      setError(null);
      try {
        const pair = await loginWithPassword(email, password);
        applyPair(pair);
      } catch (e) {
        const msg = e instanceof Error ? e.message : "Login failed";
        setError(msg);
        throw e;
      }
    },
    [applyPair],
  );

  const registerLocal = useCallback(
    async (email: string, password: string, displayName?: string) => {
      setError(null);
      try {
        const pair = await registerAccount(email, password, displayName);
        applyPair(pair);
      } catch (e) {
        const msg = e instanceof Error ? e.message : "Registration failed";
        setError(msg);
        throw e;
      }
    },
    [applyPair],
  );

  const loginWorkMicrosoft = useCallback(async () => {
    setError(null);
    if (!msalSupported) {
      setError(MSAL_UNAVAILABLE_MESSAGE);
      return;
    }
    setLoading(true);
    try {
      await msalReady;
      await instance.loginRedirect(loginRequest);
    } catch (e) {
      setLoading(false);
      const msg = e instanceof Error ? e.message : "Microsoft sign-in failed";
      setError(msg);
      throw e;
    }
  }, [instance]);

  const loginExternalMicrosoft = useCallback(async () => {
    setError(null);
    if (!msalSupported) {
      setError(MSAL_UNAVAILABLE_MESSAGE);
      return;
    }
    if (!b2cLoginRequest) {
      setError("External Microsoft sign-up is not configured (VITE_AZURE_B2C_*).");
      return;
    }
    setLoading(true);
    try {
      await msalReady;
      await instance.loginRedirect({
        ...b2cLoginRequest,
        scopes: b2cLoginRequest.scopes,
      });
    } catch (e) {
      setLoading(false);
      const msg = e instanceof Error ? e.message : "Microsoft sign-in failed";
      setError(msg);
      throw e;
    }
  }, [instance]);

  const logout = useCallback(async () => {
    await logoutApi();
    setUser(null);
    if (!msalSupported) return;
    const accounts = instance.getAllAccounts();
    if (accounts.length) {
      await instance.logoutRedirect({ postLogoutRedirectUri: window.location.origin });
    }
  }, [instance]);

  const value = useMemo(
    () => ({
      user,
      isAuthenticated: Boolean(user && isSessionPresent()),
      loading: loading || inProgress !== InteractionStatus.None,
      error,
      loginLocal,
      registerLocal,
      loginWorkMicrosoft,
      loginExternalMicrosoft,
      logout,
      clearError: () => setError(null),
      microsoftAvailable: msalSupported,
    }),
    [
      user,
      loading,
      inProgress,
      error,
      loginLocal,
      registerLocal,
      loginWorkMicrosoft,
      loginExternalMicrosoft,
      logout,
    ],
  );

  return <ApiAuthContext.Provider value={value}>{children}</ApiAuthContext.Provider>;
}
