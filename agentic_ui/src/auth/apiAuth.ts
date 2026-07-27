/**
 * Authenticated fetch: Bearer access token, refresh on 401 (Djoser-style).
 */

import {
  clearSession,
  getStoredAccessToken,
  getStoredRefreshToken,
  saveTokenPair,
  type TokenPair,
} from "./session";

const API_BASE = import.meta.env.VITE_API_URL || "http://localhost:8001";

let refreshInFlight: Promise<boolean> | null = null;

async function readErrorDetail(res: Response, fallback: string): Promise<string> {
  const text = await res.text().catch(() => "");
  if (text) {
    try {
      const parsed = JSON.parse(text) as { detail?: unknown; message?: unknown; error?: unknown };
      const detail = parsed.detail ?? parsed.message ?? parsed.error;
      if (typeof detail === "string" && detail.trim()) return detail;
      if (Array.isArray(detail)) return detail.map((x) => JSON.stringify(x)).join("; ");
      if (detail != null) return String(detail);
    } catch {
      return text.slice(0, 300);
    }
  }
  return `${fallback} (HTTP ${res.status}${res.statusText ? ` ${res.statusText}` : ""})`;
}

async function refreshAccessToken(): Promise<boolean> {
  const refresh = getStoredRefreshToken();
  if (!refresh) return false;
  const res = await fetch(`${API_BASE}/auth/token/refresh`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ refresh }),
  });
  if (!res.ok) {
    const detail = await readErrorDetail(res, "Session ended");
    const replaced =
      /signed in elsewhere|revoked|session ended/i.test(detail) || res.status === 401;
    clearSession(replaced ? "replaced" : "expired");
    return false;
  }
  const pair = (await res.json()) as TokenPair;
  saveTokenPair(pair);
  return true;
}

export async function authFetch(input: string, init: RequestInit = {}): Promise<Response> {
  const headers = new Headers(init.headers);
  const access = getStoredAccessToken();
  if (access) {
    headers.set("Authorization", `Bearer ${access}`);
  }

  let res = await fetch(input, { ...init, headers });

  if (res.status === 401 && getStoredRefreshToken()) {
    if (!refreshInFlight) {
      refreshInFlight = refreshAccessToken().finally(() => {
        refreshInFlight = null;
      });
    }
    const ok = await refreshInFlight;
    if (ok) {
      const retryHeaders = new Headers(init.headers);
      const newAccess = getStoredAccessToken();
      if (newAccess) {
        retryHeaders.set("Authorization", `Bearer ${newAccess}`);
      }
      res = await fetch(input, { ...init, headers: retryHeaders });
    }
  }

  return res;
}

export async function loginWithPassword(email: string, password: string): Promise<TokenPair> {
  const res = await fetch(`${API_BASE}/auth/token/login`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ email, password }),
  });
  if (!res.ok) {
    throw new Error(await readErrorDetail(res, "Login failed"));
  }
  const pair = (await res.json()) as TokenPair;
  saveTokenPair(pair);
  return pair;
}

export async function registerAccount(
  email: string,
  password: string,
  displayName?: string,
): Promise<TokenPair> {
  const res = await fetch(`${API_BASE}/auth/register`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ email, password, display_name: displayName || undefined }),
  });
  if (!res.ok) {
    throw new Error(await readErrorDetail(res, "Registration failed"));
  }
  const pair = (await res.json()) as TokenPair;
  saveTokenPair(pair);
  return pair;
}

export async function exchangeIdpToken(provider: "entra_work" | "entra_external", idToken: string): Promise<TokenPair> {
  const res = await fetch(`${API_BASE}/auth/token/exchange`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ provider, id_token: idToken }),
  });
  if (!res.ok) {
    throw new Error(await readErrorDetail(res, "Sign-in exchange failed"));
  }
  const pair = (await res.json()) as TokenPair;
  saveTokenPair(pair);
  return pair;
}

export async function logoutApi(): Promise<void> {
  const refresh = getStoredRefreshToken();
  const access = getStoredAccessToken();
  if (refresh) {
    try {
      const headers: Record<string, string> = { "Content-Type": "application/json" };
      if (access) headers.Authorization = `Bearer ${access}`;
      await fetch(`${API_BASE}/auth/logout`, {
        method: "POST",
        headers,
        body: JSON.stringify({ refresh }),
      });
    } catch {
      /* ignore */
    }
  }
  clearSession("logout");
}

export function apiBase(): string {
  return API_BASE;
}
