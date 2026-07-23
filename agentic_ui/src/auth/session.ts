/** App JWT session (Djoser-style access + refresh). */

export type AuthUser = {
  id: string;
  email: string | null;
  display_name: string | null;
  auth_provider: string;
};

export type TokenPair = {
  access: string;
  refresh: string;
  token_type: string;
  expires_in: number;
  user: AuthUser;
};

const ACCESS_KEY = "predsciquery.access";
const REFRESH_KEY = "predsciquery.refresh";
const USER_KEY = "predsciquery.user";

export function getStoredAccessToken(): string | null {
  return sessionStorage.getItem(ACCESS_KEY);
}

export function getStoredRefreshToken(): string | null {
  return sessionStorage.getItem(REFRESH_KEY);
}

export function getStoredUser(): AuthUser | null {
  const raw = sessionStorage.getItem(USER_KEY);
  if (!raw) return null;
  try {
    return JSON.parse(raw) as AuthUser;
  } catch {
    return null;
  }
}

export function saveTokenPair(pair: TokenPair): void {
  sessionStorage.setItem(ACCESS_KEY, pair.access);
  sessionStorage.setItem(REFRESH_KEY, pair.refresh);
  sessionStorage.setItem(USER_KEY, JSON.stringify(pair.user));
}

export function clearSession(): void {
  sessionStorage.removeItem(ACCESS_KEY);
  sessionStorage.removeItem(REFRESH_KEY);
  sessionStorage.removeItem(USER_KEY);
}

export function isSessionPresent(): boolean {
  return Boolean(getStoredAccessToken() && getStoredRefreshToken());
}
