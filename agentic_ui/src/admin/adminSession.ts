export type AdminGroupSummary = {
  id: string;
  name: string;
  display_name: string;
};

export type AdminUser = {
  id: string;
  email: string | null;
  display_name: string | null;
  auth_provider: string;
  is_active: boolean;
  is_superuser: boolean;
  is_curator: boolean;
  created_at?: string;
  last_seen_at?: string;
  groups?: string[];
  group_ids?: string[];
  group_details?: AdminGroupSummary[];
};

export type AdminTokenPair = {
  access: string;
  refresh: string;
  user: AdminUser;
};

const ACCESS_KEY = "predsciquery.admin.access";
const REFRESH_KEY = "predsciquery.admin.refresh";
const USER_KEY = "predsciquery.admin.user";

export function getAdminAccess(): string | null {
  return sessionStorage.getItem(ACCESS_KEY);
}

export function getAdminRefresh(): string | null {
  return sessionStorage.getItem(REFRESH_KEY);
}

export function getAdminUser(): AdminUser | null {
  const raw = sessionStorage.getItem(USER_KEY);
  if (!raw) return null;
  try {
    return JSON.parse(raw) as AdminUser;
  } catch {
    return null;
  }
}

export function saveAdminSession(pair: AdminTokenPair): void {
  sessionStorage.setItem(ACCESS_KEY, pair.access);
  sessionStorage.setItem(REFRESH_KEY, pair.refresh);
  sessionStorage.setItem(USER_KEY, JSON.stringify(pair.user));
}

export function clearAdminSession(): void {
  sessionStorage.removeItem(ACCESS_KEY);
  sessionStorage.removeItem(REFRESH_KEY);
  sessionStorage.removeItem(USER_KEY);
}

export function isAdminSessionPresent(): boolean {
  return Boolean(getAdminAccess() && getAdminRefresh());
}

export function isAdminOrCurator(user: AdminUser | null | undefined): boolean {
  return Boolean(user?.is_superuser || user?.is_curator);
}

/** Microsoft Entra work accounts — no local password or admin roles on /admin yet. */
export function isEntraWorkAuthProvider(authProvider: string): boolean {
  return authProvider === "entra_work";
}

/** Microsoft Entra / B2C accounts — no local password login on /admin. */
export function isEntraAuthProvider(authProvider: string): boolean {
  return authProvider === "entra_work" || authProvider === "entra_external";
}
