import { apiBase } from "../auth/apiAuth";
import { translateAdminApiError } from "../i18n";
import {
  clearAdminSession,
  getAdminAccess,
  getAdminRefresh,
  getAdminUser,
  isAdminOrCurator,
  saveAdminSession,
  type AdminTokenPair,
  type AdminUser,
} from "./adminSession";
export type { AdminUser } from "./adminSession";

const BASE = apiBase();

let refreshInFlight: Promise<boolean> | null = null;

async function refreshAdminToken(): Promise<boolean> {
  const refresh = getAdminRefresh();
  if (!refresh) return false;
  const res = await fetch(`${BASE}/auth/token/refresh`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ refresh }),
  });
  if (!res.ok) {
    clearAdminSession();
    return false;
  }
  const pair = (await res.json()) as AdminTokenPair;
  const prev = getAdminUser();
  const user = pair.user as AdminUser;
  const merged: AdminUser = {
    ...user,
    is_superuser: user.is_superuser ?? prev?.is_superuser ?? false,
    is_curator: user.is_curator ?? prev?.is_curator ?? false,
    is_active: user.is_active ?? prev?.is_active ?? true,
  };
  if (!isAdminOrCurator(merged)) {
    clearAdminSession();
    return false;
  }
  saveAdminSession({ ...pair, user: merged });
  return true;
}

export async function adminFetch(input: string, init: RequestInit = {}): Promise<Response> {
  const headers = new Headers(init.headers);
  const access = getAdminAccess();
  if (access) headers.set("Authorization", `Bearer ${access}`);

  let res = await fetch(input, { ...init, headers });

  if (res.status === 401 && getAdminRefresh()) {
    if (!refreshInFlight) {
      refreshInFlight = refreshAdminToken().finally(() => {
        refreshInFlight = null;
      });
    }
    if (await refreshInFlight) {
      const retryHeaders = new Headers(init.headers);
      const newAccess = getAdminAccess();
      if (newAccess) retryHeaders.set("Authorization", `Bearer ${newAccess}`);
      res = await fetch(input, { ...init, headers: retryHeaders });
    }
  }
  return res;
}

async function parseError(res: Response): Promise<string> {
  const err = await res.json().catch(() => ({ detail: res.statusText }));
  const d = err.detail;
  let message: string;
  if (typeof d === "string") message = d;
  else if (Array.isArray(d)) message = d.map((x) => x.msg || JSON.stringify(x)).join("; ");
  else message = res.statusText;
  return translateAdminApiError(message);
}

export async function adminLogin(email: string, password: string): Promise<AdminTokenPair> {
  const res = await fetch(`${BASE}/admin/api/login`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ email, password }),
  });
  if (!res.ok) throw new Error(await parseError(res));
  const pair = (await res.json()) as AdminTokenPair;
  if (!isAdminOrCurator(pair.user)) {
    clearAdminSession();
    throw new Error("This account is not an administrator or curator.");
  }
  saveAdminSession(pair);
  return pair;
}

export async function adminLogout(): Promise<void> {
  const refresh = getAdminRefresh();
  if (refresh) {
    try {
      await fetch(`${BASE}/auth/logout`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ refresh }),
      });
    } catch {
      /* ignore */
    }
  }
  clearAdminSession();
}

export type AdminUserInput = {
  email: string;
  password?: string;
  display_name?: string;
  is_superuser?: boolean;
  is_curator?: boolean;
  is_active?: boolean;
  group_ids?: string[];
};

export type AdminGroupCorpusScope = {
  resource_type: string;
  category: string | null;
  created_at?: string;
};

export type AdminGroup = {
  id: string;
  name: string;
  display_name: string;
  description: string | null;
  created_at: string;
  member_count: number;
  corpus_scopes?: AdminGroupCorpusScope[];
};

export type AdminGroupInput = {
  name: string;
  display_name?: string;
  description?: string | null;
};

export type AdminUserListOptions = {
  search?: string;
  limit?: number;
  offset?: number;
};

export async function fetchAdminUsers(
  options: AdminUserListOptions = {},
): Promise<{ total: number; items: AdminUser[] }> {
  const params = new URLSearchParams();
  if (options.search?.trim()) params.set("search", options.search.trim());
  if (options.limit != null) params.set("limit", String(options.limit));
  if (options.offset != null) params.set("offset", String(options.offset));
  const q = params.toString();
  const res = await adminFetch(`${BASE}/admin/api/users${q ? `?${q}` : ""}`);
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function fetchAdminUser(userId: string): Promise<AdminUser> {
  const res = await adminFetch(`${BASE}/admin/api/users/${encodeURIComponent(userId)}`);
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function createAdminUser(body: AdminUserInput): Promise<AdminUser> {
  const res = await adminFetch(`${BASE}/admin/api/users`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function updateAdminUser(userId: string, body: Partial<AdminUserInput>): Promise<AdminUser> {
  const res = await adminFetch(`${BASE}/admin/api/users/${encodeURIComponent(userId)}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function deleteAdminUser(userId: string): Promise<void> {
  const res = await adminFetch(`${BASE}/admin/api/users/${encodeURIComponent(userId)}`, {
    method: "DELETE",
  });
  if (!res.ok) throw new Error(await parseError(res));
}

export async function fetchAdminGroups(): Promise<{ total: number; items: AdminGroup[] }> {
  const res = await adminFetch(`${BASE}/admin/api/groups`);
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function createAdminGroup(body: AdminGroupInput): Promise<AdminGroup> {
  const res = await adminFetch(`${BASE}/admin/api/groups`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function updateAdminGroup(
  groupId: string,
  body: Partial<AdminGroupInput>,
): Promise<AdminGroup> {
  const res = await adminFetch(`${BASE}/admin/api/groups/${encodeURIComponent(groupId)}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function deleteAdminGroup(groupId: string): Promise<void> {
  const res = await adminFetch(`${BASE}/admin/api/groups/${encodeURIComponent(groupId)}`, {
    method: "DELETE",
  });
  if (!res.ok) throw new Error(await parseError(res));
}

export async function setAdminGroupCorpusScopes(
  groupId: string,
  scopes: Array<{ resource_type: string; category?: string | null }>,
): Promise<AdminGroup> {
  const res = await adminFetch(
    `${BASE}/admin/api/groups/${encodeURIComponent(groupId)}/corpus-scopes`,
    {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ scopes }),
    },
  );
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function fetchCorpusScopeOptions(): Promise<{
  resource_types: string[];
  public_builtins?: string[];
}> {
  const res = await adminFetch(`${BASE}/admin/api/corpus-scope-options`);
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function setAdminUserGroups(userId: string, groupIds: string[]): Promise<AdminUser> {
  const res = await adminFetch(`${BASE}/admin/api/users/${encodeURIComponent(userId)}/groups`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ group_ids: groupIds }),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export type UsageEvent = {
  id: number;
  user_id: string;
  email: string | null;
  endpoint: string;
  method: string;
  created_at: string;
};

export type UsageSummaryRow = {
  user_id: string;
  email: string | null;
  display_name: string | null;
  event_count: number;
};

export async function fetchUsageDashboard(
  range: string,
  userId?: string,
  pagination?: import("../components/UsageDashboard").UsageDashboardPagination,
): Promise<import("../components/UsageDashboard").UsageDashboardData> {
  const params = new URLSearchParams({ range });
  if (userId) params.set("user_id", userId);
  const pageSize = pagination?.pageSize ?? 15;
  params.set("by_user_limit", String(pageSize));
  params.set("by_user_offset", String(pagination?.byUserOffset ?? 0));
  params.set("by_user_models_limit", String(pageSize));
  params.set("by_user_models_offset", String(pagination?.byUserModelsOffset ?? 0));
  const res = await adminFetch(`${BASE}/admin/api/usage/dashboard?${params}`);
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function fetchUsageSummary(): Promise<UsageSummaryRow[]> {
  const res = await adminFetch(`${BASE}/admin/api/usage/summary`);
  if (!res.ok) throw new Error(await parseError(res));
  const data = await res.json();
  return data.items as UsageSummaryRow[];
}

export async function fetchUsageEvents(userId?: string): Promise<{ total: number; items: UsageEvent[] }> {
  const q = userId ? `?user_id=${encodeURIComponent(userId)}&limit=200` : "?limit=200";
  const res = await adminFetch(`${BASE}/admin/api/usage/events${q}`);
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function deleteUsageEvent(eventId: number): Promise<void> {
  const res = await adminFetch(`${BASE}/admin/api/usage/events/${eventId}`, { method: "DELETE" });
  if (!res.ok) throw new Error(await parseError(res));
}

export type CapacityAlert = {
  level: "warning" | "critical" | string;
  code: string;
  message: string;
};

export type SystemCapacity = {
  memory: {
    total_bytes: number | null;
    available_bytes: number | null;
    used_bytes: number | null;
    used_percent: number | null;
    process_rss_bytes: number | null;
  };
  disk: {
    path: string;
    total_bytes: number | null;
    used_bytes: number | null;
    free_bytes: number | null;
    used_percent: number | null;
  };
  paths: Record<string, { path: string; bytes: number }>;
  chroma: {
    total_bytes: number;
    profiles: Array<{ id: string; path: string; bytes: number }>;
  };
  alerts: CapacityAlert[];
  thresholds?: Record<string, number>;
};

export type AdminStats = {
  total_users: number;
  active_users: number;
  active_access_tokens: number;
  active_refresh_tokens: number;
  total_usage_events: number;
  total_billed_requests?: number;
  capacity?: SystemCapacity;
};

export async function fetchAdminStats(): Promise<AdminStats> {
  const res = await adminFetch(`${BASE}/admin/api/stats`);
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export type TokenRecord = {
  token_type: "access" | "refresh";
  status: "active" | "expired" | "revoked";
  jti?: string;
  id?: string;
  user_id: string;
  email: string | null;
  expires_at: string;
  revoked_at: string | null;
  created_at: string;
  label?: string | null;
};

export type UserTokensResponse = {
  access_total: number;
  refresh_total: number;
  access_tokens: TokenRecord[];
  refresh_tokens: TokenRecord[];
};

export async function fetchUserTokens(userId: string): Promise<UserTokensResponse> {
  const res = await adminFetch(`${BASE}/admin/api/users/${encodeURIComponent(userId)}/tokens`);
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export type IssuedAccessToken = {
  jti: string;
  access: string;
  token_type: string;
  expires_at: string;
  expires_in: number;
  user_id: string;
  label?: string | null;
};

export async function issueUserAccessToken(
  userId: string,
  body: { expires_in_minutes: number; label?: string },
): Promise<IssuedAccessToken> {
  const res = await adminFetch(`${BASE}/admin/api/users/${encodeURIComponent(userId)}/tokens`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function revokeAccessToken(jti: string): Promise<void> {
  const res = await adminFetch(`${BASE}/admin/api/access-tokens/${encodeURIComponent(jti)}`, {
    method: "DELETE",
  });
  if (!res.ok) throw new Error(await parseError(res));
}

export async function revokeRefreshToken(tokenId: string): Promise<void> {
  const res = await adminFetch(`${BASE}/admin/api/refresh-tokens/${encodeURIComponent(tokenId)}`, {
    method: "DELETE",
  });
  if (!res.ok) throw new Error(await parseError(res));
}

export async function revokeAllUserTokens(userId: string): Promise<void> {
  const res = await adminFetch(`${BASE}/admin/api/users/${encodeURIComponent(userId)}/tokens/revoke-all`, {
    method: "POST",
  });
  if (!res.ok) throw new Error(await parseError(res));
}

export type MediaBucket = "pdf" | "png" | "doc";

export type IngestFileInfo = {
  name: string;
  size_bytes: number;
  modified_at?: number;
  pending_ingest?: boolean;
  purged?: boolean;
};

export type IngestPendingFile = {
  resource_type: string;
  category: string;
  filename: string;
  media_format: string;
  document_id: string;
};

export type IngestCategory = {
  category: string;
  label: string;
  conference: string | null;
  year: number | null;
  ingested: boolean;
  admin_locked: boolean;
  directly_locked: boolean;
  lock_inherited?: boolean;
  locked: boolean;
  pdf_count: number;
  png_count: number;
  doc_count: number;
  pdf_files: IngestFileInfo[];
  png_files: IngestFileInfo[];
  doc_files: IngestFileInfo[];
};

export type IngestResourceType = {
  resource_type: string;
  builtin: boolean;
  on_disk: boolean;
  ingested: boolean;
  admin_locked: boolean;
  locked: boolean;
  categories: IngestCategory[];
};

export type IngestLayout = {
  root: string | null;
  pending_ingest_count: number;
  pending_files?: IngestPendingFile[];
  resource_types: IngestResourceType[];
};

export type IngestJobStatus = {
  id: string;
  status: "queued" | "running" | "completed" | "failed" | "lost";
  message: string;
  started_at?: number;
  finished_at?: number | null;
  profiles?: string[];
};

export async function fetchIngestLayout(): Promise<IngestLayout> {
  const res = await adminFetch(`${BASE}/admin/api/ingest/layout`);
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function createIngestResourceType(resourceType: string): Promise<{ resource_type: string }> {
  const res = await adminFetch(`${BASE}/admin/api/ingest/resource-types`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ resource_type: resourceType }),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function createIngestCategory(
  resourceType: string,
  category: string,
): Promise<{ resource_type: string; category: string }> {
  const res = await adminFetch(`${BASE}/admin/api/ingest/categories`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ resource_type: resourceType, category }),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function deleteIngestCategory(
  resourceType: string,
  category: string,
): Promise<Record<string, unknown>> {
  const res = await adminFetch(`${BASE}/admin/api/ingest/categories`, {
    method: "DELETE",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ resource_type: resourceType, category }),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function deleteIngestFile(
  resourceType: string,
  category: string,
  bucket: MediaBucket,
  filename: string,
): Promise<Record<string, unknown>> {
  const res = await adminFetch(`${BASE}/admin/api/ingest/files`, {
    method: "DELETE",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      resource_type: resourceType,
      category,
      bucket,
      filename,
    }),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function deleteIngestResourceType(resourceType: string): Promise<Record<string, unknown>> {
  const res = await adminFetch(`${BASE}/admin/api/ingest/resource-types`, {
    method: "DELETE",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ resource_type: resourceType }),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function setIngestCategoryLock(
  resourceType: string,
  category: string,
  locked: boolean,
): Promise<{ resource_type: string; category: string; admin_locked: boolean }> {
  const res = await adminFetch(`${BASE}/admin/api/ingest/categories/lock`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ resource_type: resourceType, category, locked }),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function setIngestResourceTypeLock(
  resourceType: string,
  locked: boolean,
): Promise<{ resource_type: string; admin_locked: boolean }> {
  const res = await adminFetch(`${BASE}/admin/api/ingest/resource-types/lock`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ resource_type: resourceType, locked }),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function uploadIngestFiles(
  resourceType: string,
  category: string,
  bucket: "pdf" | "png" | "doc",
  files: File[],
): Promise<{ saved: string[] }> {
  const form = new FormData();
  form.append("resource_type", resourceType);
  form.append("category", category);
  form.append("bucket", bucket);
  for (const f of files) form.append("files", f);
  const res = await adminFetch(`${BASE}/admin/api/ingest/upload`, { method: "POST", body: form });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function runIngestJob(embeddingProfile = "all"): Promise<IngestJobStatus> {
  const res = await adminFetch(`${BASE}/admin/api/ingest/run`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ embedding_profile: embeddingProfile }),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function fetchActiveIngestJob(): Promise<IngestJobStatus | null> {
  const res = await adminFetch(`${BASE}/admin/api/ingest/active-job`);
  if (!res.ok) throw new Error(await parseError(res));
  const data = (await res.json()) as { job: IngestJobStatus | null };
  return data.job ?? null;
}

export type PurgeOrphansResult = {
  message: string;
  tracker_purged_documents: number;
  catalog_documents_removed: number;
  removed_chunks: number;
  removed_resource_types: string[];
  orphan_catalog_documents: number;
};

export async function purgeOrphanedIndex(): Promise<PurgeOrphansResult> {
  const res = await adminFetch(`${BASE}/admin/api/ingest/purge-orphans`, { method: "POST" });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function fetchIngestJob(jobId: string): Promise<IngestJobStatus> {
  const res = await adminFetch(`${BASE}/admin/api/ingest/jobs/${encodeURIComponent(jobId)}`);
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

/** Hot-reload Chroma/catalog clients without restarting the API process. */
export async function reloadCorpusRuntime(): Promise<{
  status: string;
  reloaded: boolean;
  message: string;
}> {
  const res = await adminFetch(`${BASE}/admin/api/ingest/reload-runtime`, { method: "POST" });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}
