/**
 * API service layer for communicating with the Agentic AI backend.
 * Uses per-user JWT Bearer tokens (refresh on 401).
 */

import { authFetch, apiBase } from "../auth/apiAuth";
import { getStoredUser } from "../auth/session";

const API_BASE = apiBase();

if (typeof window !== "undefined") {
  console.info("[API] effective API_BASE:", API_BASE, "| host:", window.location.host);
}

/** @deprecated Always combined; kept for persisted chat message typing. */
export type QueryMode = "combined";

/** Fixed query path (catalog SQL + corpus retrieval). */
export const AGENTIC_SEARCH_MODE: QueryMode = "combined";

export type ApiUserProfile = {
  displayName?: string;
  email?: string;
};

let apiUserProfile: ApiUserProfile | null = null;

export function setUserProfileForApi(profile: ApiUserProfile | null): void {
  const name = profile?.displayName?.trim();
  const email = profile?.email?.trim();
  apiUserProfile = name || email ? { displayName: name, email } : null;
}

/** HTTP header values must be ISO-8859-1; encode UTF-8 text per RFC 5987. */
function encodeHttpHeaderValue(value: string): string {
  const trimmed = value.trim();
  if (!trimmed) return "";
  if (/^[\u0000-\u00ff]*$/.test(trimmed)) {
    return trimmed;
  }
  return `UTF-8''${encodeURIComponent(trimmed)}`;
}

function profileHeaders(): Record<string, string> {
  const h: Record<string, string> = {};
  const name = apiUserProfile?.displayName?.trim();
  const email = apiUserProfile?.email?.trim();
  if (name) h["X-User-Display-Name"] = encodeHttpHeaderValue(name);
  if (email) h["X-User-Email"] = encodeHttpHeaderValue(email);
  return h;
}

/** Current user id from JWT session (required when API auth is enabled). */
export function currentUserId(): string {
  const u = getStoredUser();
  if (!u?.id) {
    throw new Error("Not signed in.");
  }
  return u.id;
}

function userQuery(): string {
  return `user_id=${encodeURIComponent(currentUserId())}`;
}

export interface QueryRequest {
  question: string;
  /** @deprecated Ignored by API; always combined. */
  mode?: QueryMode;
  /** Model stack id (preferred), e.g. anthropic:sonnet or openai:gpt-4o */
  stack_id?: string;
  /** Legacy chat model id */
  model?: string;
  embedding_profile?: string;
  /** UI locale: en | ko | zh — answers should match this language */
  locale?: string;
}

export interface ModelStackInfo {
  id: string;
  label: string;
  group: string;
  provider: string;
  chat_model: string;
  embedding_profile: string;
  embedding_model: string;
  chroma_subdir: string;
  description: string;
  max_tokens: number;
  default?: boolean;
}

export interface ModelStackGroup {
  id: string;
  label: string;
  stacks: ModelStackInfo[];
}

export interface EmbeddingProfileInfo {
  id: string;
  label: string;
  embedding_model: string;
  chroma_subdir: string;
  index_ready: boolean;
}

export interface LlmModelsResponse {
  stacks: ModelStackInfo[];
  groups: ModelStackGroup[];
  default_stack_id: string;
  embedding_profiles: EmbeddingProfileInfo[];
  models?: Array<{ id: string; label: string; description?: string }>;
  default_model?: string;
}

/** Fallback when /models is unavailable (matches model_registry.py). */
export const FALLBACK_STACKS: ModelStackInfo[] = [
  {
    id: "anthropic:sonnet",
    label: "Claude Sonnet 4.6",
    group: "Anthropic",
    provider: "anthropic",
    chat_model: "claude-sonnet-4-6",
    embedding_profile: "huggingface",
    embedding_model: "all-MiniLM-L6-v2",
    chroma_subdir: "anthropic",
    description: "Best balance of speed, cost, and intelligence",
    max_tokens: 64000,
    default: true,
  },
  {
    id: "anthropic:sonnet-5",
    label: "Claude Sonnet 5",
    group: "Anthropic",
    provider: "anthropic",
    chat_model: "claude-sonnet-5",
    embedding_profile: "huggingface",
    embedding_model: "all-MiniLM-L6-v2",
    chroma_subdir: "anthropic",
    description: "Latest Sonnet — adaptive thinking, best for coding and agents",
    max_tokens: 128000,
  },
  {
    id: "anthropic:opus",
    label: "Claude Opus 4.8",
    group: "Anthropic",
    provider: "anthropic",
    chat_model: "claude-opus-4-8",
    embedding_profile: "huggingface",
    embedding_model: "all-MiniLM-L6-v2",
    chroma_subdir: "anthropic",
    description: "Most capable for complex reasoning",
    max_tokens: 32000,
  },
  {
    id: "anthropic:haiku",
    label: "Claude Haiku 4.5",
    group: "Anthropic",
    provider: "anthropic",
    chat_model: "claude-haiku-4-5-20251001",
    embedding_profile: "huggingface",
    embedding_model: "all-MiniLM-L6-v2",
    chroma_subdir: "anthropic",
    description: "Fast and affordable",
    max_tokens: 64000,
  },
  {
    id: "openai:gpt-4o",
    label: "GPT-4o",
    group: "OpenAI",
    provider: "openai",
    chat_model: "gpt-4o",
    embedding_profile: "openai-small",
    embedding_model: "text-embedding-3-small",
    chroma_subdir: "openai/text-embedding-3-small",
    description: "OpenAI flagship multimodal model",
    max_tokens: 16384,
  },
  {
    id: "openai:gpt-4o-mini",
    label: "GPT-4o mini",
    group: "OpenAI",
    provider: "openai",
    chat_model: "gpt-4o-mini",
    embedding_profile: "openai-small",
    embedding_model: "text-embedding-3-small",
    chroma_subdir: "openai/text-embedding-3-small",
    description: "Faster, lower-cost OpenAI model",
    max_tokens: 16384,
  },
  {
    id: "openai:o3-mini",
    label: "o3-mini",
    group: "OpenAI",
    provider: "openai",
    chat_model: "o3-mini",
    embedding_profile: "openai-small",
    embedding_model: "text-embedding-3-small",
    chroma_subdir: "openai/text-embedding-3-small",
    description: "Reasoning-focused OpenAI model",
    max_tokens: 100000,
  },
  {
    id: "openai:gpt-5.5",
    label: "GPT-5.5",
    group: "OpenAI",
    provider: "openai",
    chat_model: "gpt-5.5",
    embedding_profile: "openai-small",
    embedding_model: "text-embedding-3-small",
    chroma_subdir: "openai/text-embedding-3-small",
    description: "Frontier model for complex work, coding, and reasoning",
    max_tokens: 128000,
  },
  {
    id: "openai:codex",
    label: "Codex",
    group: "OpenAI",
    provider: "openai",
    chat_model: "gpt-5.3-codex",
    embedding_profile: "openai-small",
    embedding_model: "text-embedding-3-small",
    chroma_subdir: "openai/text-embedding-3-small",
    description: "Agentic coding model optimized for Codex-style tasks",
    max_tokens: 128000,
  },
];

const STACK_STORAGE_KEY = "predsciquery.selectedStack";

export function defaultStackId(stacks: ModelStackInfo[]): string {
  const saved =
    typeof window !== "undefined" ? localStorage.getItem(STACK_STORAGE_KEY) || "" : "";
  if (saved && stacks.some((s) => s.id === saved)) return saved;
  return stacks.find((s) => s.default)?.id ?? stacks[0]?.id ?? FALLBACK_STACKS[0].id;
}

export function stackGroupsFromStacks(stacks: ModelStackInfo[]): ModelStackGroup[] {
  const byGroup = new Map<string, ModelStackInfo[]>();
  for (const s of stacks) {
    const list = byGroup.get(s.group) ?? [];
    list.push(s);
    byGroup.set(s.group, list);
  }
  return Array.from(byGroup.entries()).map(([label, groupStacks]) => ({
    id: label.toLowerCase(),
    label,
    stacks: groupStacks,
  }));
}

/** @deprecated use ModelStackInfo */
export type LlmModelInfo = ModelStackInfo;

/** @deprecated use FALLBACK_STACKS */
export const FALLBACK_LLM_MODELS = FALLBACK_STACKS;

export function defaultLlmModelId(stacks: ModelStackInfo[]): string {
  return defaultStackId(stacks);
}

export interface TokenUsageInfo {
  input_tokens: number;
  output_tokens: number;
  total_tokens: number;
  query_tokens: number;
  answer_tokens: number;
  llm_calls: number;
}

export interface QueryResponse {
  answer: string;
  mode: string;
  question: string;
  model?: string;
  stack_id?: string;
  embedding_profile?: string;
  messages?: Array<{ role: string; content: string }>;
  plan?: Array<{ step: string; status: string }>;
  current_plan?: string;
  token_usage?: TokenUsageInfo;
  user_message_id?: string;
  assistant_message_id?: string;
}

export interface QueryStreamHandlers {
  onPlan?: (data: { plan?: Array<{ step: string; status: string }>; current_plan?: string }) => void;
  onFinal?: (data: QueryResponse) => void;
  onError?: (error: string) => void;
}

export interface ChatRoomSummary {
  id: string;
  topic: string;
  created_at: string;
  updated_at: string;
  message_count: number;
}

export interface ChatRoomMessage {
  id: string;
  role: "user" | "assistant" | "error";
  content: string;
  mode?: string;
  timestamp: string;
  model?: string;
  stack_id?: string;
  token_usage?: TokenUsageInfo;
}

export interface ChatRoomDetail extends ChatRoomSummary {
  messages: ChatRoomMessage[];
}

export interface DeleteChatRoomResponse {
  status: string;
  room_id: string;
}

export interface DeleteChatRoomMessagesResponse {
  status: string;
  room_id: string;
  removed: number;
  message_count: number;
}

export interface HealthResponse {
  status: string;
  sql_connected: boolean;
  documents_loaded: boolean;
}

export async function fetchLlmModels(): Promise<LlmModelsResponse> {
  const res = await authFetch(`${API_BASE}/models`);
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || `Server error: ${res.status}`);
  }
  return res.json();
}

export async function fetchUsageDashboard(
  range: string,
): Promise<import("../components/UsageDashboard").UsageDashboardData> {
  const res = await authFetch(`${API_BASE}/auth/usage/dashboard?range=${encodeURIComponent(range)}`);
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || `Server error: ${res.status}`);
  }
  return res.json();
}

export async function queryAgent(req: QueryRequest): Promise<QueryResponse> {
  const res = await authFetch(`${API_BASE}/query?${userQuery()}`, {
    method: "POST",
    headers: { "Content-Type": "application/json", ...profileHeaders() },
    body: JSON.stringify(req),
  });

  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || `Server error: ${res.status}`);
  }

  return res.json();
}

export async function listChatRooms(): Promise<ChatRoomSummary[]> {
  const res = await authFetch(`${API_BASE}/chat-rooms?${userQuery()}`);
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || `Server error: ${res.status}`);
  }
  return res.json();
}

export async function createChatRoom(topic: string): Promise<ChatRoomSummary> {
  const res = await authFetch(`${API_BASE}/chat-rooms?${userQuery()}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ topic }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || `Server error: ${res.status}`);
  }
  return res.json();
}

export async function getChatRoom(roomId: string): Promise<ChatRoomDetail> {
  const res = await authFetch(
    `${API_BASE}/chat-rooms/${encodeURIComponent(roomId)}?${userQuery()}`,
  );
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || `Server error: ${res.status}`);
  }
  return res.json();
}

export async function queryChatRoom(roomId: string, req: QueryRequest): Promise<QueryResponse> {
  const res = await authFetch(
    `${API_BASE}/chat-rooms/${encodeURIComponent(roomId)}/messages?${userQuery()}`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json", ...profileHeaders() },
      body: JSON.stringify(req),
    },
  );
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || `Server error: ${res.status}`);
  }
  return res.json();
}

export async function streamChatRoomQuery(
  roomId: string,
  req: QueryRequest,
  handlers: QueryStreamHandlers,
  files?: File[],
): Promise<void> {
  const url = `${API_BASE}/chat-rooms/${encodeURIComponent(roomId)}/messages/stream?${userQuery()}`;
  let res: Response;
  if (files && files.length > 0) {
    const fd = new FormData();
    fd.append("question", req.question);
    if (req.mode) {
      fd.append("mode", req.mode);
    }
    if (req.stack_id) {
      fd.append("stack_id", req.stack_id);
    }
    if (req.model) {
      fd.append("model", req.model);
    }
    if (req.embedding_profile) {
      fd.append("embedding_profile", req.embedding_profile);
    }
    if (req.locale) {
      fd.append("locale", req.locale);
    }
    for (const f of files) {
      fd.append("files", f);
    }
    res = await authFetch(url, { method: "POST", headers: profileHeaders(), body: fd, cache: "no-store" });
  } else {
    res = await authFetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json", ...profileHeaders() },
      body: JSON.stringify(req),
      cache: "no-store",
    });
  }
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || `Server error: ${res.status}`);
  }
  if (!res.body) {
    throw new Error("Empty streaming response.");
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  const processBlock = (block: string) => {
    const trimmed = block.trim();
    if (!trimmed) return;
    const lines = trimmed.split(/\r?\n/);
    let event = "message";
    const dataLines: string[] = [];
    for (const line of lines) {
      if (line.startsWith("event:")) {
        event = line.slice(6).trim();
      } else if (line.startsWith("data:")) {
        dataLines.push(line.slice(5).trim());
      }
    }
    if (dataLines.length === 0) return;
    let payload: Record<string, unknown> = {};
    try {
      payload = JSON.parse(dataLines.join("\n"));
    } catch {
      return;
    }

    if (event === "plan") {
      handlers.onPlan?.(payload as Parameters<NonNullable<QueryStreamHandlers["onPlan"]>>[0]);
    } else if (event === "final") {
      handlers.onFinal?.(payload as unknown as QueryResponse);
    } else if (event === "error") {
      handlers.onError?.(String(payload?.detail || "Streaming error."));
    }
  };

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const normalized = buffer.replace(/\r\n/g, "\n");
    const chunks = normalized.split("\n\n");
    buffer = chunks.pop() || "";
    for (const chunk of chunks) {
      processBlock(chunk);
    }
  }
  if (buffer.trim()) {
    processBlock(buffer.replace(/\r\n/g, "\n"));
  }
}

export async function deleteChatRoom(roomId: string): Promise<DeleteChatRoomResponse> {
  const res = await authFetch(
    `${API_BASE}/chat-rooms/${encodeURIComponent(roomId)}?${userQuery()}`,
    { method: "DELETE" },
  );
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || `Server error: ${res.status}`);
  }
  return res.json();
}

export async function deleteChatRoomMessages(
  roomId: string,
  messageIds: string[],
): Promise<DeleteChatRoomMessagesResponse> {
  const res = await authFetch(
    `${API_BASE}/chat-rooms/${encodeURIComponent(roomId)}/messages?${userQuery()}`,
    {
      method: "DELETE",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message_ids: messageIds }),
    },
  );
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || `Server error: ${res.status}`);
  }
  return res.json();
}

export async function downloadChatRoomExport(
  roomId: string,
  format: "json" | "txt" | "pdf" | "html",
): Promise<void> {
  const url = `${API_BASE}/chat-rooms/${encodeURIComponent(roomId)}/export?format=${format}&${userQuery()}`;
  const res = await authFetch(url);
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || `Server error: ${res.status}`);
  }
  const blob = await res.blob();
  const cd = res.headers.get("Content-Disposition") || "";
  const m = /filename\*?=(?:UTF-8'')?["']?([^"';]+)/i.exec(cd);
  const filename = m?.[1]?.trim() || `chat-export.${format}`;
  const objectUrl = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = objectUrl;
  a.download = filename;
  a.rel = "noopener";
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(objectUrl);
}

export async function checkHealth(): Promise<HealthResponse> {
  const res = await fetch(`${API_BASE}/health`);

  if (!res.ok) {
    throw new Error(`Health check failed: ${res.status}`);
  }

  return res.json();
}

export interface CatalogCategoryCount {
  category: string;
  count: number;
}

export interface CatalogResourceTypeSummary {
  total: number;
  categories: CatalogCategoryCount[];
}

export interface CatalogResourcesResponse {
  resource_types: Record<string, CatalogResourceTypeSummary>;
}

export async function fetchCatalogResources(): Promise<CatalogResourcesResponse> {
  const res = await authFetch(`${API_BASE}/catalog/resources`);

  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || `Server error: ${res.status}`);
  }

  return res.json();
}
