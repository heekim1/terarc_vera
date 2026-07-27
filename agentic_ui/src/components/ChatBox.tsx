import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { useTranslation } from "react-i18next";
import { getAppLocale, translatePlanStep } from "../i18n";
import {
  AGENTIC_SEARCH_MODE,
  createChatRoom,
  deleteChatRoom,
  deleteChatRoomMessages,
  downloadChatRoomExport,
  fetchCatalogResources,
  defaultStackId,
  FALLBACK_STACKS,
  fetchLlmModels,
  getChatRoom,
  listChatRooms,
  stackGroupsFromStacks,
  type CatalogCategoryCount,
  type CatalogResourcesResponse,
  type ModelStackGroup,
  type ModelStackInfo,
  setUserProfileForApi,
  streamChatRoomQuery,
  type ChatRoomSummary,
} from "../services/api";
import { useApiAuth } from "../auth/ApiAuthContext";
import ChatMessage from "./ChatMessage";
import type { Message } from "./ChatMessage";

const MAX_ATTACH_BYTES = 50 * 1024 * 1024;
const MAX_ATTACH_FILES = 10;
const ATTACH_ACCEPT =
  ".pdf,.doc,.docx,.txt,.md,.csv,.tsv,.json,.xml,.yaml,.yml,.html,.htm,.rtf,.log";
const STACK_STORAGE_KEY = "predsciquery.selectedStack";
const CHAT_BUBBLE_WIDTH_KEY = "predsciquery.chatBubbleMaxWidth";
const DEFAULT_CHAT_BUBBLE_MAX_WIDTH = 75;
const MIN_CHAT_BUBBLE_MAX_WIDTH = 55;
const MAX_CHAT_BUBBLE_MAX_WIDTH = 95;

function readChatBubbleMaxWidth(): number {
  if (typeof window === "undefined") return DEFAULT_CHAT_BUBBLE_MAX_WIDTH;
  const raw = localStorage.getItem(CHAT_BUBBLE_WIDTH_KEY);
  const parsed = raw ? Number(raw) : DEFAULT_CHAT_BUBBLE_MAX_WIDTH;
  if (!Number.isFinite(parsed)) return DEFAULT_CHAT_BUBBLE_MAX_WIDTH;
  return Math.min(MAX_CHAT_BUBBLE_MAX_WIDTH, Math.max(MIN_CHAT_BUBBLE_MAX_WIDTH, parsed));
}

type PendingAttachment = { id: string; file: File };

type ServerMessage = {
  id: string;
  role: string;
  content: string;
  mode?: string;
  timestamp: string;
  model?: string;
  stack_id?: string;
  token_usage?: import("../services/api").TokenUsageInfo;
};

function resolveModelLabel(
  stacks: ModelStackInfo[],
  stackId?: string,
  model?: string,
): string | undefined {
  if (stackId) {
    const hit = stacks.find((s) => s.id === stackId);
    if (hit) return hit.label;
  }
  return model;
}

type ChatTurn = {
  id: string;
  user: Message;
  assistant?: Message;
};

function groupMessagesIntoTurns(messages: Message[]): ChatTurn[] {
  const turns: ChatTurn[] = [];
  let i = 0;
  while (i < messages.length) {
    const msg = messages[i];
    if (msg.role === "user") {
      const next = messages[i + 1];
      const assistant =
        next && (next.role === "assistant" || next.role === "error") ? next : undefined;
      turns.push({ id: msg.id, user: msg, assistant });
      i += assistant ? 2 : 1;
      continue;
    }
    turns.push({ id: msg.id, user: msg });
    i += 1;
  }
  return turns;
}

function messageIdsForTurns(turns: ChatTurn[], turnIds: Set<string>): string[] {
  const ids: string[] = [];
  for (const turn of turns) {
    if (!turnIds.has(turn.id)) continue;
    ids.push(turn.user.id);
    if (turn.assistant) ids.push(turn.assistant.id);
  }
  return ids;
}

type CategorySortKey = "count" | "name";
type CategorySortDir = "asc" | "desc";

type RoomMenuPosition = {
  top: number;
  left: number;
  width: number;
  openAbove: boolean;
  isActive: boolean;
};

function computeRoomMenuPosition(anchor: DOMRect, panelHeight: number): RoomMenuPosition {
  const margin = 8;
  const gap = 4;
  const width = 148;
  let openAbove = false;
  let top = anchor.bottom + gap;
  let left = anchor.right - width;

  if (top + panelHeight > window.innerHeight - margin) {
    openAbove = true;
    top = anchor.top - panelHeight - gap;
  }

  left = Math.max(margin, Math.min(left, window.innerWidth - width - margin));
  top = Math.max(margin, top);
  return { top, left, width, openAbove, isActive: false };
}

function sortCategories(
  rows: CatalogCategoryCount[],
  key: CategorySortKey,
  dir: CategorySortDir,
): CatalogCategoryCount[] {
  const mul = dir === "asc" ? 1 : -1;
  return [...rows].sort((a, b) => {
    if (key === "count") {
      const diff = a.count - b.count;
      if (diff !== 0) return diff * mul;
      return a.category.localeCompare(b.category, undefined, { sensitivity: "base" }) * mul;
    }
    const nameDiff = a.category.localeCompare(b.category, undefined, { sensitivity: "base" });
    if (nameDiff !== 0) return nameDiff * mul;
    return (a.count - b.count) * mul;
  });
}

export default function ChatBox() {
  const { t } = useTranslation();
  const { user } = useApiAuth();
  const userId = user?.id ?? "";

  const [rooms, setRooms] = useState<ChatRoomSummary[]>([]);
  const [activeRoomId, setActiveRoomId] = useState<string>("");
  const [messages, setMessages] = useState<Message[]>([]);

  const [roomsLoading, setRoomsLoading] = useState(true);
  const [roomLoading, setRoomLoading] = useState(false);
  const [creatingRoom, setCreatingRoom] = useState(false);
  const [loading, setLoading] = useState(false);

  const [topicDraft, setTopicDraft] = useState("");
  const [input, setInput] = useState("");
  const [error, setError] = useState("");
  const [roomMenuId, setRoomMenuId] = useState<string | null>(null);
  const [roomExportOpen, setRoomExportOpen] = useState(false);
  const [roomMenuPos, setRoomMenuPos] = useState<RoomMenuPosition | null>(null);
  const [loadingPlanText, setLoadingPlanText] = useState(() => t("chat.defaultPlan"));
  const [loadingElapsedSec, setLoadingElapsedSec] = useState(0);
  const [selectMode, setSelectMode] = useState(false);
  const [selectedTurnIds, setSelectedTurnIds] = useState<Set<string>>(() => new Set());
  const [removingMessages, setRemovingMessages] = useState(false);
  const [resourcesOpen, setResourcesOpen] = useState(false);
  const [viewMenuOpen, setViewMenuOpen] = useState(false);
  const [resourcesHoverTip, setResourcesHoverTip] = useState<{
    text: string;
    top: number;
    left: number;
  } | null>(null);

  const messagesEndRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLTextAreaElement>(null);
  const roomMenuAnchorRef = useRef<HTMLDivElement>(null);
  const roomMenuPanelRef = useRef<HTMLDivElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const resourcesWrapRef = useRef<HTMLDivElement>(null);
  const viewMenuWrapRef = useRef<HTMLDivElement>(null);

  const [pendingFiles, setPendingFiles] = useState<PendingAttachment[]>([]);
  const [dragOverInput, setDragOverInput] = useState(false);
  const [resourceCounts, setResourceCounts] = useState<CatalogResourcesResponse | null>(null);
  const [modelStacks, setModelStacks] = useState<ModelStackInfo[]>([]);
  const [modelGroups, setModelGroups] = useState<ModelStackGroup[]>(() =>
    stackGroupsFromStacks(FALLBACK_STACKS),
  );
  const [selectedStackId, setSelectedStackId] = useState(() => defaultStackId(FALLBACK_STACKS));
  const [bubbleMaxWidth, setBubbleMaxWidth] = useState(() => readChatBubbleMaxWidth());
  const stackOptions = modelStacks.length > 0 ? modelStacks : FALLBACK_STACKS;
  const pickerGroups =
    modelGroups.length > 0 ? modelGroups : stackGroupsFromStacks(FALLBACK_STACKS);
  const selectedStack =
    stackOptions.find((s) => s.id === selectedStackId) ?? stackOptions[0];
  const activeRoom = rooms.find((r) => r.id === activeRoomId) || null;
  const chatTurns = useMemo(() => groupMessagesIntoTurns(messages), [messages]);
  const selectedTurnCount = selectedTurnIds.size;

  const handleBubbleMaxWidthChange = (value: number) => {
    const next = Math.min(MAX_CHAT_BUBBLE_MAX_WIDTH, Math.max(MIN_CHAT_BUBBLE_MAX_WIDTH, value));
    setBubbleMaxWidth(next);
    localStorage.setItem(CHAT_BUBBLE_WIDTH_KEY, String(next));
  };

  const BUILTIN_RESOURCE_TYPES = ["Flyer", "Poster", "Publication"] as const;

  /** Only ACL-accessible types from /catalog/resources (denied types are omitted by the API). */
  const resourceTypeOrder = useMemo(() => {
    const counts = resourceCounts?.resource_types ?? {};
    const present = new Set(Object.keys(counts));
    const builtins = BUILTIN_RESOURCE_TYPES.filter((rt) => present.has(rt));
    const custom = Object.keys(counts)
      .filter((rt) => !(BUILTIN_RESOURCE_TYPES as readonly string[]).includes(rt))
      .sort((a, b) => a.localeCompare(b));
    return [...builtins, ...custom];
  }, [resourceCounts]);

  const loadingPlanDisplay =
    loading && loadingPlanText.trim().toLowerCase() === "completed"
      ? t("chat.finishingUp")
      : translatePlanStep(loadingPlanText);

  const showResourcesHoverTip = (el: HTMLElement, text: string) => {
    const rect = el.getBoundingClientRect();
    setResourcesHoverTip({
      text,
      top: Math.max(8, rect.top - 8),
      left: Math.min(window.innerWidth - 12, rect.right),
    });
  };

  const hideResourcesHoverTip = () => setResourcesHoverTip(null);

  useEffect(() => {
    setSelectMode(false);
    setSelectedTurnIds(new Set());
  }, [activeRoomId]);

  useEffect(() => {
    if (!loading) {
      setLoadingElapsedSec(0);
      return;
    }
    setLoadingElapsedSec(0);
    const id = window.setInterval(() => {
      setLoadingElapsedSec((s) => s + 1);
    }, 1000);
    return () => window.clearInterval(id);
  }, [loading]);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, loading]);

  useEffect(() => {
    if (inputRef.current) {
      inputRef.current.style.height = "auto";
      inputRef.current.style.height = `${Math.min(inputRef.current.scrollHeight, 120)}px`;
    }
  }, [input]);

  useEffect(() => {
    if (!userId) return;
    void loadRooms();
  }, [userId]);

  useEffect(() => {
    if (!userId) {
      setResourceCounts(null);
      return;
    }
    void fetchCatalogResources()
      .then(setResourceCounts)
      .catch(() => setResourceCounts(null));
  }, [userId]);

  useEffect(() => {
    if (!userId) return;
    void fetchLlmModels()
      .then((data) => {
        const stacks = data.stacks?.length ? data.stacks : FALLBACK_STACKS;
        setModelStacks(stacks);
        setModelGroups(
          data.groups?.length ? data.groups : stackGroupsFromStacks(stacks),
        );
        setSelectedStackId(defaultStackId(stacks));
      })
      .catch(() => {
        setModelStacks([]);
        setModelGroups(stackGroupsFromStacks(FALLBACK_STACKS));
      });
  }, [userId]);

  useEffect(() => {
    if (modelStacks.length === 0) return;
    const stacks = modelStacks;
    setMessages((prev) => {
      let changed = false;
      const next = prev.map((m) => {
        if (m.role !== "assistant") return m;
        const modelLabel = resolveModelLabel(stacks, m.stackId, m.model);
        if (modelLabel === m.modelLabel) return m;
        changed = true;
        return { ...m, modelLabel };
      });
      return changed ? next : prev;
    });
  }, [modelStacks]);

  useEffect(() => {
    if (selectedStackId) {
      localStorage.setItem(STACK_STORAGE_KEY, selectedStackId);
    }
  }, [selectedStackId]);

  useEffect(() => {
    if (!user) {
      setUserProfileForApi(null);
      return;
    }
    const displayName = (user.display_name || "").trim();
    const email = (user.email || "").trim();
    setUserProfileForApi(
      displayName || email ? { displayName: displayName || undefined, email: email || undefined } : null,
    );
  }, [user]);

  useEffect(() => {
    if (!userId) return;
    if (!activeRoomId) return;
    localStorage.setItem(`predsciquery.activeRoom.${userId}`, activeRoomId);
  }, [activeRoomId, userId]);

  const updateRoomMenuPosition = useCallback(() => {
    const anchor = roomMenuAnchorRef.current;
    if (!anchor || !roomMenuId) return;
    const panelHeight = roomMenuPanelRef.current?.offsetHeight ?? (roomExportOpen ? 196 : 96);
    const rect = anchor.getBoundingClientRect();
    setRoomMenuPos({
      ...computeRoomMenuPosition(rect, panelHeight),
      isActive: roomMenuId === activeRoomId,
    });
  }, [roomExportOpen, roomMenuId, activeRoomId]);

  useLayoutEffect(() => {
    if (!roomMenuId) {
      setRoomMenuPos(null);
      return;
    }
    updateRoomMenuPosition();
  }, [roomMenuId, roomExportOpen, updateRoomMenuPosition]);

  useEffect(() => {
    if (!roomMenuId) return;
    const onReposition = () => updateRoomMenuPosition();
    window.addEventListener("resize", onReposition);
    window.addEventListener("scroll", onReposition, true);
    return () => {
      window.removeEventListener("resize", onReposition);
      window.removeEventListener("scroll", onReposition, true);
    };
  }, [roomMenuId, roomExportOpen, updateRoomMenuPosition]);

  useEffect(() => {
    if (!roomMenuId) return;
    const onDocMouseDown = (event: MouseEvent) => {
      const target = event.target as Node | null;
      if (roomMenuAnchorRef.current?.contains(target)) return;
      if (roomMenuPanelRef.current?.contains(target)) return;
      setRoomMenuId(null);
      setRoomExportOpen(false);
    };
    document.addEventListener("mousedown", onDocMouseDown);
    return () => {
      document.removeEventListener("mousedown", onDocMouseDown);
    };
  }, [roomMenuId]);

  useEffect(() => {
    if (!roomMenuId) setRoomExportOpen(false);
  }, [roomMenuId]);

  useEffect(() => {
    if (!resourcesOpen) setResourcesHoverTip(null);
  }, [resourcesOpen]);

  useEffect(() => {
    if (viewMenuOpen) setResourcesHoverTip(null);
  }, [viewMenuOpen]);

  useEffect(() => {
    if (!resourcesOpen && !viewMenuOpen) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        setResourcesOpen(false);
        setViewMenuOpen(false);
      }
    };
    const onDocMouseDown = (event: MouseEvent) => {
      const target = event.target as Node | null;
      if (resourcesOpen && !resourcesWrapRef.current?.contains(target)) {
        setResourcesOpen(false);
      }
      if (viewMenuOpen && !viewMenuWrapRef.current?.contains(target)) {
        setViewMenuOpen(false);
      }
    };
    document.addEventListener("keydown", onKeyDown);
    document.addEventListener("mousedown", onDocMouseDown);
    return () => {
      document.removeEventListener("keydown", onKeyDown);
      document.removeEventListener("mousedown", onDocMouseDown);
    };
  }, [resourcesOpen, viewMenuOpen]);

  const toUiMessages = (raw: ServerMessage[]): Message[] =>
    raw.map((m) => ({
      id: m.id,
      role: m.role === "user" || m.role === "assistant" ? m.role : "error",
      content: m.content,
      mode: m.mode,
      timestamp: new Date(m.timestamp),
      model: m.model,
      stackId: m.stack_id,
      modelLabel: resolveModelLabel(stackOptions, m.stack_id, m.model),
      tokenUsage: m.token_usage,
    }));

  const loadRoom = async (roomId: string, opts?: { silent?: boolean }) => {
    if (!userId) return;
    if (!opts?.silent) setRoomLoading(true);
    setError("");
    try {
      const room = await getChatRoom(roomId);
      setActiveRoomId(room.id);
      setMessages(toUiMessages(room.messages as ServerMessage[]));
      setRooms((prev) => {
        const summary = {
          id: room.id,
          topic: room.topic,
          created_at: room.created_at,
          updated_at: room.updated_at,
          message_count: room.message_count,
        };
        const filtered = prev.filter((r) => r.id !== room.id);
        return [summary, ...filtered].sort((a, b) => b.updated_at.localeCompare(a.updated_at));
      });
    } catch (err) {
      setError(err instanceof Error ? err.message : t("chat.errorLoadHistory"));
    } finally {
      if (!opts?.silent) setRoomLoading(false);
    }
  };

  const enterSelectMode = async () => {
    if (!activeRoomId || loading || removingMessages) return;
    if (!selectMode) {
      await loadRoom(activeRoomId, { silent: true });
      setSelectedTurnIds(new Set());
      setSelectMode(true);
      return;
    }
    setSelectedTurnIds(new Set());
    setSelectMode(false);
  };

  const loadRooms = async () => {
    if (!userId) return;
    setRoomsLoading(true);
    setError("");
    try {
      const data = await listChatRooms();
      setRooms(data);
      if (data.length === 0) {
        setActiveRoomId("");
        setMessages([]);
      } else {
        const savedActive = localStorage.getItem(`predsciquery.activeRoom.${userId}`) || "";
        const preferred = savedActive || activeRoomId;
        const target = preferred && data.some((r) => r.id === preferred) ? preferred : data[0].id;
        await loadRoom(target);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : t("chat.errorLoadTopics"));
    } finally {
      setRoomsLoading(false);
    }
  };

  const addPendingFiles = (fileList: FileList | File[] | null) => {
    if (!fileList?.length) return;
    const arr = Array.from(fileList);
    setPendingFiles((prev) => {
      const next = [...prev];
      const errs: string[] = [];
      for (const file of arr) {
        if (next.length >= MAX_ATTACH_FILES) {
          errs.push(t("chat.maxFiles", { count: MAX_ATTACH_FILES }));
          break;
        }
        if (file.size > MAX_ATTACH_BYTES) {
          errs.push(t("chat.fileTooLarge", { name: file.name }));
          continue;
        }
        next.push({ id: crypto.randomUUID(), file });
      }
      if (errs.length) {
        queueMicrotask(() => setError(errs.join(" ")));
      }
      return next;
    });
  };

  const removePendingFile = (id: string) => {
    setPendingFiles((prev) => prev.filter((p) => p.id !== id));
  };

  const toggleTurnSelection = (turnId: string) => {
    setSelectedTurnIds((prev) => {
      const next = new Set(prev);
      if (next.has(turnId)) next.delete(turnId);
      else next.add(turnId);
      return next;
    });
  };

  const toggleSelectAllTurns = () => {
    setSelectedTurnIds((prev) => {
      if (prev.size === chatTurns.length) return new Set();
      return new Set(chatTurns.map((t: ChatTurn) => t.id));
    });
  };

  const handleRemoveSelectedTurns = async () => {
    if (!activeRoomId || selectedTurnCount === 0 || removingMessages || loading) return;
    const messageIds = messageIdsForTurns(chatTurns, selectedTurnIds);
    const label =
      selectedTurnCount === 1
        ? t("chat.confirmRemoveTurn")
        : t("chat.confirmRemoveTurns", { count: selectedTurnCount });
    if (!window.confirm(label)) return;

    setRemovingMessages(true);
    setError("");
    try {
      const result = await deleteChatRoomMessages(activeRoomId, messageIds);
      const drop = new Set(messageIds);
      setMessages((prev) => prev.filter((m) => !drop.has(m.id)));
      setRooms((prev) =>
        prev.map((r) =>
          r.id === activeRoomId ? { ...r, message_count: result.message_count } : r,
        ),
      );
      setSelectedTurnIds(new Set());
      setSelectMode(false);
    } catch (err) {
      setError(err instanceof Error ? err.message : t("chat.errorRemoveMessages"));
    } finally {
      setRemovingMessages(false);
    }
  };

  const handleCreateRoom = async () => {
    const topic = topicDraft.trim();
    if (!topic || creatingRoom || !userId) return;
    setCreatingRoom(true);
    setError("");
    try {
      const created = await createChatRoom(topic);
      setTopicDraft("");
      setRooms((prev) => [created, ...prev.filter((r) => r.id !== created.id)]);
      setActiveRoomId(created.id);
      setMessages([]);
    } catch (err) {
      setError(err instanceof Error ? err.message : t("chat.errorCreateRoom"));
    } finally {
      setCreatingRoom(false);
    }
  };

  const handleSend = async () => {
    const trimmed = input.trim();
    const filesToSend = pendingFiles.map((p) => p.file);
    if ((!trimmed && filesToSend.length === 0) || loading || !activeRoomId || !userId) return;

    const names = filesToSend.map((f) => f.name);
    const attachedNote = t("chat.attachedPrefix", { names: names.join(", ") });
    const userContent =
      trimmed && names.length
        ? `${trimmed}\n\n${attachedNote}`
        : trimmed
          ? trimmed
          : attachedNote;

    const userMsg: Message = {
      id: crypto.randomUUID(),
      role: "user",
      content: userContent,
      mode: AGENTIC_SEARCH_MODE,
      timestamp: new Date(),
    };
    const pendingUserMsgId = userMsg.id;
    setMessages((prev) => [...prev, userMsg]);
    setInput("");
    setPendingFiles([]);
    setLoading(true);
    setLoadingPlanText(t("chat.defaultPlan"));
    setError("");

    try {
      await streamChatRoomQuery(
        activeRoomId,
        {
          question: trimmed,
          mode: AGENTIC_SEARCH_MODE,
          stack_id: selectedStackId,
          locale: getAppLocale(),
        },
        {
          onPlan: (data) => {
            if (data?.current_plan) {
              setLoadingPlanText(data.current_plan);
            }
          },
          onFinal: (res) => {
            const aiMsg: Message = {
              id: res.assistant_message_id ?? crypto.randomUUID(),
              role: "assistant",
              content: res.answer,
              mode: AGENTIC_SEARCH_MODE,
              plan: res.plan,
              currentPlan: res.current_plan,
              timestamp: new Date(),
              model: res.model,
              stackId: res.stack_id,
              modelLabel: resolveModelLabel(stackOptions, res.stack_id, res.model),
              tokenUsage: res.token_usage,
            };
            setMessages((prev) => {
              const synced = res.user_message_id
                ? prev.map((m) =>
                    m.id === pendingUserMsgId ? { ...m, id: res.user_message_id! } : m,
                  )
                : prev;
              return [...synced, aiMsg];
            });
            setRooms((prev) =>
              prev
                .map((r) =>
                  r.id === activeRoomId
                    ? { ...r, message_count: r.message_count + 2, updated_at: new Date().toISOString() }
                    : r
                )
                .sort((a, b) => b.updated_at.localeCompare(a.updated_at))
            );
          },
          onError: (msg) => {
            const text = msg || t("chat.errorStream");
            setError(text);
            setMessages((prev) => [
              ...prev,
              {
                id: crypto.randomUUID(),
                role: "error",
                content: text,
                timestamp: new Date(),
              },
            ]);
          },
        },
        filesToSend.length > 0 ? filesToSend : undefined,
      );
    } catch (err) {
      const text = err instanceof Error ? err.message : t("chat.errorGeneric");
      setError(text);
      setMessages((prev) => [
        ...prev,
        {
          id: crypto.randomUUID(),
          role: "error",
          content: text,
          timestamp: new Date(),
        },
      ]);
    } finally {
      setLoading(false);
      inputRef.current?.focus();
    }
  };

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      void handleSend();
    }
  };

  const handleExport = (format: "pdf" | "txt" | "html", roomId: string) => {
    if (!userId) return;
    setRoomMenuId(null);
    setRoomExportOpen(false);
    void downloadChatRoomExport(roomId, format).catch((err) => {
      setError(err instanceof Error ? err.message : t("chat.errorExport"));
    });
  };

  const handleRemoveRoom = async (roomId: string) => {
    const room = rooms.find((r) => r.id === roomId);
    if (!room || !userId) return;
    const ok = window.confirm(t("chat.confirmRemoveTopic", { topic: room.topic }));
    if (!ok) return;
    setRoomMenuId(null);
    setRoomExportOpen(false);
    setError("");
    try {
      await deleteChatRoom(roomId);
      const nextRooms = rooms.filter((r) => r.id !== roomId);
      setRooms(nextRooms);
      if (roomId === activeRoomId) {
        setMessages([]);
        if (nextRooms.length > 0) {
          const next = nextRooms[0].id;
          setActiveRoomId(next);
          await loadRoom(next);
        } else {
          setActiveRoomId("");
          localStorage.removeItem(`predsciquery.activeRoom.${userId}`);
        }
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : t("chat.errorRemoveRoom"));
    }
  };

  const toggleRoomMenu = (roomId: string) => {
    setRoomMenuId((current) => {
      if (current === roomId) {
        setRoomExportOpen(false);
        return null;
      }
      setRoomExportOpen(false);
      return roomId;
    });
  };

  return (
    <div style={styles.container}>
      <aside style={styles.sidebar}>
        <div ref={resourcesWrapRef} style={styles.resourcesTriggerWrap}>
          <button
            type="button"
            className="ib-resources-trigger"
            onClick={() => {
              setResourcesOpen((v) => !v);
              setViewMenuOpen(false);
            }}
            aria-expanded={resourcesOpen}
            aria-haspopup="dialog"
          >
            <span className="ib-resources-trigger__left">
              <span className="ib-resources-trigger__icon" aria-hidden>
                <svg width="14" height="14" viewBox="0 0 24 24" fill="none">
                  <path
                    d="M4 7h16M4 12h16M4 17h16"
                    stroke="currentColor"
                    strokeWidth="2"
                    strokeLinecap="round"
                  />
                </svg>
              </span>
              <span className="ib-resources-trigger__label">{t("chat.resources")}</span>
            </span>
            <span className="ib-resources-trigger__chevron" aria-hidden>
              {resourcesOpen ? "▴" : "▾"}
            </span>
          </button>
          {resourcesOpen && (
            <div
              className="ib-resources-panel"
              role="dialog"
              aria-label={t("chat.allAvailableResources")}
            >
              <div className="ib-resources-panel__title">{t("chat.allAvailableResources")}</div>
              {resourceTypeOrder.length === 0 ? (
                <div style={styles.emptyText}>
                  {resourceCounts == null ? t("common.emDash") : t("chat.noAccessibleResources")}
                </div>
              ) : (
                <div className="ib-resources-list">
                  {resourceTypeOrder.map((rt) => {
                    const summary = resourceCounts?.resource_types?.[rt];
                    const typeTotal = summary?.total ?? 0;
                    const categories = summary?.categories ?? [];
                    const items = sortCategories(categories, "name", "asc");
                    const typeExample = t("chat.listResourcesExampleType", { type: rt });
                    const typeTooltip = t("chat.listResourcesHoverTip", { example: typeExample });
                    return (
                      <section key={rt} className="ib-resources-section">
                        <h3
                          className="ib-resources-section__title"
                          aria-label={`${rt}, ${typeTotal} ${typeTotal === 1 ? t("chat.doc") : t("chat.docs")}. ${typeTooltip}`}
                          onMouseEnter={(e) => showResourcesHoverTip(e.currentTarget, typeTooltip)}
                          onMouseLeave={hideResourcesHoverTip}
                          onFocus={(e) => showResourcesHoverTip(e.currentTarget, typeTooltip)}
                          onBlur={hideResourcesHoverTip}
                        >
                          <span className="ib-resources-section__name">{rt}</span>
                          <span className="ib-resources-section__count">
                            {typeTotal} {typeTotal === 1 ? t("chat.doc") : t("chat.docs")}
                          </span>
                        </h3>
                        {items.length > 0 ? (
                          <ul className="ib-resources-section__items">
                            {items.map((row) => {
                              const catExample = t("chat.listResourcesExampleCategory", {
                                category: row.category,
                              });
                              const catTooltip = t("chat.listResourcesHoverTip", {
                                example: catExample,
                              });
                              return (
                                <li
                                  key={row.category}
                                  aria-label={`${row.category}, ${row.count} ${row.count === 1 ? t("chat.doc") : t("chat.docs")}. ${catTooltip}`}
                                  onMouseEnter={(e) =>
                                    showResourcesHoverTip(e.currentTarget, catTooltip)
                                  }
                                  onMouseLeave={hideResourcesHoverTip}
                                  onFocus={(e) =>
                                    showResourcesHoverTip(e.currentTarget, catTooltip)
                                  }
                                  onBlur={hideResourcesHoverTip}
                                >
                                  <span className="ib-resources-section__name">{row.category}</span>
                                  <span className="ib-resources-section__count">{row.count}</span>
                                </li>
                              );
                            })}
                          </ul>
                        ) : (
                          <p className="ib-resources-section__empty">{t("chat.noDocuments")}</p>
                        )}
                      </section>
                    );
                  })}
                </div>
              )}
            </div>
          )}
        </div>

        <div className="ib-topics-header">{t("chat.topics")}</div>
        <div className="ib-topics-create">
          <input
            value={topicDraft}
            onChange={(e) => setTopicDraft(e.target.value)}
            placeholder={t("chat.createTopicPlaceholder")}
            className="ib-topics-create__input"
            disabled={creatingRoom}
            onKeyDown={(e) => {
              if (e.key === "Enter") {
                e.preventDefault();
                void handleCreateRoom();
              }
            }}
          />
          <button
            type="button"
            className="ib-topics-create__btn"
            onClick={() => void handleCreateRoom()}
            disabled={!topicDraft.trim() || creatingRoom}
            title={t("chat.createRoom")}
            aria-label={t("chat.createRoom")}
          >
            +
          </button>
        </div>

        <div className="ib-topics-list">
          {roomsLoading && <div style={styles.emptyText}>{t("chat.loadingTopics")}</div>}
          {!roomsLoading && rooms.length === 0 && (
            <div style={styles.emptyText}>{t("chat.noTopics")}</div>
          )}
          {!roomsLoading &&
            rooms.map((room) => {
              const isActive = room.id === activeRoomId;
              const isMenuOpen = roomMenuId === room.id;
              const tabClass = ["chat-room-tab", isActive && "chat-room-tab--active"]
                .filter(Boolean)
                .join(" ");
              return (
                <div
                  key={room.id}
                  ref={isMenuOpen ? roomMenuAnchorRef : undefined}
                  className={tabClass}
                  onClick={() => void loadRoom(room.id)}
                  role="button"
                  tabIndex={0}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" || e.key === " ") {
                      e.preventDefault();
                      void loadRoom(room.id);
                    }
                  }}
                >
                  <div className="chat-room-tab__label">
                    <div className="chat-room-tab__topic">{room.topic}</div>
                    <div className="chat-room-tab__meta">
                      {t("chat.messageCount", { count: room.message_count })}
                    </div>
                  </div>
                  <button
                    type="button"
                    className={["chat-room-tab__menu", isMenuOpen && "chat-room-tab__menu--open"]
                      .filter(Boolean)
                      .join(" ")}
                    onClick={(e) => {
                      e.stopPropagation();
                      toggleRoomMenu(room.id);
                    }}
                    title={t("chat.actionsFor", { topic: room.topic })}
                    aria-label={t("chat.actionsFor", { topic: room.topic })}
                    aria-expanded={isMenuOpen}
                    aria-haspopup="menu"
                  >
                    ⋮
                  </button>
                </div>
              );
            })}
        </div>
      </aside>

      {roomMenuId &&
        roomMenuPos &&
        createPortal(
          <div
            ref={roomMenuPanelRef}
            style={{
              ...styles.roomMenuPanel,
              top: roomMenuPos.top,
              left: roomMenuPos.left,
              minWidth: roomMenuPos.width,
            }}
            role="menu"
          >
            <button
              type="button"
              style={styles.menuItem}
              role="menuitem"
              onClick={() => setRoomExportOpen((v) => !v)}
            >
              <span>{t("chat.export")}</span>
              <span style={styles.menuChevron}>{roomExportOpen ? "▾" : "▸"}</span>
            </button>
            {roomExportOpen && (
              <>
                <button
                  type="button"
                  style={styles.subMenuItem}
                  role="menuitem"
                  onClick={() => handleExport("pdf", roomMenuId)}
                >
                  {t("chat.exportPdf")}
                </button>
                <button
                  type="button"
                  style={styles.subMenuItem}
                  role="menuitem"
                  onClick={() => handleExport("txt", roomMenuId)}
                >
                  {t("chat.exportTxt")}
                </button>
                <button
                  type="button"
                  style={styles.subMenuItem}
                  role="menuitem"
                  onClick={() => handleExport("html", roomMenuId)}
                >
                  {t("chat.exportHtml")}
                </button>
              </>
            )}
            <div style={styles.menuDivider} />
            <button
              type="button"
              style={{ ...styles.menuItem, ...styles.menuDanger }}
              role="menuitem"
              onClick={() => void handleRemoveRoom(roomMenuId)}
            >
              {t("chat.remove")}
            </button>
          </div>,
          document.body,
        )}

      {resourcesHoverTip &&
        createPortal(
          <div
            className="ib-resources-hover-tip"
            role="tooltip"
            style={{ top: resourcesHoverTip.top, left: resourcesHoverTip.left }}
          >
            {resourcesHoverTip.text}
          </div>,
          document.body,
        )}

      <main style={styles.chatPane}>
        {activeRoom && (
          <>
            <div className="ib-chat-header">
              <div className="ib-chat-header__titles">
                <h2 className="ib-chat-header__title">{activeRoom.topic}</h2>
              </div>
              {!roomLoading && (
                <div ref={viewMenuWrapRef} style={styles.viewMenuWrap}>
                  <button
                    type="button"
                    className={`ib-view-menu-btn${viewMenuOpen ? " ib-view-menu-btn--open" : ""}`}
                    onClick={() => {
                      setViewMenuOpen((v) => !v);
                      setResourcesOpen(false);
                      hideResourcesHoverTip();
                    }}
                    onMouseEnter={(e) => {
                      if (!viewMenuOpen) {
                        showResourcesHoverTip(e.currentTarget, t("chat.viewMenu"));
                      }
                    }}
                    onMouseLeave={hideResourcesHoverTip}
                    aria-expanded={viewMenuOpen}
                    aria-haspopup="menu"
                    aria-label={t("chat.viewMenu")}
                  >
                    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" aria-hidden>
                      <path
                        d="M12.22 2h-.44a2 2 0 0 0-2 2v.18a2 2 0 0 1-1 1.73l-.43.25a2 2 0 0 1-2 0l-.15-.08a2 2 0 0 0-2.73.73l-.22.38a2 2 0 0 0 .73 2.73l.15.1a2 2 0 0 1 1 1.72v.51a2 2 0 0 1-1 1.74l-.15.09a2 2 0 0 0-.73 2.73l.22.38a2 2 0 0 0 2.73.73l.15-.08a2 2 0 0 1 2 0l.43.25a2 2 0 0 1 1 1.73V20a2 2 0 0 0 2 2h.44a2 2 0 0 0 2-2v-.18a2 2 0 0 1 1-1.73l.43-.25a2 2 0 0 1 2 0l.15.08a2 2 0 0 0 2.73-.73l.22-.39a2 2 0 0 0-.73-2.73l-.15-.08a2 2 0 0 1-1-1.74v-.5a2 2 0 0 1 1-1.74l.15-.09a2 2 0 0 0 .73-2.73l-.22-.38a2 2 0 0 0-2.73-.73l-.15.08a2 2 0 0 1-2 0l-.43-.25a2 2 0 0 1-1-1.73V4a2 2 0 0 0-2-2z"
                        stroke="currentColor"
                        strokeWidth="1.7"
                        strokeLinejoin="round"
                      />
                      <circle cx="12" cy="12" r="3" stroke="currentColor" strokeWidth="1.7" />
                    </svg>
                  </button>
                  {viewMenuOpen && (
                    <div className="ib-view-menu-panel" role="menu">
                      {messages.length > 0 && (
                        <button
                          type="button"
                          style={styles.viewMenuItem}
                          role="menuitem"
                          disabled={loading || removingMessages}
                          onClick={() => {
                            void enterSelectMode();
                            setViewMenuOpen(false);
                          }}
                        >
                          <span>{t("chat.selectQA")}</span>
                          <span
                            style={{
                              ...styles.viewMenuBadge,
                              ...(selectMode ? styles.viewMenuBadgeOn : {}),
                            }}
                          >
                            {selectMode ? t("chat.badgeOn") : t("chat.badgeOff")}
                          </span>
                        </button>
                      )}
                      {messages.length > 0 && <div style={styles.viewMenuDivider} />}
                      <label style={styles.viewMenuWidth} title={t("chat.replyWidth")}>
                        <span style={styles.viewMenuWidthHeader}>
                          <span>{t("chat.replyWidth")}</span>
                          <span style={styles.widthControlValue}>{bubbleMaxWidth}%</span>
                        </span>
                        <input
                          type="range"
                          min={MIN_CHAT_BUBBLE_MAX_WIDTH}
                          max={MAX_CHAT_BUBBLE_MAX_WIDTH}
                          step={5}
                          value={bubbleMaxWidth}
                          onChange={(e) => handleBubbleMaxWidthChange(Number(e.target.value))}
                          aria-label={t("chat.replyWidth")}
                          style={{ width: "100%" }}
                        />
                      </label>
                    </div>
                  )}
                </div>
              )}
            </div>
            {selectMode && !roomLoading && messages.length > 0 && (
              <div className="ib-qa-bar">
                <button
                  type="button"
                  style={styles.toolbarBtn}
                  onClick={() => void enterSelectMode()}
                  disabled={loading || removingMessages}
                >
                  {t("chat.cancelSelect")}
                </button>
                <button
                  type="button"
                  style={styles.toolbarBtn}
                  onClick={toggleSelectAllTurns}
                  disabled={loading || removingMessages || chatTurns.length === 0}
                >
                  {selectedTurnCount === chatTurns.length && chatTurns.length > 0
                    ? t("chat.clearAll")
                    : t("chat.selectAll")}
                </button>
                <button
                  type="button"
                  style={{ ...styles.toolbarBtn, ...styles.toolbarBtnDanger }}
                  onClick={() => void handleRemoveSelectedTurns()}
                  disabled={loading || removingMessages || selectedTurnCount === 0}
                >
                  {removingMessages
                    ? t("chat.removing")
                    : t("chat.removeSelected", { count: selectedTurnCount })}
                </button>
              </div>
            )}
          </>
        )}

        <div style={styles.messages}>
          {error && <div style={styles.errorBanner}>{error}</div>}
          {!userId && <div style={styles.emptyState}>{t("chat.resolvingSession")}</div>}
          {userId && !activeRoom && (
            <div style={styles.emptyState}>{t("chat.createTopicHint")}</div>
          )}
          {activeRoom && roomLoading && (
            <div style={styles.emptyState}>{t("chat.loadingHistory")}</div>
          )}
          {activeRoom && !roomLoading && messages.length === 0 && (
            <div style={styles.emptyState}>{t("chat.noMessages")}</div>
          )}
          {selectMode
            ? chatTurns.map((turn: ChatTurn) => {
                const selected = selectedTurnIds.has(turn.id);
                return (
                  <div
                    key={turn.id}
                    style={{
                      ...styles.turnRow,
                      ...(selected ? styles.turnRowSelected : {}),
                    }}
                    onClick={() => toggleTurnSelection(turn.id)}
                    role="button"
                    tabIndex={0}
                    onKeyDown={(e) => {
                      if (e.key === "Enter" || e.key === " ") {
                        e.preventDefault();
                        toggleTurnSelection(turn.id);
                      }
                    }}
                  >
                    <label style={styles.turnCheckboxWrap} onClick={(e) => e.stopPropagation()}>
                      <input
                        type="checkbox"
                        checked={selected}
                        onChange={() => toggleTurnSelection(turn.id)}
                        aria-label={t("chat.selectQA")}
                      />
                    </label>
                    <div style={styles.turnMessages}>
                      <ChatMessage message={turn.user} bubbleMaxWidth={bubbleMaxWidth} />
                      {turn.assistant && (
                        <ChatMessage message={turn.assistant} bubbleMaxWidth={bubbleMaxWidth} />
                      )}
                    </div>
                  </div>
                );
              })
            : messages.map((msg) => (
                <ChatMessage key={msg.id} message={msg} bubbleMaxWidth={bubbleMaxWidth} />
              ))}

          {loading && (
            <div style={styles.typingRow}>
              <div style={styles.typingAvatar}>🤖</div>
              <div style={styles.typingBubble}>
                <span style={styles.loadingPlanLabel}>{t("chat.progress")}</span>
                <span style={styles.loadingPlanText}>{loadingPlanDisplay}</span>
                {loadingElapsedSec > 0 ? (
                  <span style={styles.loadingElapsed} aria-live="polite">
                    {" "}
                    · {loadingElapsedSec}s
                  </span>
                ) : null}
                <span className="psq-loading-pip" title={t("chat.stillProcessing")} />
              </div>
            </div>
          )}

          <div ref={messagesEndRef} />
        </div>

        <div style={styles.inputArea}>
          <input
            ref={fileInputRef}
            type="file"
            multiple
            accept={ATTACH_ACCEPT}
            style={{ display: "none" }}
            onChange={(e) => {
              addPendingFiles(e.target.files);
              e.target.value = "";
            }}
          />
          <div
            style={{
              ...styles.inputWrapper,
              ...(dragOverInput ? styles.inputWrapperDrag : {}),
            }}
            onDragEnter={(e) => {
              e.preventDefault();
              e.stopPropagation();
              if (!loading && activeRoom) setDragOverInput(true);
            }}
            onDragOver={(e) => {
              e.preventDefault();
              e.stopPropagation();
              if (!loading && activeRoom) setDragOverInput(true);
            }}
            onDragLeave={(e) => {
              e.preventDefault();
              e.stopPropagation();
              if (!e.currentTarget.contains(e.relatedTarget as Node)) {
                setDragOverInput(false);
              }
            }}
            onDrop={(e) => {
              e.preventDefault();
              e.stopPropagation();
              setDragOverInput(false);
              if (!loading && activeRoom) {
                addPendingFiles(e.dataTransfer.files);
              }
            }}
          >
            {pendingFiles.length > 0 && (
              <div style={styles.attachChipsRow}>
                {pendingFiles.map((p) => {
                  const isSheet = /\.(csv|tsv)$/i.test(p.file.name);
                  return (
                    <div key={p.id} style={styles.attachChip}>
                      <span style={isSheet ? styles.chipIconSheet : styles.chipIconDoc}>
                        {isSheet ? "▦" : "📄"}
                      </span>
                      <div style={styles.chipTextCol}>
                        <span style={styles.chipName} title={p.file.name}>
                          {p.file.name.length > 36 ? `${p.file.name.slice(0, 34)}…` : p.file.name}
                        </span>
                        <span style={styles.chipKind}>
                          {isSheet ? t("chat.spreadsheet") : t("chat.document")}
                        </span>
                      </div>
                      <button
                        type="button"
                        style={{
                          ...styles.chipRemove,
                          opacity: loading ? 0.35 : 1,
                          cursor: loading ? "not-allowed" : "pointer",
                        }}
                        onClick={(e) => {
                          e.preventDefault();
                          e.stopPropagation();
                          if (!loading) removePendingFile(p.id);
                        }}
                        title={t("chat.removeFile")}
                        aria-label={t("chat.removeFile")}
                        disabled={loading}
                      >
                        ×
                      </button>
                    </div>
                  );
                })}
              </div>
            )}
            <textarea
              ref={inputRef}
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={handleKeyDown}
              placeholder={
                activeRoom
                  ? t("chat.askPlaceholder", { topic: activeRoom.topic })
                  : t("chat.createFirst")
              }
              style={styles.textarea}
              rows={1}
              disabled={loading || !activeRoom}
            />
            <div style={styles.composerFooter}>
              <div style={styles.composerFooterLeft}>
                <button
                  type="button"
                  style={styles.attachTrigger}
                  disabled={loading || !activeRoom}
                  onClick={() => fileInputRef.current?.click()}
                  title={t("chat.attachFiles")}
                  aria-label={t("chat.attachFiles")}
                >
                  <svg width="16" height="16" viewBox="0 0 24 24" fill="none" aria-hidden>
                    <path
                      d="M12 5v14M5 12h14"
                      stroke="currentColor"
                      strokeWidth="2"
                      strokeLinecap="round"
                    />
                  </svg>
                </button>
                <label
                  style={styles.modelPickerWrap}
                  title={selectedStack?.description || t("chat.chooseStack")}
                  htmlFor="llm-model-select"
                >
                  <span style={styles.modelPickerLabel}>{selectedStack?.label ?? t("chat.model")}</span>
                  <select
                    id="llm-model-select"
                    value={selectedStackId}
                    onChange={(e) => setSelectedStackId(e.target.value)}
                    style={styles.modelPicker}
                    disabled={loading || !activeRoom}
                    aria-label={t("chat.model")}
                  >
                    {pickerGroups.map((group) => (
                      <optgroup key={group.id} label={group.label}>
                        {group.stacks.map((m) => (
                          <option key={m.id} value={m.id}>
                            {m.label}
                          </option>
                        ))}
                      </optgroup>
                    ))}
                  </select>
                  <span style={styles.modelChevron} aria-hidden>
                    <svg width="12" height="12" viewBox="0 0 24 24" fill="none">
                      <path
                        d="M6 9l6 6 6-6"
                        stroke="currentColor"
                        strokeWidth="2"
                        strokeLinecap="round"
                        strokeLinejoin="round"
                      />
                    </svg>
                  </span>
                </label>
              </div>
              <button
                type="button"
                className={
                  (!input.trim() && pendingFiles.length === 0) || loading || !activeRoom
                    ? "chat-send-btn chat-send-btn--disabled"
                    : "chat-send-btn chat-send-btn--active"
                }
                onClick={() => void handleSend()}
                disabled={
                  (!input.trim() && pendingFiles.length === 0) || loading || !activeRoom || !userId
                }
                aria-label={t("chat.sendAria")}
              >
                <svg width="18" height="18" viewBox="0 0 24 24" fill="none" aria-hidden>
                  <path
                    d="M12 19V5M5 12l7-7 7 7"
                    stroke="currentColor"
                    strokeWidth="2.25"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                  />
                </svg>
              </button>
            </div>
          </div>
          <p style={styles.hint}>{t("chat.composerHint")}</p>
        </div>

        <style>{`
          @keyframes blink {
            0%, 80%, 100% { opacity: 0.3; }
            40% { opacity: 1; }
          }
          #llm-model-select {
            background-image: none !important;
            vertical-align: middle;
          }
          #llm-model-select::-ms-expand {
            display: none;
          }
        `}</style>
      </main>
    </div>
  );
}

const styles: Record<string, React.CSSProperties> = {
  container: {
    display: "flex",
    height: "calc(100vh - 64px)",
    width: "100%",
    backgroundColor: "var(--ib-bg)",
    color: "var(--ib-text)",
  },
  sidebar: {
    width: "280px",
    borderRight: "1px solid var(--ib-border)",
    backgroundColor: "var(--ib-surface)",
    display: "flex",
    flexDirection: "column",
    padding: "1rem 0.85rem",
    boxSizing: "border-box",
    position: "relative",
    minHeight: 0,
  },
  resourcesTriggerWrap: {
    position: "relative",
    marginBottom: "0.85rem",
    padding: "0 0.25rem",
  },
  sidebarHeader: {
    fontWeight: 700,
    fontSize: "0.95rem",
    marginBottom: "0.75rem",
    color: "var(--ib-text)",
    padding: "0 0.25rem",
  },
  resourceGroup: {
    display: "flex",
    flexDirection: "column",
    marginBottom: "0.25rem",
  },
  resourceRowBtn: {
    display: "flex",
    alignItems: "center",
    gap: "0.4rem",
    width: "100%",
    fontSize: "0.78rem",
    padding: "0.32rem 0.45rem",
    borderRadius: "6px",
    backgroundColor: "var(--ib-surface-muted)",
    border: "1px solid var(--ib-border)",
    color: "var(--ib-text)",
    cursor: "pointer",
    textAlign: "left",
  },
  resourceRowBtnExpanded: {
    borderColor: "var(--ib-accent)",
    backgroundColor: "var(--ib-accent-soft)",
  },
  resourceExpandIcon: {
    width: "1rem",
    height: "1rem",
    flexShrink: 0,
    display: "inline-flex",
    alignItems: "center",
    justifyContent: "center",
    borderRadius: "4px",
    border: "1px solid var(--ib-border)",
    backgroundColor: "var(--ib-surface)",
    fontSize: "0.72rem",
    fontWeight: 700,
    lineHeight: 1,
    color: "var(--ib-text-secondary)",
  },
  resourceExpandIconOpen: {
    borderColor: "var(--ib-accent)",
    backgroundColor: "var(--ib-accent-soft)",
    color: "var(--ib-accent-strong)",
  },
  resourceLabelBlock: {
    flex: 1,
    minWidth: 0,
    display: "flex",
    flexDirection: "column",
    gap: "0.05rem",
  },
  resourceLabel: {
    overflow: "hidden",
    textOverflow: "ellipsis",
    whiteSpace: "nowrap",
    fontWeight: 600,
    color: "var(--ib-text)",
  },
  resourceSubHint: {
    fontSize: "0.64rem",
    color: "var(--ib-text-muted)",
    lineHeight: 1.2,
  },
  resourceCountWrap: {
    display: "flex",
    flexDirection: "column",
    alignItems: "flex-end",
    flexShrink: 0,
    gap: "0.02rem",
  },
  resourceCount: {
    fontWeight: 700,
    fontVariantNumeric: "tabular-nums",
    fontSize: "0.8rem",
    color: "var(--ib-text)",
  },
  resourceCountUnit: {
    fontSize: "0.58rem",
    color: "var(--ib-text-muted)",
    textTransform: "uppercase",
    letterSpacing: "0.03em",
  },
  categoryList: {
    marginTop: "0.12rem",
    marginLeft: "0.35rem",
    padding: "0.15rem 0 0.2rem 0.55rem",
    borderLeft: "2px solid var(--ib-accent)",
    display: "flex",
    flexDirection: "column",
    gap: "0.08rem",
  },
  categorySortBar: {
    display: "flex",
    gap: "0.25rem",
    marginBottom: "0.1rem",
  },
  categorySortBtn: {
    flex: 1,
    fontSize: "0.6rem",
    padding: "0.12rem 0.3rem",
    borderRadius: "4px",
    border: "1px solid var(--ib-border)",
    backgroundColor: "var(--ib-surface)",
    color: "var(--ib-text-secondary)",
    cursor: "pointer",
    fontWeight: 600,
    textTransform: "uppercase",
    letterSpacing: "0.02em",
  },
  categorySortBtnActive: {
    borderColor: "var(--ib-accent)",
    backgroundColor: "var(--ib-accent-soft)",
    color: "var(--ib-accent-strong)",
  },
  categoryRow: {
    display: "flex",
    justifyContent: "space-between",
    alignItems: "center",
    gap: "0.35rem",
    fontSize: "0.7rem",
    lineHeight: 1.25,
    color: "var(--ib-text-secondary)",
  },
  categoryLabel: {
    overflow: "hidden",
    textOverflow: "ellipsis",
    whiteSpace: "nowrap",
    minWidth: 0,
  },
  categoryCount: {
    fontWeight: 600,
    fontVariantNumeric: "tabular-nums",
    flexShrink: 0,
  },
  categoryEmpty: {
    fontSize: "0.68rem",
    color: "var(--ib-text-muted)",
    padding: "0.1rem 0 0.15rem 0.85rem",
  },
  createRow: {
    display: "flex",
    gap: "0.4rem",
    marginBottom: "0.75rem",
  },
  topicInput: {
    flex: 1,
    border: "1px solid var(--ib-border)",
    borderRadius: "10px",
    backgroundColor: "var(--ib-surface)",
    color: "var(--ib-text)",
    padding: "0.55rem 0.65rem",
    fontSize: "0.85rem",
    outline: "none",
  },
  createBtn: {
    width: "34px",
    border: "none",
    borderRadius: "10px",
    backgroundColor: "var(--ib-accent)",
    color: "#fff",
    cursor: "pointer",
    fontSize: "1.15rem",
    lineHeight: 1,
  },
  roomList: {
    display: "flex",
    flexDirection: "column",
    gap: "0.45rem",
    overflowY: "auto",
    paddingRight: "0.2rem",
  },
  roomMenuPanel: {
    position: "fixed",
    minWidth: "148px",
    border: "1px solid var(--ib-border)",
    borderRadius: "10px",
    backgroundColor: "var(--ib-surface)",
    boxShadow: "var(--ib-shadow)",
    padding: "6px",
    zIndex: 2000,
    display: "flex",
    flexDirection: "column",
    gap: "2px",
  },
  roomTopic: {
    fontSize: "0.86rem",
    fontWeight: 600,
    marginBottom: "0.2rem",
    overflow: "hidden",
    textOverflow: "ellipsis",
    whiteSpace: "nowrap",
    color: "var(--ib-text)",
  },
  roomMeta: {
    fontSize: "0.72rem",
    color: "var(--ib-text-muted)",
  },
  emptyText: {
    fontSize: "0.8rem",
    color: "var(--ib-text-muted)",
    padding: "0.35rem 0.3rem",
  },
  chatPane: {
    flex: 1,
    display: "flex",
    flexDirection: "column",
    maxWidth: "1100px",
    margin: "0 auto",
    width: "100%",
    padding: "0",
    boxSizing: "border-box",
    backgroundColor: "var(--ib-bg)",
    minWidth: 0,
  },
  chatToolbar: {
    display: "flex",
    flexWrap: "wrap" as const,
    alignItems: "center",
    gap: "0.45rem",
    padding: "0.65rem 0 0",
    position: "relative",
  },
  viewMenuWrap: {
    position: "relative",
    flexShrink: 0,
  },
  viewMenuItem: {
    all: "unset",
    boxSizing: "border-box",
    display: "flex",
    alignItems: "center",
    justifyContent: "space-between",
    gap: "0.75rem",
    width: "100%",
    padding: "8px 4px",
    borderRadius: "6px",
    fontSize: "0.84rem",
    fontWeight: 500,
    color: "var(--ib-text)",
    cursor: "pointer",
  },
  viewMenuBadge: {
    fontSize: "0.68rem",
    fontWeight: 700,
    padding: "2px 7px",
    borderRadius: "999px",
    backgroundColor: "var(--ib-surface-muted)",
    color: "var(--ib-text-muted)",
    border: "1px solid var(--ib-border)",
  },
  viewMenuBadgeOn: {
    backgroundColor: "var(--ib-accent-soft)",
    color: "var(--ib-accent-strong)",
    borderColor: "var(--ib-accent)",
  },
  viewMenuDivider: {
    height: "1px",
    margin: "8px 0",
    backgroundColor: "var(--ib-border)",
  },
  viewMenuWidth: {
    display: "flex",
    flexDirection: "column",
    gap: "0.45rem",
    fontSize: "0.82rem",
    color: "var(--ib-text)",
  },
  viewMenuWidthHeader: {
    display: "flex",
    alignItems: "center",
    justifyContent: "space-between",
    fontWeight: 600,
  },
  widthControlValue: {
    minWidth: "2.5rem",
    fontVariantNumeric: "tabular-nums",
    color: "var(--ib-text-secondary)",
    textAlign: "right",
  },
  toolbarBtn: {
    border: "1px solid var(--ib-border)",
    backgroundColor: "var(--ib-surface)",
    color: "var(--ib-text)",
    borderRadius: "8px",
    padding: "0.35rem 0.65rem",
    fontSize: "0.78rem",
    cursor: "pointer",
  },
  toolbarBtnActive: {
    borderColor: "var(--ib-accent)",
    backgroundColor: "var(--ib-accent-soft)",
  },
  toolbarBtnDanger: {
    borderColor: "oklch(80% 0.08 25)",
    color: "var(--ib-danger)",
    backgroundColor: "var(--ib-danger-soft)",
  },
  turnRow: {
    display: "flex",
    alignItems: "flex-start",
    gap: "0.55rem",
    margin: "0 0 0.35rem",
    padding: "0.35rem",
    borderRadius: "10px",
    border: "1px solid transparent",
    cursor: "pointer",
  },
  turnRowSelected: {
    borderColor: "var(--ib-accent)",
    backgroundColor: "var(--ib-accent-soft)",
  },
  turnCheckboxWrap: {
    flexShrink: 0,
    paddingTop: "0.85rem",
    cursor: "pointer",
  },
  turnMessages: {
    flex: 1,
    minWidth: 0,
  },
  menuItem: {
    border: "none",
    background: "transparent",
    color: "var(--ib-text)",
    display: "flex",
    alignItems: "center",
    justifyContent: "space-between",
    textAlign: "left",
    padding: "8px 10px",
    borderRadius: "8px",
    fontSize: "0.82rem",
    cursor: "pointer",
  },
  menuChevron: {
    color: "var(--ib-text-muted)",
    fontSize: "0.78rem",
    marginLeft: "0.6rem",
  },
  subMenuItem: {
    border: "none",
    background: "transparent",
    color: "var(--ib-text-secondary)",
    textAlign: "left",
    padding: "7px 10px 7px 22px",
    borderRadius: "8px",
    fontSize: "0.8rem",
    cursor: "pointer",
  },
  menuDivider: {
    height: "1px",
    margin: "4px 0",
    backgroundColor: "var(--ib-border)",
  },
  menuDanger: {
    color: "var(--ib-danger)",
  },
  messages: {
    flex: 1,
    overflowY: "auto",
    padding: "1rem 1rem 0.5rem",
  },
  errorBanner: {
    margin: "0.2rem 0 0.8rem",
    padding: "0.55rem 0.7rem",
    borderRadius: "10px",
    backgroundColor: "var(--ib-danger-soft)",
    border: "1px solid oklch(80% 0.08 25)",
    color: "var(--ib-danger)",
    fontSize: "0.82rem",
  },
  emptyState: {
    margin: "1rem 0",
    color: "var(--ib-text-muted)",
    fontSize: "0.9rem",
  },
  typingRow: {
    display: "flex",
    alignItems: "flex-end",
    gap: "0.5rem",
    padding: "0",
    marginBottom: "1rem",
  },
  typingAvatar: {
    width: "32px",
    height: "32px",
    borderRadius: "50%",
    backgroundColor: "var(--ib-accent)",
    display: "flex",
    alignItems: "center",
    justifyContent: "center",
    fontSize: "0.85rem",
    flexShrink: 0,
  },
  typingBubble: {
    display: "flex",
    gap: "4px",
    padding: "14px 18px",
    borderRadius: "16px",
    borderBottomLeftRadius: "4px",
    backgroundColor: "var(--ib-surface)",
    border: "1px solid var(--ib-border)",
    color: "var(--ib-text)",
    boxShadow: "0 1px 2px oklch(20% 0.02 264 / 0.06)",
  },
  dot: {
    display: "inline-block",
    width: "8px",
    height: "8px",
    borderRadius: "50%",
    backgroundColor: "var(--ib-text-muted)",
    animation: "blink 1.4s infinite both",
  },
  loadingPlanLabel: {
    fontSize: "0.78rem",
    color: "var(--ib-text-muted)",
  },
  loadingPlanText: {
    fontSize: "0.82rem",
    fontWeight: 600,
    color: "var(--ib-text)",
  },
  loadingElapsed: {
    fontSize: "0.78rem",
    fontWeight: 500,
    color: "var(--ib-text-muted)",
    fontVariantNumeric: "tabular-nums",
  },
  inputArea: {
    padding: "0.75rem 1rem 1rem",
    borderTop: "1px solid var(--ib-border)",
  },
  inputWrapper: {
    display: "flex",
    flexDirection: "column",
    gap: "0.45rem",
    backgroundColor: "var(--ib-surface)",
    border: "1px solid var(--ib-border)",
    borderRadius: "16px",
    padding: "0.5rem 0.5rem 0.5rem 0.65rem",
    transition: "border-color 0.15s ease, background-color 0.15s ease",
    boxShadow: "0 1px 2px oklch(20% 0.02 264 / 0.04)",
  },
  inputWrapperDrag: {
    borderColor: "var(--ib-accent)",
    backgroundColor: "var(--ib-accent-soft)",
  },
  attachChipsRow: {
    display: "flex",
    flexWrap: "wrap",
    gap: "0.45rem",
    padding: "0.15rem 0.35rem 0 0.25rem",
  },
  attachChip: {
    display: "flex",
    alignItems: "center",
    gap: "0.5rem",
    maxWidth: "280px",
    padding: "0.45rem 0.45rem 0.45rem 0.5rem",
    borderRadius: "12px",
    backgroundColor: "var(--ib-surface-muted)",
    border: "1px solid var(--ib-border)",
  },
  chipIconSheet: {
    width: "28px",
    height: "28px",
    borderRadius: "6px",
    backgroundColor: "oklch(92% 0.05 145)",
    display: "flex",
    alignItems: "center",
    justifyContent: "center",
    fontSize: "0.85rem",
    flexShrink: 0,
  },
  chipIconDoc: {
    width: "28px",
    height: "28px",
    borderRadius: "6px",
    backgroundColor: "var(--ib-accent-soft)",
    display: "flex",
    alignItems: "center",
    justifyContent: "center",
    fontSize: "0.75rem",
    flexShrink: 0,
  },
  chipTextCol: {
    display: "flex",
    flexDirection: "column",
    gap: "1px",
    minWidth: 0,
    flex: 1,
  },
  chipName: {
    fontSize: "0.78rem",
    fontWeight: 600,
    whiteSpace: "nowrap",
    overflow: "hidden",
    textOverflow: "ellipsis",
    color: "var(--ib-text)",
  },
  chipKind: {
    fontSize: "0.65rem",
    color: "var(--ib-text-muted)",
  },
  chipRemove: {
    flexShrink: 0,
    width: "30px",
    height: "30px",
    borderRadius: "8px",
    border: "1px solid var(--ib-border)",
    backgroundColor: "var(--ib-surface)",
    color: "var(--ib-text-secondary)",
    fontSize: "1.2rem",
    fontWeight: 300,
    lineHeight: 1,
    padding: 0,
    display: "flex",
    alignItems: "center",
    justifyContent: "center",
    alignSelf: "center",
  },
  composerFooter: {
    display: "flex",
    alignItems: "center",
    justifyContent: "space-between",
    gap: "0.5rem",
    paddingTop: "0.15rem",
    borderTop: "1px solid var(--ib-border)",
    marginTop: "0.1rem",
  },
  composerFooterLeft: {
    display: "flex",
    alignItems: "center",
    gap: "0.4rem",
    minWidth: 0,
    flex: 1,
    height: "32px",
  },
  attachTrigger: {
    flexShrink: 0,
    display: "flex",
    alignItems: "center",
    justifyContent: "center",
    width: "32px",
    height: "32px",
    padding: 0,
    borderRadius: "8px",
    border: "none",
    backgroundColor: "transparent",
    color: "var(--ib-text-secondary)",
    cursor: "pointer",
    boxSizing: "border-box",
  },
  modelPickerWrap: {
    position: "relative",
    display: "inline-flex",
    alignItems: "center",
    justifyContent: "flex-start",
    height: "32px",
    minWidth: "120px",
    maxWidth: "min(220px, 55vw)",
    padding: "0 1.65rem 0 0.65rem",
    borderRadius: "999px",
    border: "1px solid var(--ib-border)",
    backgroundColor: "var(--ib-surface-muted)",
    cursor: "pointer",
    boxSizing: "border-box",
    overflow: "hidden",
  },
  modelPickerLabel: {
    fontSize: "0.8rem",
    fontWeight: 500,
    color: "var(--ib-text)",
    whiteSpace: "nowrap",
    overflow: "hidden",
    textOverflow: "ellipsis",
    pointerEvents: "none",
    userSelect: "none",
    zIndex: 1,
  },
  modelPicker: {
    position: "absolute",
    inset: 0,
    width: "100%",
    height: "100%",
    appearance: "none",
    WebkitAppearance: "none",
    MozAppearance: "none",
    border: "none",
    outline: "none",
    backgroundColor: "transparent",
    backgroundImage: "none",
    color: "transparent",
    fontSize: "0.8rem",
    fontWeight: 500,
    fontFamily: "inherit",
    cursor: "pointer",
    padding: 0,
    margin: 0,
    opacity: 0,
    zIndex: 2,
  },
  modelChevron: {
    position: "absolute",
    right: "0.5rem",
    top: "50%",
    transform: "translateY(-50%)",
    display: "flex",
    alignItems: "center",
    justifyContent: "center",
    color: "var(--ib-text-muted)",
    pointerEvents: "none",
    zIndex: 1,
  },
  textarea: {
    width: "100%",
    boxSizing: "border-box",
    resize: "none",
    border: "none",
    outline: "none",
    backgroundColor: "transparent",
    color: "var(--ib-text)",
    fontSize: "0.95rem",
    fontFamily: "inherit",
    lineHeight: 1.5,
    maxHeight: "120px",
    padding: "0.15rem 0.25rem 0.35rem",
  },
  hint: {
    fontSize: "0.7rem",
    color: "var(--ib-text-muted)",
    textAlign: "center",
    margin: "0.5rem 0 0",
  },
  kbd: {
    display: "inline-block",
    padding: "1px 5px",
    border: "1px solid var(--ib-border)",
    borderRadius: "3px",
    fontSize: "0.65rem",
    fontFamily: "inherit",
    backgroundColor: "var(--ib-surface-muted)",
  },
};
