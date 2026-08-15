import { useCallback, useEffect, useRef, useState, type ReactNode } from "react";
import { useTranslation } from "react-i18next";
import {
  createIngestCategory,
  createIngestResourceType,
  deleteIngestCategory,
  deleteIngestFile,
  deleteIngestResourceType,
  fetchActiveIngestJob,
  fetchIngestJob,
  fetchIngestLayout,
  runIngestJob,
  purgeOrphanedIndex,
  reloadCorpusRuntime,
  setIngestCategoryLock,
  setIngestResourceTypeLock,
  uploadIngestFiles,
  type IngestJobStatus,
  type IngestLayout,
  type MediaBucket,
} from "./adminApi";
import { getAdminUser } from "./adminSession";

/** Signal API workers to drop stale Chroma clients — no process restart. */
async function hotReloadCorpusRuntime(): Promise<void> {
  try {
    await reloadCorpusRuntime();
  } catch {
    // Older backends may lack the route; chat middleware still refreshes on next query.
  }
}

function formatBytes(n: number): string {
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
  return `${(n / (1024 * 1024)).toFixed(1)} MB`;
}

function mediaAccept(bucket: MediaBucket): string {
  if (bucket === "pdf") return ".pdf,application/pdf";
  if (bucket === "doc") return ".docx,application/vnd.openxmlformats-officedocument.wordprocessingml.document";
  return "image/png,image/jpeg,image/webp";
}

function mediaFiles(category: IngestLayout["resource_types"][0]["categories"][0] | undefined, bucket: MediaBucket) {
  if (!category) return [];
  if (bucket === "pdf") return category.pdf_files;
  if (bucket === "doc") return category.doc_files ?? [];
  return category.png_files;
}

function isIngested(item: { ingested?: boolean } | undefined): boolean {
  return Boolean(item?.ingested);
}

function ingestFileStatusClass(f: { purged?: boolean; pending_ingest?: boolean }): string {
  if (f.purged) return " purged";
  if (f.pending_ingest) return " pending";
  return " ingested";
}

type TFn = ReturnType<typeof useTranslation>["t"];

function ingestFileStatusLabel(f: { purged?: boolean; pending_ingest?: boolean }, t: TFn): string {
  if (f.purged) return t("admin.filePurged");
  if (f.pending_ingest) return t("admin.filePending");
  return t("admin.fileIngested");
}

function isAdminLocked(item: { admin_locked?: boolean; locked?: boolean } | undefined): boolean {
  return Boolean(item?.admin_locked ?? item?.locked);
}

function isDirectlyLocked(item: { directly_locked?: boolean } | undefined): boolean {
  return Boolean(item?.directly_locked);
}

function IngestTip({
  tip,
  children,
  placement = "left",
  multiline = false,
}: {
  tip: string;
  children: ReactNode;
  placement?: "left" | "below";
  multiline?: boolean;
}) {
  const wrapClass = ["ingest-tip-wrap", placement === "below" ? "below" : "", multiline ? "multiline" : ""]
    .filter(Boolean)
    .join(" ");
  return (
    <span className={wrapClass}>
      {children}
      <span className="ingest-tip" role="tooltip">
        {tip}
      </span>
    </span>
  );
}

function LockIcon() {
  return (
    <svg width="16" height="16" viewBox="0 0 16 16" fill="none" aria-hidden="true">
      <rect x="3.5" y="7" width="9" height="6.5" rx="1.5" stroke="currentColor" strokeWidth="1.4" />
      <path
        d="M5.5 7V5a2.5 2.5 0 0 1 5 0v2"
        stroke="currentColor"
        strokeWidth="1.4"
        strokeLinecap="round"
      />
    </svg>
  );
}

function UnlockIcon() {
  return (
    <svg width="16" height="16" viewBox="0 0 16 16" fill="none" aria-hidden="true">
      <rect x="3.5" y="7" width="9" height="6.5" rx="1.5" stroke="currentColor" strokeWidth="1.4" />
      <path
        d="M5.5 7V5a2.5 2.5 0 0 1 5 0"
        stroke="currentColor"
        strokeWidth="1.4"
        strokeLinecap="round"
      />
    </svg>
  );
}

function DeleteIcon() {
  return (
    <svg width="16" height="16" viewBox="0 0 16 16" fill="none" aria-hidden="true">
      <path
        d="M3.5 4.5h9M6.5 4.5V3.5a1 1 0 0 1 1-1h1a1 1 0 0 1 1 1v1M12.5 4.5v8a1 1 0 0 1-1 1h-7a1 1 0 0 1-1-1v-8"
        stroke="currentColor"
        strokeWidth="1.4"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

function PlusIcon() {
  return (
    <svg width="16" height="16" viewBox="0 0 16 16" fill="none" aria-hidden="true">
      <path d="M8 3.5v9M3.5 8h9" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" />
    </svg>
  );
}

function UploadIcon() {
  return (
    <svg width="28" height="28" viewBox="0 0 28 28" fill="none" aria-hidden="true">
      <path
        d="M14 18V8M14 8l-3.5 3.5M14 8l3.5 3.5"
        stroke="currentColor"
        strokeWidth="1.6"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      <path
        d="M6 20h16"
        stroke="currentColor"
        strokeWidth="1.6"
        strokeLinecap="round"
      />
    </svg>
  );
}

function FileIcon() {
  return (
    <svg width="18" height="18" viewBox="0 0 18 18" fill="none" aria-hidden="true">
      <path
        d="M10.5 2H5.5a1.5 1.5 0 0 0-1.5 1.5v11a1.5 1.5 0 0 0 1.5 1.5h7a1.5 1.5 0 0 0 1.5-1.5V6.5L10.5 2Z"
        stroke="currentColor"
        strokeWidth="1.3"
        strokeLinejoin="round"
      />
      <path d="M10.5 2v4.5H15" stroke="currentColor" strokeWidth="1.3" strokeLinejoin="round" />
    </svg>
  );
}

function mediaBucketLabel(bucket: MediaBucket, t: TFn): string {
  if (bucket === "pdf") return t("admin.bucketPdf");
  if (bucket === "doc") return t("admin.bucketDoc");
  return t("admin.bucketPng");
}

export default function IngestingPanel() {
  const { t } = useTranslation();
  const canManageLayout = Boolean(getAdminUser()?.is_superuser);
  const [layout, setLayout] = useState<IngestLayout | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [success, setSuccess] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const [selectedType, setSelectedType] = useState("");
  const [selectedCategory, setSelectedCategory] = useState("");
  const [mediaBucket, setMediaBucket] = useState<MediaBucket>("pdf");
  const [newTypeName, setNewTypeName] = useState("");
  const [newCategoryName, setNewCategoryName] = useState("");
  const [uploading, setUploading] = useState(false);
  const [dragOver, setDragOver] = useState(false);
  const [ingestRunning, setIngestRunning] = useState(false);
  const [purgingOrphans, setPurgingOrphans] = useState(false);
  const [jobId, setJobId] = useState<string | null>(null);
  const [typeDeleteConfirm, setTypeDeleteConfirm] = useState<string | null>(null);
  const [categoryDeleteConfirm, setCategoryDeleteConfirm] = useState<string | null>(null);
  const [fileDeleteConfirm, setFileDeleteConfirm] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const loadLayout = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await fetchIngestLayout();
      setLayout(data);
      const types = data.resource_types ?? [];
      setSelectedType((prev) => {
        if (prev && types.some((t) => t.resource_type === prev)) return prev;
        return types[0]?.resource_type ?? "";
      });
    } catch (e) {
      setError(e instanceof Error ? e.message : t("admin.layoutLoadFailed"));
    } finally {
      setLoading(false);
    }
  }, [t]);

  useEffect(() => {
    void loadLayout();
  }, [loadLayout]);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const active = await fetchActiveIngestJob();
        if (cancelled || !active) return;
        if (active.status === "queued" || active.status === "running") {
          setIngestRunning(true);
          setJobId(active.id);
          setSuccess(active.message || t("admin.ingestRunning"));
        }
      } catch {
        // Older backends may lack /active-job; ignore.
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [t]);

  const typeBlock = layout?.resource_types.find((t) => t.resource_type === selectedType);
  const categories = typeBlock?.categories ?? [];

  useEffect(() => {
    setSelectedCategory((prev) => {
      if (prev && categories.some((c) => c.category === prev)) return prev;
      return categories[0]?.category ?? "";
    });
  }, [selectedType, categories]);

  const categoryBlock = categories.find((c) => c.category === selectedCategory);
  const typeLocked = isAdminLocked(typeBlock);
  const categoryLocked = isAdminLocked(categoryBlock) || typeLocked;
  const categoryIngested = isIngested(categoryBlock);
  const uploadBlocked = categoryLocked;
  const uploadDisabled = !selectedType || !selectedCategory || uploading || uploadBlocked || ingestRunning;
  const pendingCount = layout?.pending_ingest_count ?? 0;
  const pendingFiles = layout?.pending_files ?? [];
  const bucketFiles = mediaFiles(categoryBlock, mediaBucket);

  useEffect(() => {
    if (!jobId) return;
    let cancelled = false;
    const poll = async () => {
      try {
        const job: IngestJobStatus = await fetchIngestJob(jobId);
        if (cancelled) return;
        if (job.status === "running" || job.status === "queued") {
          await loadLayout();
          window.setTimeout(() => void poll(), 2000);
          return;
        }
        setIngestRunning(false);
        setJobId(null);
        if (job.status === "completed") {
          setSuccess(job.message || t("admin.ingestCompleted"));
          await hotReloadCorpusRuntime();
          await loadLayout();
        } else if (job.status === "lost") {
          setError(
            job.message ||
              "Ingest was interrupted by a server restart. Refresh layout and run ingest again if files are still pending.",
          );
          await loadLayout();
        } else {
          setError(job.message || t("admin.ingestFailed"));
        }
      } catch (e) {
        if (!cancelled) {
          setIngestRunning(false);
          setError(e instanceof Error ? e.message : "Ingest status check failed");
        }
      }
    };
    void poll();
    return () => {
      cancelled = true;
    };
  }, [jobId, loadLayout, t]);

  const handleCreateType = async () => {
    setError(null);
    setSuccess(null);
    const name = newTypeName.trim();
    try {
      await createIngestResourceType(name);
      setNewTypeName("");
      setSuccess(`Resource type "${name}" created.`);
      await loadLayout();
    } catch (e) {
      setError(e instanceof Error ? e.message : "Create resource type failed");
    }
  };

  const handleCreateCategory = async () => {
    if (!selectedType) {
      setError(t("admin.selectTypeFirst"));
      return;
    }
    setError(null);
    setSuccess(null);
    const name = newCategoryName.trim();
    try {
      await createIngestCategory(selectedType, name);
      setNewCategoryName("");
      setSuccess(`Category "${name}" created under ${selectedType}.`);
      await loadLayout();
    } catch (e) {
      setError(e instanceof Error ? e.message : "Create category failed");
    }
  };

  const handleToggleTypeLock = async (resourceType: string) => {
    const block = layout?.resource_types.find((t) => t.resource_type === resourceType);
    if (!block?.on_disk) return;
    const locked = isAdminLocked(block);
    setBusy(true);
    setError(null);
    setSuccess(null);
    const next = !locked;
    try {
      await setIngestResourceTypeLock(resourceType, next);
      setSuccess(next ? `Locked ${resourceType} for curator uploads.` : `Unlocked ${resourceType}.`);
      await loadLayout();
    } catch (e) {
      setError(e instanceof Error ? e.message : "Lock update failed");
    } finally {
      setBusy(false);
    }
  };

  const handleDeleteType = async (resourceType: string) => {
    const block = layout?.resource_types.find((t) => t.resource_type === resourceType);
    if (!block || block.builtin || isAdminLocked(block)) return;
    setBusy(true);
    setError(null);
    setSuccess(null);
    try {
      await deleteIngestResourceType(resourceType);
      setSuccess(`Deleted resource type "${resourceType}" and purged its index entries.`);
      setTypeDeleteConfirm(null);
      if (selectedType === resourceType) setSelectedType("");
      await hotReloadCorpusRuntime();
      await loadLayout();
    } catch (e) {
      setError(e instanceof Error ? e.message : "Delete resource type failed");
    } finally {
      setBusy(false);
    }
  };

  const handleToggleCategoryLock = async (category: string) => {
    if (!selectedType) return;
    const block = categories.find((c) => c.category === category);
    if (!block) return;
    const directlyLocked = isDirectlyLocked(block);
    if (typeLocked && !directlyLocked) return;
    setBusy(true);
    setError(null);
    setSuccess(null);
    const next = !directlyLocked;
    try {
      await setIngestCategoryLock(selectedType, category, next);
      setSuccess(
        next
          ? `Locked ${selectedType}/${category} for curator uploads.`
          : `Unlocked ${selectedType}/${category}.`,
      );
      await loadLayout();
    } catch (e) {
      setError(e instanceof Error ? e.message : "Lock update failed");
    } finally {
      setBusy(false);
    }
  };

  const handleDeleteCategory = async (category: string) => {
    if (!selectedType || typeLocked) return;
    const block = categories.find((c) => c.category === category);
    if (!block || isDirectlyLocked(block)) return;
    setBusy(true);
    setError(null);
    setSuccess(null);
    const label = `${selectedType}/${category}`;
    try {
      await deleteIngestCategory(selectedType, category);
      setSuccess(`Deleted category "${label}" and purged its index entries.`);
      setCategoryDeleteConfirm(null);
      if (selectedCategory === category) setSelectedCategory("");
      await hotReloadCorpusRuntime();
      await loadLayout();
    } catch (e) {
      setError(e instanceof Error ? e.message : "Delete category failed");
    } finally {
      setBusy(false);
    }
  };

  const handleUpload = async (fileList: FileList | null) => {
    if (!fileList?.length || !selectedType || !selectedCategory || uploadBlocked) return;
    setUploading(true);
    setError(null);
    setSuccess(null);
    try {
      const result = await uploadIngestFiles(selectedType, selectedCategory, mediaBucket, Array.from(fileList));
      setSuccess(`Uploaded ${result.saved.length} file(s) to ${selectedType}/${selectedCategory}/${mediaBucket}.`);
      await loadLayout();
    } catch (e) {
      setError(e instanceof Error ? e.message : t("admin.uploadFailed"));
    } finally {
      setUploading(false);
      if (fileInputRef.current) fileInputRef.current.value = "";
    }
  };

  const handleDeleteFile = async (filename: string) => {
    if (!selectedType || !selectedCategory || uploadBlocked) return;
    setBusy(true);
    setError(null);
    setSuccess(null);
    const label = `${selectedType}/${selectedCategory}/${mediaBucket}/${filename}`;
    try {
      const result = await deleteIngestFile(selectedType, selectedCategory, mediaBucket, filename);
      const purged = Number(result.removed_chunks ?? 0);
      setSuccess(
        purged > 0
          ? `Removed "${filename}" and purged ${purged} indexed chunk(s).`
          : `Removed "${filename}"${result.document_id ? ` (${result.document_id})` : ""}.`,
      );
      setFileDeleteConfirm(null);
      await hotReloadCorpusRuntime();
      await loadLayout();
    } catch (e) {
      setError(e instanceof Error ? e.message : `Delete failed for ${label}`);
    } finally {
      setBusy(false);
    }
  };

  const handlePurgeOrphans = async () => {
    if (!window.confirm(t("admin.confirmPurgeOrphans"))) {
      return;
    }
    setPurgingOrphans(true);
    setError(null);
    setSuccess(null);
    try {
      const result = await purgeOrphanedIndex();
      setSuccess(result.message || t("admin.orphanPurgeDone"));
      await hotReloadCorpusRuntime();
      await loadLayout();
    } catch (e) {
      setError(e instanceof Error ? e.message : "Orphan purge failed");
    } finally {
      setPurgingOrphans(false);
    }
  };

  const handleRunIngest = async () => {
    setError(null);
    setSuccess(null);
    try {
      const job = await runIngestJob("all");
      setIngestRunning(true);
      setJobId(job.id);
      setSuccess(t("admin.ingestStarted"));
    } catch (e) {
      const msg = e instanceof Error ? e.message : "Failed to start ingest";
      if (/already in progress/i.test(msg)) {
        setError(t("admin.ingestAlreadyRunning"));
        try {
          const active = await fetchActiveIngestJob();
          if (active && (active.status === "queued" || active.status === "running")) {
            setIngestRunning(true);
            setJobId(active.id);
            setSuccess(active.message || t("admin.ingestRunning"));
          }
        } catch {
          /* keep the error banner */
        }
        return;
      }
      setError(msg);
    }
  };

  if (loading && !layout) {
    return <div className="admin-card">{t("admin.ingestLoading")}</div>;
  }

  return (
    <div className="ingest-panel">
      {error && <div className="admin-banner">{error}</div>}
      {success && <div className="admin-banner success">{success}</div>}

      <div className="ingest-grid">
        <section className="admin-card ingest-section">
          <h2 className="admin-section-title">{t("admin.resourceTypes")}</h2>
          {canManageLayout ? (
            <>
              <p className="admin-subtitle">{t("admin.typesHint")}</p>
              <div className="ingest-row-table">
                <div className="ingest-row-table-head">
                  <span>{t("admin.colType")}</span>
                  <span>{t("admin.colStatus")}</span>
                  <span>{t("admin.colActions")}</span>
                </div>
                <div className="ingest-row-table-body">
                {(layout?.resource_types ?? []).map((rt) => {
                  const locked = isAdminLocked(rt);
                  const selected = selectedType === rt.resource_type;
                  const confirmingDelete = typeDeleteConfirm === rt.resource_type;
                  const custom = !rt.builtin;
                  return (
                    <div key={rt.resource_type} className="ingest-row-table-group">
                      <div
                        role="button"
                        tabIndex={0}
                        className={`ingest-row${selected ? " selected" : ""}${rt.builtin ? " muted-name" : ""}`}
                        onClick={() => setSelectedType(rt.resource_type)}
                        onKeyDown={(e) => {
                          if (e.key === "Enter" || e.key === " ") {
                            e.preventDefault();
                            setSelectedType(rt.resource_type);
                          }
                        }}
                      >
                        <span className="ingest-row-name">
                          <span className="ingest-row-title">{rt.resource_type}</span>
                        </span>
                        <span className="ingest-row-status">
                          {locked ? (
                            <span className="ingest-status-badge locked">
                              <LockIcon />
                              {t("admin.locked")}
                            </span>
                          ) : rt.builtin ? (
                            <span className="ingest-status-badge builtin">{t("admin.builtin")}</span>
                          ) : (
                            <span className="ingest-status-badge custom">{t("admin.custom")}</span>
                          )}
                        </span>
                        <span className="ingest-row-actions">
                          {rt.on_disk ? (
                            <>
                              <IngestTip tip={locked ? t("admin.unlock") : t("admin.lock")}>
                                <button
                                  type="button"
                                  className="ingest-icon-btn"
                                  disabled={busy}
                                  aria-label={locked ? `Unlock ${rt.resource_type}` : `Lock ${rt.resource_type}`}
                                  onClick={(e) => {
                                    e.stopPropagation();
                                    void handleToggleTypeLock(rt.resource_type);
                                  }}
                                >
                                  {locked ? <UnlockIcon /> : <LockIcon />}
                                </button>
                              </IngestTip>
                              {custom ? (
                                <IngestTip tip={locked ? t("admin.unlockBeforeDelete") : t("common.delete")}>
                                  <button
                                    type="button"
                                    className={`ingest-icon-btn danger${confirmingDelete ? " active" : ""}`}
                                    disabled={busy || locked}
                                    aria-label={`Delete ${rt.resource_type}`}
                                    onClick={(e) => {
                                      e.stopPropagation();
                                      setTypeDeleteConfirm(rt.resource_type);
                                    }}
                                  >
                                    <DeleteIcon />
                                  </button>
                                </IngestTip>
                              ) : null}
                            </>
                          ) : null}
                        </span>
                      </div>
                      {confirmingDelete ? (
                        <div className="ingest-delete-confirm">
                          <span>{t("admin.confirmDeleteType", { name: rt.resource_type })}</span>
                          <div className="ingest-delete-confirm-actions">
                            <button
                              type="button"
                              className="admin-btn danger"
                              disabled={busy}
                              onClick={() => void handleDeleteType(rt.resource_type)}
                            >
                              {t("common.delete")}
                            </button>
                            <button
                              type="button"
                              className="admin-btn secondary"
                              disabled={busy}
                              onClick={() => setTypeDeleteConfirm(null)}
                            >
                              {t("common.cancel")}
                            </button>
                          </div>
                        </div>
                      ) : null}
                    </div>
                  );
                })}
                </div>
              </div>
              <div className="admin-field ingest-add-footer">
                <label>{t("admin.newResourceType")}</label>
                <div className="ingest-inline-form">
                  <input
                    className="admin-input"
                    placeholder={t("admin.typePlaceholder")}
                    value={newTypeName}
                    onChange={(e) => setNewTypeName(e.target.value)}
                  />
                  <button
                    type="button"
                    className="admin-btn ingest-add-btn"
                    disabled={!newTypeName.trim()}
                    onClick={() => void handleCreateType()}
                  >
                    <PlusIcon />
                    {t("admin.addType")}
                  </button>
                </div>
                <p className="admin-subtitle">{t("admin.typeNameHint")}</p>
              </div>
            </>
          ) : (
            <>
              <p className="admin-subtitle">{t("admin.selectTypeHint")}</p>
              <div className="admin-field">
                <label htmlFor="ingest-resource-type">{t("admin.colType")}</label>
                <select
                  id="ingest-resource-type"
                  className="admin-input"
                  value={selectedType}
                  onChange={(e) => setSelectedType(e.target.value)}
                >
                  {(layout?.resource_types ?? []).length === 0 && <option value="">{t("admin.noTypes")}</option>}
                  {(layout?.resource_types ?? []).map((rt) => (
                    <option key={rt.resource_type} value={rt.resource_type}>
                      {rt.resource_type}
                      {isAdminLocked(rt) ? ` ${t("admin.optionLocked")}` : ""}
                      {isIngested(rt) ? ` ${t("admin.optionIngested")}` : ""}
                    </option>
                  ))}
                </select>
              </div>
            </>
          )}
        </section>

        <section className="admin-card ingest-section">
          <h2 className="admin-section-title">
            {t("admin.categoriesTitle", { type: selectedType || t("common.emDash") })}
          </h2>
          {canManageLayout ? (
            <>
              <p className="admin-subtitle">{t("admin.categoriesHint")}</p>
              <div className="ingest-row-table">
                <div className="ingest-row-table-head">
                  <span>Category</span>
                  <span>{t("admin.colStatus")}</span>
                  <span>{t("admin.colActions")}</span>
                </div>
                <div className="ingest-row-table-body">
                {categories.length === 0 ? (
                  <div className="ingest-row-empty muted">{t("admin.noCategoriesYet")}</div>
                ) : (
                  categories.map((c) => {
                    const locked = isAdminLocked(c) || typeLocked;
                    const directlyLocked = isDirectlyLocked(c);
                    const inheritedLock = locked && !directlyLocked;
                    const selected = selectedCategory === c.category;
                    const confirmingDelete = categoryDeleteConfirm === c.category;
                    const lockDisabled = busy || inheritedLock;
                    const deleteDisabled = busy || locked;
                    return (
                      <div key={c.category} className="ingest-row-table-group">
                        <div
                          role="button"
                          tabIndex={0}
                          className={`ingest-row${selected ? " selected" : ""}`}
                          onClick={() => setSelectedCategory(c.category)}
                          onKeyDown={(e) => {
                            if (e.key === "Enter" || e.key === " ") {
                              e.preventDefault();
                              setSelectedCategory(c.category);
                            }
                          }}
                        >
                          <span className="ingest-row-name">
                            <span className="ingest-row-title">{c.category}</span>
                            <span className="ingest-row-meta muted">
                              pdf {c.pdf_count} · png {c.png_count} · doc {c.doc_count ?? 0}
                              {isIngested(c) ? " · ingested" : ""}
                            </span>
                          </span>
                          <span className="ingest-row-status">
                            {locked ? (
                              <span className="ingest-status-badge locked">
                                <LockIcon />
                                {t("admin.locked")}
                              </span>
                            ) : null}
                          </span>
                          <span className="ingest-row-actions">
                            <IngestTip
                              tip={
                                inheritedLock
                                  ? t("admin.inheritLock")
                                  : directlyLocked
                                    ? t("admin.unlock")
                                    : t("admin.lock")
                              }
                              multiline
                            >
                              <button
                                type="button"
                                className="ingest-icon-btn"
                                disabled={lockDisabled}
                                aria-label={
                                  directlyLocked ? `Unlock ${c.category}` : `Lock ${c.category}`
                                }
                                onClick={(e) => {
                                  e.stopPropagation();
                                  void handleToggleCategoryLock(c.category);
                                }}
                              >
                                {directlyLocked ? <UnlockIcon /> : <LockIcon />}
                              </button>
                            </IngestTip>
                            <IngestTip
                              tip={
                                typeLocked
                                  ? "Unlock the resource type before deleting categories"
                                  : directlyLocked
                                    ? t("admin.unlockBeforeDelete")
                                    : t("common.delete")
                              }
                              multiline
                            >
                              <button
                                type="button"
                                className={`ingest-icon-btn danger${confirmingDelete ? " active" : ""}`}
                                disabled={deleteDisabled}
                                aria-label={`Delete ${c.category}`}
                                onClick={(e) => {
                                  e.stopPropagation();
                                  setCategoryDeleteConfirm(c.category);
                                }}
                              >
                                <DeleteIcon />
                              </button>
                            </IngestTip>
                          </span>
                        </div>
                        {confirmingDelete ? (
                          <div className="ingest-delete-confirm">
                            <span>{t("admin.confirmDeleteType", { name: c.category })}</span>
                            <div className="ingest-delete-confirm-actions">
                              <button
                                type="button"
                                className="admin-btn danger"
                                disabled={busy}
                                onClick={() => void handleDeleteCategory(c.category)}
                              >
                                {t("common.delete")}
                              </button>
                              <button
                                type="button"
                                className="admin-btn secondary"
                                disabled={busy}
                                onClick={() => setCategoryDeleteConfirm(null)}
                              >
                                {t("common.cancel")}
                              </button>
                            </div>
                          </div>
                        ) : null}
                      </div>
                    );
                  })
                )}
                </div>
              </div>
              <div className="admin-field ingest-add-footer">
                <label>{t("admin.newCategory")}</label>
                <div className="ingest-inline-form">
                  <input
                    className="admin-input"
                    placeholder={t("admin.categoryPlaceholder")}
                    value={newCategoryName}
                    onChange={(e) => setNewCategoryName(e.target.value)}
                    disabled={!selectedType}
                  />
                  <button
                    type="button"
                    className="admin-btn ingest-add-btn"
                    disabled={!selectedType || !newCategoryName.trim()}
                    onClick={() => void handleCreateCategory()}
                  >
                    <PlusIcon />
                    {t("admin.addCategory")}
                  </button>
                </div>
                <p className="admin-subtitle">{t("admin.categoryNameHint")}</p>
              </div>
            </>
          ) : (
            <>
              <p className="admin-subtitle">Select an existing category, then upload additional files below.</p>
              <div className="admin-field">
                <label htmlFor="ingest-category">Category</label>
                <select
                  id="ingest-category"
                  className="admin-input"
                  value={selectedCategory}
                  onChange={(e) => setSelectedCategory(e.target.value)}
                  disabled={!selectedType}
                >
                  {!selectedType && <option value="">{t("admin.selectTypeFirst")}</option>}
                  {selectedType && categories.length === 0 && <option value="">{t("admin.noCategories")}</option>}
                  {categories.map((c) => (
                    <option key={c.category} value={c.category}>
                      {c.category}
                      {isAdminLocked(c) || typeLocked ? ` ${t("admin.optionLocked")}` : ""}
                      {isIngested(c) ? ` ${t("admin.optionIngested")}` : ""} — pdf {c.pdf_count}, png {c.png_count}, doc{" "}
                      {c.doc_count ?? 0}
                    </option>
                  ))}
                </select>
              </div>
            </>
          )}
        </section>
      </div>

      <section className="admin-card ingest-upload-section">
        <h2 className="admin-section-title">{t("admin.uploadFiles")}</h2>
        <div className="ingest-media-tabs">
          <button
            type="button"
            className={`admin-btn secondary ingest-media-tab${mediaBucket === "pdf" ? " active-media" : ""}`}
            onClick={() => setMediaBucket("pdf")}
          >
            {t("admin.bucketPdf")}
          </button>
          <button
            type="button"
            className={`admin-btn secondary ingest-media-tab${mediaBucket === "png" ? " active-media" : ""}`}
            onClick={() => setMediaBucket("png")}
          >
            {t("admin.bucketPng")}
          </button>
          <button
            type="button"
            className={`admin-btn secondary ingest-media-tab${mediaBucket === "doc" ? " active-media" : ""}`}
            onClick={() => setMediaBucket("doc")}
          >
            {t("admin.bucketDoc")}
          </button>
        </div>
        <p className="ingest-upload-target">
          {t("admin.uploadTarget", {
            type: selectedType || t("common.emDash"),
            cat: selectedCategory || t("common.emDash"),
            bucket: mediaBucket,
          })}
          {categoryIngested ? " — ingested" : ""}
          {categoryLocked ? " — locked" : ""}
        </p>
        <input
          ref={fileInputRef}
          type="file"
          multiple
          className="ingest-file-input-hidden"
          accept={mediaAccept(mediaBucket)}
          disabled={uploadDisabled}
          onChange={(e) => void handleUpload(e.target.files)}
        />
        <div
          className={`ingest-dropzone${dragOver ? " drag-over" : ""}${uploadDisabled ? " disabled" : ""}`}
          onDragEnter={(e) => {
            e.preventDefault();
            if (!uploadDisabled) setDragOver(true);
          }}
          onDragOver={(e) => {
            e.preventDefault();
            if (!uploadDisabled) setDragOver(true);
          }}
          onDragLeave={(e) => {
            e.preventDefault();
            if (!e.currentTarget.contains(e.relatedTarget as Node)) setDragOver(false);
          }}
          onDrop={(e) => {
            e.preventDefault();
            setDragOver(false);
            if (uploadDisabled) return;
            void handleUpload(e.dataTransfer.files);
          }}
        >
          <UploadIcon />
          <p className="ingest-dropzone-title">
            {t("admin.dropzone", { kind: mediaBucketLabel(mediaBucket, t) })}
          </p>
          <p className="ingest-dropzone-or muted">{t("common.or")}</p>
          <button
            type="button"
            className="admin-btn secondary ingest-choose-files"
            disabled={uploadDisabled}
            onClick={() => fileInputRef.current?.click()}
          >
            {uploading ? t("admin.uploading") : t("admin.chooseFiles")}
          </button>
        </div>
        {uploadBlocked && (
          <p className="admin-banner ingest-upload-banner">
            {canManageLayout ? t("admin.lockedUploadAdmin") : t("admin.lockedUploadCurator")}
          </p>
        )}
        {!uploadBlocked && (!selectedType || !selectedCategory) && (
          <p className="admin-banner ingest-upload-banner">{t("admin.selectBeforeUpload")}</p>
        )}
        <div className="ingest-uploaded-files">
          <h3 className="ingest-uploaded-files-title">{t("admin.uploadedFiles")}</h3>
          <div className="ingest-uploaded-files-body">
            {!categoryBlock || bucketFiles.length === 0 ? (
              <p className="muted ingest-uploaded-files-empty">{t("admin.noFilesBucket")}</p>
            ) : (
              <ul className="ingest-uploaded-files-list">
                {bucketFiles.map((f) => {
                  const confirmingFileDelete = fileDeleteConfirm === f.name;
                  const fileDeleteDisabled = busy || uploadBlocked;
                  return (
                  <li key={f.name} className="ingest-uploaded-file">
                    <span className="ingest-uploaded-file-icon">
                      <FileIcon />
                    </span>
                    <span className="ingest-uploaded-file-info">
                      <IngestTip tip={f.name} placement="below">
                        <span className="ingest-uploaded-file-name">{f.name}</span>
                      </IngestTip>
                      <span className="ingest-uploaded-file-size muted">{formatBytes(f.size_bytes)}</span>
                    </span>
                    <span className={`ingest-file-status${ingestFileStatusClass(f)}`}>
                      {ingestFileStatusLabel(f, t)}
                    </span>
                    <span className="ingest-uploaded-file-actions">
                      {confirmingFileDelete ? (
                        <span className="ingest-file-delete-confirm">
                          <button
                            type="button"
                            className="admin-btn danger ingest-file-delete-btn"
                            disabled={fileDeleteDisabled}
                            onClick={() => void handleDeleteFile(f.name)}
                          >
                            {t("common.delete")}
                          </button>
                          <button
                            type="button"
                            className="admin-btn secondary ingest-file-delete-btn"
                            disabled={busy}
                            onClick={() => setFileDeleteConfirm(null)}
                          >
                            {t("common.cancel")}
                          </button>
                        </span>
                      ) : (
                        <IngestTip
                          tip={
                            uploadBlocked
                              ? "Unlock this category before removing files"
                              : f.purged
                                ? "Remove superseded file from disk"
                                : f.pending_ingest
                                  ? "Remove file"
                                  : "Remove file and purge index"
                          }
                          multiline={uploadBlocked || Boolean(f.purged)}
                        >
                          <button
                            type="button"
                            className="ingest-icon-btn danger"
                            disabled={fileDeleteDisabled}
                            aria-label={`Remove ${f.name}`}
                            onClick={() => setFileDeleteConfirm(f.name)}
                          >
                            <DeleteIcon />
                          </button>
                        </IngestTip>
                      )}
                    </span>
                  </li>
                  );
                })}
              </ul>
            )}
          </div>
        </div>
      </section>

      <section className="admin-card ingest-run-bar">
        <div>
          <strong>{t("admin.pendingIngest", { count: pendingCount })}</strong>
          {pendingFiles.length > 0 && (
            <ul className="ingest-pending-list">
              {pendingFiles.map((f) => (
                <li key={`${f.resource_type}/${f.category}/${f.filename}`}>
                  {f.resource_type} / {f.category} / {f.filename}
                </li>
              ))}
            </ul>
          )}
          {ingestRunning ? (
            <p className="admin-subtitle ingest-maintenance-hint">{t("admin.ingestBusyHint")}</p>
          ) : null}
          {canManageLayout ? (
            <p className="admin-subtitle ingest-maintenance-hint">{t("admin.orphanHint")}</p>
          ) : null}
        </div>
        <div className="ingest-run-actions">
          {canManageLayout ? (
            <button
              type="button"
              className="admin-btn secondary"
              disabled={purgingOrphans || ingestRunning}
              onClick={() => void handlePurgeOrphans()}
            >
              {purgingOrphans ? t("admin.purging") : t("admin.purgeOrphans")}
            </button>
          ) : null}
          <button
            type="button"
            className="admin-btn"
            disabled={pendingCount <= 0 || ingestRunning || purgingOrphans}
            onClick={() => void handleRunIngest()}
          >
            {ingestRunning ? t("admin.ingestRunning") : t("admin.runIngest")}
          </button>
        </div>
      </section>
    </div>
  );
}
