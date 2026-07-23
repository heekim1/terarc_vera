import { useCallback, useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import AdminLayout, { ADMIN_INGESTING_NAV_ENABLED, type AdminNav } from "./AdminLayout";
import GroupsPanel from "./GroupsPanel";
import IngestingPanel from "./IngestingPanel";
import UsageUserFilter from "./UsageUserFilter";
import UserTokensPanel from "./UserTokensPanel";
import UsageDashboard, { type UsageRangePreset } from "../components/UsageDashboard";
import {
  adminLogout,
  createAdminUser,
  deleteAdminUser,
  fetchAdminGroups,
  fetchAdminStats,
  fetchAdminUsers,
  fetchUsageDashboard,
  updateAdminUser,
  type AdminGroup,
  type AdminStats,
  type AdminUser,
  type SystemCapacity,
} from "./adminApi";
import { getAdminUser, isEntraAuthProvider, isEntraWorkAuthProvider } from "./adminSession";

function formatBytes(n: number | null | undefined): string {
  if (n == null || Number.isNaN(n)) return "—";
  const abs = Math.abs(n);
  if (abs < 1024) return `${n} B`;
  const units = ["KB", "MB", "GB", "TB"];
  let v = n / 1024;
  for (const u of units) {
    if (Math.abs(v) < 1024) return `${v.toFixed(v >= 100 ? 0 : 1)} ${u}`;
    v /= 1024;
  }
  return `${v.toFixed(1)} PB`;
}

function useNavMeta(t: (key: string) => string): Record<AdminNav, { title: string; subtitle: string }> {
  return {
    dashboard: {
      title: t("admin.dashboardTitle"),
      subtitle: t("admin.dashboardSubtitle"),
    },
    users: {
      title: t("admin.usersTitle"),
      subtitle: t("admin.usersSubtitle"),
    },
    groups: {
      title: t("admin.groupsTitle"),
      subtitle: t("admin.groupsSubtitle"),
    },
    usage: {
      title: t("admin.usageTitle"),
      subtitle: t("admin.usageSubtitle"),
    },
    ingesting: {
      title: t("admin.ingestingTitle"),
      subtitle: t("admin.ingestingSubtitle"),
    },
  };
}

export default function AdminDashboard() {
  const { t } = useTranslation();
  const NAV_META = useNavMeta(t);
  const admin = getAdminUser();
  const curatorOnly = Boolean(admin?.is_curator && !admin?.is_superuser);
  const [nav, setNav] = useState<AdminNav>(curatorOnly ? "ingesting" : "dashboard");
  const [error, setError] = useState<string | null>(null);

  const [stats, setStats] = useState<AdminStats | null>(null);
  const [users, setUsers] = useState<AdminUser[]>([]);
  const [groups, setGroups] = useState<AdminGroup[]>([]);
  const [filterUserId, setFilterUserId] = useState("");

  const [showUserForm, setShowUserForm] = useState(false);
  const [tokenUser, setTokenUser] = useState<AdminUser | null>(null);
  const [editing, setEditing] = useState<AdminUser | null>(null);
  const [formEmail, setFormEmail] = useState("");
  const [formPassword, setFormPassword] = useState("");
  const [formPasswordConfirm, setFormPasswordConfirm] = useState("");
  const [formName, setFormName] = useState("");
  const [formSuper, setFormSuper] = useState(false);
  const [formCurator, setFormCurator] = useState(false);
  const [formActive, setFormActive] = useState(true);
  const [formGroupIds, setFormGroupIds] = useState<string[]>([]);

  useEffect(() => {
    if (curatorOnly && nav !== "ingesting") setNav("ingesting");
  }, [curatorOnly, nav]);

  const loadStats = useCallback(async () => {
    setStats(await fetchAdminStats());
  }, []);

  const loadUsers = useCallback(async () => {
    const data = await fetchAdminUsers();
    setUsers(data.items);
  }, []);

  const loadGroups = useCallback(async () => {
    const data = await fetchAdminGroups();
    setGroups(data.items);
  }, []);

  const loadUsageDashboard = useCallback(
    (range: UsageRangePreset, pagination?: import("../components/UsageDashboard").UsageDashboardPagination) =>
      fetchUsageDashboard(range, filterUserId || undefined, pagination),
    [filterUserId],
  );

  const reload = useCallback(async () => {
    setError(null);
    try {
      if (nav === "dashboard") await loadStats();
      else if (nav === "users") {
        await Promise.all([loadUsers(), loadGroups()]);
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : t("admin.loadFailed"));
    }
  }, [nav, loadStats, loadUsers, loadGroups, t]);

  useEffect(() => {
    void reload();
  }, [reload]);

  useEffect(() => {
    if (nav !== "dashboard" || curatorOnly) return;
    const id = window.setInterval(() => {
      void loadStats().catch(() => undefined);
    }, 30_000);
    return () => window.clearInterval(id);
  }, [nav, curatorOnly, loadStats]);

  const openCreate = () => {
    setEditing(null);
    setFormEmail("");
    setFormPassword("");
    setFormPasswordConfirm("");
    setFormName("");
    setFormSuper(false);
    setFormCurator(false);
    setFormActive(true);
    setFormGroupIds([]);
    setShowUserForm(true);
  };

  const openEdit = (u: AdminUser) => {
    setEditing(u);
    setFormEmail(u.email || "");
    setFormPassword("");
    setFormPasswordConfirm("");
    setFormName(u.display_name || "");
    setFormSuper(u.is_superuser);
    setFormCurator(u.is_curator);
    setFormActive(u.is_active);
    setFormGroupIds([...(u.group_ids || [])]);
    setShowUserForm(true);
  };

  const toggleFormGroup = (groupId: string) => {
    setFormGroupIds((prev) =>
      prev.includes(groupId) ? prev.filter((id) => id !== groupId) : [...prev, groupId],
    );
  };

  const saveUser = async () => {
    try {
      const editingEntra = editing != null && isEntraAuthProvider(editing.auth_provider);
      const editingEntraWork = editing != null && isEntraWorkAuthProvider(editing.auth_provider);
      const passwordRequired = !editing;
      const passwordBeingSet = passwordRequired || Boolean(formPassword);
      if (passwordBeingSet) {
        if (!formPassword || formPassword.length < 8) {
          setError(t("admin.passwordMin"));
          return;
        }
        if (formPassword !== formPasswordConfirm) {
          setError(t("admin.passwordMismatch"));
          return;
        }
      }
      if (editing) {
        await updateAdminUser(editing.id, {
          email: formEmail,
          display_name: formName || undefined,
          password: editingEntra ? undefined : formPassword || undefined,
          is_superuser: editingEntraWork ? undefined : formSuper,
          is_curator: editingEntraWork ? undefined : formCurator,
          is_active: formActive,
          group_ids: formGroupIds,
        });
      } else {
        await createAdminUser({
          email: formEmail,
          password: formPassword,
          display_name: formName || undefined,
          is_superuser: formSuper,
          is_curator: formCurator,
          is_active: formActive,
          group_ids: formGroupIds,
        });
      }
      setShowUserForm(false);
      await loadUsers();
      if (nav === "dashboard") await loadStats();
    } catch (e) {
      setError(e instanceof Error ? e.message : t("admin.saveFailed"));
    }
  };

  const removeUser = async (id: string) => {
    if (!window.confirm(t("admin.confirmDeleteUser"))) return;
    try {
      await deleteAdminUser(id);
      await loadUsers();
      if (nav === "dashboard") await loadStats();
    } catch (e) {
      setError(e instanceof Error ? e.message : t("admin.deleteFailed"));
    }
  };

  const handleLogout = async () => {
    await adminLogout();
    window.location.href = "/admin";
  };

  const meta = NAV_META[nav];
  const editingEntraWork = editing != null && isEntraWorkAuthProvider(editing.auth_provider);

  return (
    <AdminLayout
      nav={nav}
      onNav={setNav}
      title={meta.title}
      subtitle={meta.subtitle}
      adminEmail={admin?.email}
      onLogout={() => void handleLogout()}
      curatorOnly={curatorOnly}
      headerAction={
        nav === "users" ? (
          <button type="button" className="admin-btn" onClick={openCreate}>
            {t("admin.createUser")}
          </button>
        ) : undefined
      }
    >
      {error && <div className="admin-banner">{error}</div>}

      {nav === "dashboard" && stats && (
        <>
          <div className="admin-grid admin-stats">
            <StatCard label={t("admin.totalUsers")} value={stats.total_users} />
            <StatCard label={t("admin.activeUsers")} value={stats.active_users} />
            <StatCard label={t("admin.activeTokens")} value={stats.active_access_tokens} />
            <StatCard label={t("admin.billedQueries")} value={stats.total_billed_requests ?? 0} />
          </div>
          {stats.capacity && <CapacityPanel capacity={stats.capacity} />}
        </>
      )}

      {nav === "users" && (
        <section className="admin-card">
          <div className="admin-section-header">
            <h2 className="admin-section-title">{t("admin.navUsers")}</h2>
          </div>
          <div className="admin-table-wrap">
            <table className="admin-table">
              <thead>
                <tr>
                  <th>{t("admin.colUser")}</th>
                  <th>{t("admin.colProvider")}</th>
                  <th>{t("admin.colStatus")}</th>
                  <th>{t("admin.colRole")}</th>
                  <th>{t("admin.colGroups")}</th>
                  <th>{t("admin.colLastSeen")}</th>
                  <th>{t("admin.colActions")}</th>
                </tr>
              </thead>
              <tbody>
                {users.map((u) => (
                  <tr key={u.id}>
                    <td>
                      <strong>{u.display_name || u.email || t("common.emDash")}</strong>
                      <br />
                      <span className="muted">{u.email || u.id}</span>
                    </td>
                    <td>
                      <span className="admin-badge primary">{u.auth_provider}</span>
                    </td>
                    <td>
                      <span className={`admin-badge ${u.is_active ? "success" : "danger"}`}>
                        {u.is_active ? t("admin.statusActive") : t("admin.statusDisabled")}
                      </span>
                    </td>
                    <td>
                      {u.is_superuser ? (
                        <span className="admin-badge warning">{t("admin.roleSuperuser")}</span>
                      ) : u.is_curator ? (
                        <span className="admin-badge primary">{t("admin.roleCurator")}</span>
                      ) : (
                        <span className="muted">{t("admin.roleUser")}</span>
                      )}
                    </td>
                    <td>
                      {(u.group_details && u.group_details.length > 0) || (u.groups && u.groups.length > 0) ? (
                        <div style={{ display: "flex", flexWrap: "wrap", gap: 4 }}>
                          {(u.group_details || []).map((g) => (
                            <span key={g.id} className="admin-badge primary">
                              {g.display_name || g.name}
                            </span>
                          ))}
                          {!u.group_details?.length &&
                            (u.groups || []).map((name) => (
                              <span key={name} className="admin-badge primary">
                                {name}
                              </span>
                            ))}
                        </div>
                      ) : (
                        <span className="muted">{t("common.emDash")}</span>
                      )}
                    </td>
                    <td>{u.last_seen_at ? new Date(u.last_seen_at).toLocaleString() : t("common.emDash")}</td>
                    <td>
                      <div className="admin-actions">
                        <button type="button" className="admin-action-btn primary" onClick={() => setTokenUser(u)}>
                          {t("admin.tokens")}
                        </button>
                        <button type="button" className="admin-action-btn" onClick={() => openEdit(u)}>
                          {t("common.edit")}
                        </button>
                        <button type="button" className="admin-action-btn danger" onClick={() => void removeUser(u.id)}>
                          {t("common.delete")}
                        </button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {nav === "groups" && <GroupsPanel />}

      {nav === "usage" && (
        <section className="admin-card">
          <UsageDashboard
            key={filterUserId || "all-users"}
            fetchData={loadUsageDashboard}
            showByUser={!filterUserId}
            userFilter={<UsageUserFilter value={filterUserId} onChange={setFilterUserId} />}
          />
        </section>
      )}

      {ADMIN_INGESTING_NAV_ENABLED && nav === "ingesting" && <IngestingPanel />}

      {showUserForm && (
        <div className="admin-modal-backdrop" onClick={() => setShowUserForm(false)}>
          <div className="admin-modal" onClick={(e) => e.stopPropagation()} role="dialog">
            <h2>{editing ? t("admin.formEdit") : t("admin.formCreate")}</h2>
            {editingEntraWork ? (
              <div className="admin-banner info" style={{ marginBottom: 16 }}>
                Sign in with Microsoft is not supported on the admin page yet.
                <span className="admin-subtitle" style={{ display: "block", marginTop: 6 }}>
                  Superuser and Curator roles apply only to local accounts. To grant /admin access,
                  create a separate local account with email and password.
                </span>
              </div>
            ) : editing && isEntraAuthProvider(editing.auth_provider) ? (
              <div className="admin-banner info" style={{ marginBottom: 16 }}>
                Sign in with Microsoft is not supported on the admin page yet.
                <span className="admin-subtitle" style={{ display: "block", marginTop: 6 }}>
                  For /admin access today, create a separate local account with email and password.
                </span>
              </div>
            ) : null}
            <div className="admin-field">
              <label>{t("admin.email")}</label>
              <input className="admin-input" value={formEmail} onChange={(e) => setFormEmail(e.target.value)} />
            </div>
            {!editing || !isEntraAuthProvider(editing.auth_provider) ? (
              <>
                <div className="admin-field">
                  <label>{editing ? t("admin.formNewPassword") : t("admin.formPassword")}</label>
                  <input
                    className="admin-input"
                    type="password"
                    autoComplete="new-password"
                    value={formPassword}
                    onChange={(e) => setFormPassword(e.target.value)}
                  />
                </div>
                <div className="admin-field">
                  <label>
                    {editing ? t("admin.formConfirmNewPassword") : t("admin.formConfirmPassword")}
                  </label>
                  <input
                    className="admin-input"
                    type="password"
                    autoComplete="new-password"
                    value={formPasswordConfirm}
                    onChange={(e) => setFormPasswordConfirm(e.target.value)}
                  />
                </div>
              </>
            ) : null}
            <div className="admin-field">
              <label>{t("admin.formDisplayName")}</label>
              <input className="admin-input" value={formName} onChange={(e) => setFormName(e.target.value)} />
            </div>
            <label className={`admin-check${editingEntraWork ? " disabled" : ""}`}>
              <input
                type="checkbox"
                checked={formSuper}
                disabled={editingEntraWork}
                onChange={(e) => setFormSuper(e.target.checked)}
              />
              {t("admin.formSuperuser")}
            </label>
            <label className={`admin-check${editingEntraWork ? " disabled" : ""}`}>
              <input
                type="checkbox"
                checked={formCurator}
                disabled={editingEntraWork}
                onChange={(e) => setFormCurator(e.target.checked)}
              />
              {t("admin.formCurator")}
            </label>
            <label className="admin-check">
              <input type="checkbox" checked={formActive} onChange={(e) => setFormActive(e.target.checked)} />
              {t("admin.formActive")}
            </label>
            <div className="admin-field" style={{ marginTop: 12 }}>
              <label>{t("admin.colGroups")}</label>
              {groups.length === 0 ? (
                <p className="admin-subtitle" style={{ margin: "6px 0 0" }}>
                  {t("admin.noGroupsAssign")}
                </p>
              ) : (
                <div style={{ display: "flex", flexDirection: "column", gap: 6, marginTop: 6 }}>
                  {groups.map((g) => (
                    <label key={g.id} className="admin-check">
                      <input
                        type="checkbox"
                        checked={formGroupIds.includes(g.id)}
                        onChange={() => toggleFormGroup(g.id)}
                      />
                      {g.display_name} <span className="muted">({g.name})</span>
                    </label>
                  ))}
                </div>
              )}
            </div>
            <div className="admin-modal-actions">
              <button type="button" className="admin-btn secondary" onClick={() => setShowUserForm(false)}>
                {t("common.cancel")}
              </button>
              <button type="button" className="admin-btn" onClick={() => void saveUser()}>
                {t("common.save")}
              </button>
            </div>
          </div>
        </div>
      )}

      {tokenUser && <UserTokensPanel user={tokenUser} onClose={() => setTokenUser(null)} />}
    </AdminLayout>
  );
}

function StatCard({ label, value }: { label: string; value: number }) {
  return (
    <div className="admin-card">
      <div className="admin-stat-label">{label}</div>
      <div className="admin-stat-value">{value}</div>
    </div>
  );
}

function CapacityPanel({ capacity }: { capacity: SystemCapacity }) {
  const { t } = useTranslation();
  const mem = capacity.memory;
  const disk = capacity.disk;
  const chroma = capacity.chroma;
  const chromaVsRam =
    mem.total_bytes && chroma.total_bytes
      ? Math.round((1000 * chroma.total_bytes) / mem.total_bytes) / 10
      : null;
  const pathEntries = Object.entries(capacity.paths || {}).sort((a, b) => b[1].bytes - a[1].bytes);

  return (
    <section className="admin-card" style={{ marginTop: 16 }}>
      <div className="admin-section-header">
        <h2 className="admin-section-title">{t("admin.capacityTitle")}</h2>
      </div>
      <p className="admin-subtitle" style={{ marginTop: 0 }}>
        {t("admin.capacitySubtitle")}
      </p>

      {(capacity.alerts || []).map((a) => (
        <div
          key={a.code}
          className={`admin-banner ${a.level === "critical" ? "" : "info"}`}
          style={
            a.level === "critical"
              ? undefined
              : a.level === "warning"
                ? { background: "#fff8e1", borderColor: "#ffe082", color: "#6d4c00" }
                : undefined
          }
        >
          <strong style={{ textTransform: "uppercase", marginRight: 8 }}>{a.level}</strong>
          {a.message}
        </div>
      ))}
      {(capacity.alerts || []).length === 0 && (
        <div className="admin-banner success">{t("admin.capacityOk")}</div>
      )}

      <div className="admin-grid admin-stats" style={{ marginTop: 12 }}>
        <div className="admin-card">
          <div className="admin-stat-label">{t("admin.capacityRam")}</div>
          <div className="admin-stat-value" style={{ fontSize: "1.4rem" }}>
            {mem.used_percent != null ? `${mem.used_percent}%` : "—"}
          </div>
          <div className="muted" style={{ marginTop: 6, fontSize: 13 }}>
            {formatBytes(mem.used_bytes)} / {formatBytes(mem.total_bytes)}
            {mem.available_bytes != null
              ? ` · ${t("admin.capacityAvailable", { size: formatBytes(mem.available_bytes) })}`
              : null}
          </div>
          {mem.process_rss_bytes != null && (
            <div className="muted" style={{ marginTop: 4, fontSize: 12 }}>
              {t("admin.capacityProcessRss", { size: formatBytes(mem.process_rss_bytes) })}
            </div>
          )}
        </div>
        <div className="admin-card">
          <div className="admin-stat-label">{t("admin.capacityDisk")}</div>
          <div className="admin-stat-value" style={{ fontSize: "1.4rem" }}>
            {disk.used_percent != null ? `${disk.used_percent}%` : "—"}
          </div>
          <div className="muted" style={{ marginTop: 6, fontSize: 13 }}>
            {formatBytes(disk.used_bytes)} / {formatBytes(disk.total_bytes)}
          </div>
        </div>
        <div className="admin-card">
          <div className="admin-stat-label">{t("admin.capacityChroma")}</div>
          <div className="admin-stat-value" style={{ fontSize: "1.4rem" }}>
            {formatBytes(chroma.total_bytes)}
          </div>
          <div className="muted" style={{ marginTop: 6, fontSize: 13 }}>
            {chromaVsRam != null
              ? t("admin.capacityChromaVsRam", { percent: chromaVsRam })
              : t("common.emDash")}
          </div>
        </div>
      </div>

      {(chroma.profiles || []).length > 0 && (
        <div className="admin-table-wrap" style={{ marginTop: 16 }}>
          <table className="admin-table">
            <thead>
              <tr>
                <th>{t("admin.capacityProfile")}</th>
                <th>{t("admin.capacitySize")}</th>
              </tr>
            </thead>
            <tbody>
              {chroma.profiles.map((p) => (
                <tr key={p.id}>
                  <td>
                    <code>{p.id}</code>
                  </td>
                  <td>{formatBytes(p.bytes)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {pathEntries.length > 0 && (
        <div className="admin-table-wrap" style={{ marginTop: 16 }}>
          <table className="admin-table">
            <thead>
              <tr>
                <th>{t("admin.capacityPath")}</th>
                <th>{t("admin.capacitySize")}</th>
              </tr>
            </thead>
            <tbody>
              {pathEntries.map(([name, row]) => (
                <tr key={name}>
                  <td>
                    <strong>{name}</strong>
                    <br />
                    <span className="muted" style={{ fontSize: 12 }}>
                      {row.path}
                    </span>
                  </td>
                  <td>{formatBytes(row.bytes)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}
