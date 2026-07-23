import { useCallback, useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import {
  createAdminGroup,
  deleteAdminGroup,
  fetchAdminGroups,
  fetchCorpusScopeOptions,
  setAdminGroupCorpusScopes,
  updateAdminGroup,
  type AdminGroup,
} from "./adminApi";

const FALLBACK_PUBLIC_BUILTINS = ["Flyer", "Poster", "Publication"];

export default function GroupsPanel() {
  const { t } = useTranslation();
  const [groups, setGroups] = useState<AdminGroup[]>([]);
  const [publicBuiltins, setPublicBuiltins] = useState<string[]>(FALLBACK_PUBLIC_BUILTINS);
  const [extraTypes, setExtraTypes] = useState<string[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [showForm, setShowForm] = useState(false);
  const [editing, setEditing] = useState<AdminGroup | null>(null);
  const [name, setName] = useState("");
  const [displayName, setDisplayName] = useState("");
  const [description, setDescription] = useState("");
  const [selectedExtras, setSelectedExtras] = useState<string[]>([]);
  const [busy, setBusy] = useState(false);

  const publicSet = useCallback(
    () => new Set(publicBuiltins.length ? publicBuiltins : FALLBACK_PUBLIC_BUILTINS),
    [publicBuiltins],
  );

  const load = useCallback(async () => {
    setError(null);
    try {
      const [data, opts] = await Promise.all([fetchAdminGroups(), fetchCorpusScopeOptions()]);
      setGroups(data.items);
      const builtins =
        opts.public_builtins?.length ? opts.public_builtins : FALLBACK_PUBLIC_BUILTINS;
      const builtinSet = new Set(builtins);
      setPublicBuiltins(builtins);
      // Extra private types only (ignore builtins if an older API still returns them).
      setExtraTypes((opts.resource_types ?? []).filter((rt) => !builtinSet.has(rt)));
    } catch (e) {
      setError(e instanceof Error ? e.message : t("admin.loadFailed"));
    }
  }, [t]);

  useEffect(() => {
    void load();
  }, [load]);

  const openCreate = () => {
    setEditing(null);
    setName("");
    setDisplayName("");
    setDescription("");
    setSelectedExtras([]);
    setShowForm(true);
  };

  const openEdit = (g: AdminGroup) => {
    setEditing(g);
    setName(g.name);
    setDisplayName(g.display_name);
    setDescription(g.description || "");
    const builtins = publicSet();
    const wholeTypes = (g.corpus_scopes || [])
      .filter((s) => !s.category && !builtins.has(s.resource_type))
      .map((s) => s.resource_type);
    setSelectedExtras([...new Set(wholeTypes)]);
    setShowForm(true);
  };

  const toggleExtra = (rt: string) => {
    setSelectedExtras((prev) =>
      prev.includes(rt) ? prev.filter((x) => x !== rt) : [...prev, rt],
    );
  };

  const save = async () => {
    setBusy(true);
    setError(null);
    try {
      const scopes = selectedExtras.map((resource_type) => ({ resource_type }));
      if (editing) {
        await updateAdminGroup(editing.id, {
          name,
          display_name: displayName || name,
          description: description || null,
        });
        await setAdminGroupCorpusScopes(editing.id, scopes);
      } else {
        const created = await createAdminGroup({
          name,
          display_name: displayName || undefined,
          description: description || undefined,
        });
        if (scopes.length) {
          await setAdminGroupCorpusScopes(created.id, scopes);
        }
      }
      setShowForm(false);
      await load();
    } catch (e) {
      setError(e instanceof Error ? e.message : t("admin.saveFailed"));
    } finally {
      setBusy(false);
    }
  };

  const remove = async (g: AdminGroup) => {
    if (!window.confirm(t("admin.confirmDeleteGroup", { name: g.display_name || g.name }))) {
      return;
    }
    try {
      await deleteAdminGroup(g.id);
      await load();
    } catch (e) {
      setError(e instanceof Error ? e.message : t("admin.deleteFailed"));
    }
  };

  const formatScopes = (g: AdminGroup) => {
    const builtins = publicSet();
    const extras = (g.corpus_scopes || []).filter(
      (s) => !builtins.has(s.resource_type) || s.category,
    );
    if (!extras.length) return t("admin.corpusScopesNone");
    return extras
      .map((s) => (s.category ? `${s.resource_type}/${s.category}` : s.resource_type))
      .join(", ");
  };

  return (
    <>
      {error && <div className="admin-banner">{error}</div>}
      <section className="admin-card">
        <div className="admin-section-header">
          <h2 className="admin-section-title">{t("admin.navGroups")}</h2>
          <button type="button" className="admin-btn" onClick={openCreate}>
            {t("admin.createGroup")}
          </button>
        </div>
        <p className="admin-subtitle" style={{ marginTop: 0 }}>
          {t("admin.groupsHint")}
        </p>
        <div className="admin-table-wrap">
          <table className="admin-table">
            <thead>
              <tr>
                <th>{t("admin.colGroup")}</th>
                <th>{t("admin.colGroupName")}</th>
                <th>{t("admin.colCorpusScopes")}</th>
                <th>{t("admin.colMembers")}</th>
                <th>{t("admin.colActions")}</th>
              </tr>
            </thead>
            <tbody>
              {groups.length === 0 ? (
                <tr>
                  <td colSpan={5} className="muted">
                    {t("admin.noGroups")}
                  </td>
                </tr>
              ) : (
                groups.map((g) => (
                  <tr key={g.id}>
                    <td>
                      <strong>{g.display_name}</strong>
                      {g.description ? (
                        <>
                          <br />
                          <span className="muted">{g.description}</span>
                        </>
                      ) : null}
                    </td>
                    <td>
                      <code>{g.name}</code>
                    </td>
                    <td>
                      <span className="muted">{formatScopes(g)}</span>
                    </td>
                    <td>{g.member_count ?? 0}</td>
                    <td>
                      <div className="admin-actions">
                        <button type="button" className="admin-action-btn" onClick={() => openEdit(g)}>
                          {t("common.edit")}
                        </button>
                        <button
                          type="button"
                          className="admin-action-btn danger"
                          onClick={() => void remove(g)}
                        >
                          {t("common.delete")}
                        </button>
                      </div>
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </section>

      {showForm && (
        <div className="admin-modal-backdrop" onClick={() => setShowForm(false)}>
          <div className="admin-modal" onClick={(e) => e.stopPropagation()} role="dialog">
            <h2>{editing ? t("admin.formEditGroup") : t("admin.formCreateGroup")}</h2>
            <div className="admin-field">
              <label>{t("admin.colGroupName")}</label>
              <input
                className="admin-input"
                value={name}
                onChange={(e) => setName(e.target.value.toLowerCase())}
                placeholder={t("admin.groupNamePlaceholder")}
                autoComplete="off"
              />
              <span className="admin-subtitle" style={{ display: "block", marginTop: 6 }}>
                {t("admin.groupNameHint")}
              </span>
            </div>
            <div className="admin-field">
              <label>{t("admin.groupDisplayName")}</label>
              <input
                className="admin-input"
                value={displayName}
                onChange={(e) => setDisplayName(e.target.value)}
                placeholder={t("admin.groupDisplayPlaceholder")}
              />
            </div>
            <div className="admin-field">
              <label>{t("admin.groupDescription")}</label>
              <textarea
                className="admin-input"
                rows={3}
                value={description}
                onChange={(e) => setDescription(e.target.value)}
              />
            </div>
            <div className="admin-field">
              <label>{t("admin.corpusScopesLabel")}</label>
              <p className="admin-subtitle" style={{ marginTop: 0 }}>
                {t("admin.corpusScopesHint")}
              </p>
              <div style={{ display: "flex", flexDirection: "column", gap: 10, marginTop: 6 }}>
                <div>
                  <span className="admin-subtitle" style={{ display: "block", marginBottom: 6 }}>
                    {t("admin.corpusScopesPublic")}
                  </span>
                  <div style={{ display: "flex", flexWrap: "wrap", gap: 12 }}>
                    {publicBuiltins.map((rt) => (
                      <label
                        key={rt}
                        className="admin-check disabled"
                        style={{ display: "flex", alignItems: "center", gap: 6, opacity: 0.85 }}
                      >
                        <input type="checkbox" checked disabled readOnly />
                        {rt}
                      </label>
                    ))}
                  </div>
                </div>
                {extraTypes.length > 0 ? (
                  <div>
                    <span className="admin-subtitle" style={{ display: "block", marginBottom: 6 }}>
                      {t("admin.corpusScopesExtra")}
                    </span>
                    <div style={{ display: "flex", flexWrap: "wrap", gap: 12 }}>
                      {extraTypes.map((rt) => (
                        <label key={rt} style={{ display: "flex", alignItems: "center", gap: 6 }}>
                          <input
                            type="checkbox"
                            checked={selectedExtras.includes(rt)}
                            onChange={() => toggleExtra(rt)}
                          />
                          {rt}
                        </label>
                      ))}
                    </div>
                  </div>
                ) : null}
              </div>
            </div>
            <div className="admin-modal-actions">
              <button type="button" className="admin-btn secondary" onClick={() => setShowForm(false)}>
                {t("common.cancel")}
              </button>
              <button type="button" className="admin-btn" disabled={busy || !name.trim()} onClick={() => void save()}>
                {t("common.save")}
              </button>
            </div>
          </div>
        </div>
      )}
    </>
  );
}
