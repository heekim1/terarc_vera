import { useCallback, useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import {
  fetchUserTokens,
  issueUserAccessToken,
  revokeAccessToken,
  revokeAllUserTokens,
  revokeRefreshToken,
  type AdminUser,
  type IssuedAccessToken,
  type TokenRecord,
} from "./adminApi";

type Props = {
  user: AdminUser;
  onClose: () => void;
};

function statusBadge(status: string) {
  if (status === "active") return "success";
  if (status === "revoked") return "danger";
  return "warning";
}

function formatDate(iso: string) {
  try {
    return new Date(iso).toLocaleString();
  } catch {
    return iso;
  }
}

export default function UserTokensPanel({ user, onClose }: Props) {
  const { t } = useTranslation();
  const [error, setError] = useState<string | null>(null);
  const [success, setSuccess] = useState<string | null>(null);
  const [accessTokens, setAccessTokens] = useState<TokenRecord[]>([]);
  const [refreshTokens, setRefreshTokens] = useState<TokenRecord[]>([]);
  const [expiresMinutes, setExpiresMinutes] = useState(60);
  const [label, setLabel] = useState("");
  const [issued, setIssued] = useState<IssuedAccessToken | null>(null);
  const [busy, setBusy] = useState(false);

  const load = useCallback(async () => {
    setError(null);
    const data = await fetchUserTokens(user.id);
    setAccessTokens(data.access_tokens);
    setRefreshTokens(data.refresh_tokens);
  }, [user.id]);

  useEffect(() => {
    void load().catch((e) => setError(e instanceof Error ? e.message : t("admin.tokensLoadFailed")));
  }, [load, t]);

  const issueToken = async () => {
    setBusy(true);
    setError(null);
    setSuccess(null);
    setIssued(null);
    try {
      const result = await issueUserAccessToken(user.id, {
        expires_in_minutes: expiresMinutes,
        label: label.trim() || undefined,
      });
      setIssued(result);
      setSuccess(t("admin.tokenIssued"));
      await load();
    } catch (e) {
      setError(e instanceof Error ? e.message : t("admin.issueFailed"));
    } finally {
      setBusy(false);
    }
  };

  const revokeAccess = async (jti: string) => {
    if (!window.confirm(t("admin.confirmRevokeAccess"))) return;
    try {
      await revokeAccessToken(jti);
      setSuccess(t("admin.tokenRevoked"));
      await load();
    } catch (e) {
      setError(e instanceof Error ? e.message : t("admin.revokeFailed"));
    }
  };

  const revokeRefresh = async (id: string) => {
    if (!window.confirm(t("admin.confirmRevokeRefresh"))) return;
    try {
      await revokeRefreshToken(id);
      setSuccess(t("admin.refreshRevoked"));
      await load();
    } catch (e) {
      setError(e instanceof Error ? e.message : t("admin.revokeFailed"));
    }
  };

  const revokeAll = async () => {
    if (!window.confirm(t("admin.confirmRevokeAll"))) return;
    try {
      await revokeAllUserTokens(user.id);
      setSuccess(t("admin.allRevoked"));
      await load();
    } catch (e) {
      setError(e instanceof Error ? e.message : t("admin.revokeFailed"));
    }
  };

  return (
    <div className="admin-modal-backdrop" onClick={onClose}>
      <div
        className="admin-modal wide"
        onClick={(e) => e.stopPropagation()}
        role="dialog"
        aria-labelledby="tokens-title"
      >
        <div className="admin-section-header">
          <h2 id="tokens-title">{t("admin.tokensTitle", { email: user.email || user.id })}</h2>
          <div className="admin-actions">
            <button type="button" className="admin-btn danger" onClick={() => void revokeAll()}>
              {t("admin.revokeAll")}
            </button>
            <button type="button" className="admin-btn secondary" onClick={onClose}>
              {t("common.close")}
            </button>
          </div>
        </div>

        {error && <div className="admin-banner">{error}</div>}
        {success && <div className="admin-banner success">{success}</div>}

        <section className="admin-card" style={{ marginBottom: 16 }}>
          <h3 className="admin-section-title">{t("admin.issueTitle")}</h3>
          <div className="admin-form-grid">
            <div className="admin-field">
              <label htmlFor="exp-min">{t("admin.expiresMinutes")}</label>
              <input
                id="exp-min"
                className="admin-input"
                type="number"
                min={1}
                max={525600}
                value={expiresMinutes}
                onChange={(e) => setExpiresMinutes(Number(e.target.value))}
              />
            </div>
            <div className="admin-field">
              <label htmlFor="tok-label">{t("admin.labelOptional")}</label>
              <input
                id="tok-label"
                className="admin-input"
                placeholder={t("admin.labelPlaceholder")}
                value={label}
                onChange={(e) => setLabel(e.target.value)}
              />
            </div>
          </div>
          <button type="button" className="admin-btn" disabled={busy} onClick={() => void issueToken()}>
            {busy ? t("admin.issuing") : t("admin.issueToken")}
          </button>
          {issued && (
            <div className="admin-token-preview">
              <strong>{t("admin.expires")}</strong> {formatDate(issued.expires_at)}
              <br />
              <strong>{t("admin.token")}</strong> {issued.access}
            </div>
          )}
        </section>

        <TokenTable
          title={t("admin.accessTokens")}
          rows={accessTokens}
          idKey="jti"
          onRevoke={(row) => row.jti && void revokeAccess(row.jti)}
        />
        <TokenTable
          title={t("admin.refreshSessions")}
          rows={refreshTokens}
          idKey="id"
          onRevoke={(row) => row.id && void revokeRefresh(row.id)}
        />
      </div>
    </div>
  );
}

function TokenTable({
  title,
  rows,
  idKey,
  onRevoke,
}: {
  title: string;
  rows: TokenRecord[];
  idKey: "jti" | "id";
  onRevoke: (row: TokenRecord) => void;
}) {
  const { t } = useTranslation();
  const emDash = t("common.emDash");
  return (
    <section className="admin-card" style={{ marginBottom: 16 }}>
      <h3 className="admin-section-title">{title}</h3>
      <div className="admin-table-wrap">
        <table className="admin-table">
          <thead>
            <tr>
              <th>{t("admin.colId")}</th>
              <th>{t("admin.colStatus")}</th>
              <th>{t("admin.colExpires")}</th>
              <th>{t("admin.colCreated")}</th>
              <th>{t("admin.colLabel")}</th>
              <th>{t("admin.colActions")}</th>
            </tr>
          </thead>
          <tbody>
            {rows.length === 0 ? (
              <tr>
                <td colSpan={6} className="muted">
                  {t("admin.noTokens")}
                </td>
              </tr>
            ) : (
              rows.map((row) => {
                const id = idKey === "jti" ? row.jti : row.id;
                return (
                  <tr key={id || `${row.created_at}-${row.expires_at}`}>
                    <td>
                      <code style={{ fontSize: 11 }}>{id ? `${id.slice(0, 8)}…` : emDash}</code>
                    </td>
                    <td>
                      <span className={`admin-badge ${statusBadge(row.status)}`}>{row.status}</span>
                    </td>
                    <td>{formatDate(row.expires_at)}</td>
                    <td>{formatDate(row.created_at)}</td>
                    <td>{row.label || emDash}</td>
                    <td>
                      {row.status === "active" && id ? (
                        <button type="button" className="admin-action-btn danger" onClick={() => onRevoke(row)}>
                          {t("admin.revoke")}
                        </button>
                      ) : (
                        emDash
                      )}
                    </td>
                  </tr>
                );
              })
            )}
          </tbody>
        </table>
      </div>
    </section>
  );
}
