import { useState } from "react";
import { useTranslation } from "react-i18next";
import LanguageSwitcher from "../components/LanguageSwitcher";
import { adminLogin } from "./adminApi";
import "./adminTheme.css";

type Props = {
  onSuccess: () => void;
};

export default function AdminLoginPage({ onSuccess }: Props) {
  const { t } = useTranslation();
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const onSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      await adminLogin(email, password);
      onSuccess();
    } catch (err) {
      setError(err instanceof Error ? err.message : t("admin.loginFailed"));
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="admin-root admin-login-page">
      <div className="admin-login-card">
        <LanguageSwitcher className="lang-switcher--light" />
        <h1>{t("admin.loginTitle")}</h1>
        <p className="admin-subtitle">{t("admin.loginSubtitle")}</p>
        <form onSubmit={(e) => void onSubmit(e)}>
          <div className="admin-field">
            <label htmlFor="admin-email">{t("admin.email")}</label>
            <input
              id="admin-email"
              className="admin-input"
              type="email"
              placeholder={t("admin.emailPlaceholder")}
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              required
              autoComplete="username"
            />
          </div>
          <div className="admin-field">
            <label htmlFor="admin-password">{t("admin.password")}</label>
            <input
              id="admin-password"
              className="admin-input"
              type="password"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              required
              autoComplete="current-password"
            />
          </div>
          <button type="submit" disabled={busy} className="admin-btn" style={{ width: "100%" }}>
            {busy ? t("admin.signingIn") : t("admin.signIn")}
          </button>
        </form>
        {error && <div className="admin-banner" style={{ marginTop: 16 }}>{error}</div>}
        <a href="/" className="admin-link" style={{ display: "block", marginTop: 20 }}>
          {t("admin.backToApp")}
        </a>
      </div>
    </div>
  );
}
