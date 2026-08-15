import { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { useApiAuth } from "../auth/ApiAuthContext";
import LanguageSwitcher from "./LanguageSwitcher";

type Tab = "work" | "external";

export default function LoginPage() {
  const { t } = useTranslation();
  const {
    loginLocal,
    registerLocal,
    loginWorkMicrosoft,
    loginExternalMicrosoft,
    error,
    clearError,
    loading,
    microsoftAvailable,
  } = useApiAuth();

  const showExternalTab = String(import.meta.env.VITE_SHOW_EXTERNAL_LOGIN ?? "false").toLowerCase() === "true";
  /** Explicit opt-in for self-registration on the Work tab (admin usually creates local users). */
  const allowLocalRegisterOnWork =
    String(import.meta.env.VITE_ALLOW_LOCAL_REGISTER ?? "false").toLowerCase() === "true";
  const [tab, setTab] = useState<Tab>("work");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [displayName, setDisplayName] = useState("");
  const [isRegister, setIsRegister] = useState(false);
  const [busy, setBusy] = useState(false);
  const [localError, setLocalError] = useState<string | null>(null);

  const allowRegister = tab === "external" || allowLocalRegisterOnWork;

  useEffect(() => {
    if (!showExternalTab && tab === "external") {
      setTab("work");
    }
  }, [showExternalTab, tab]);

  useEffect(() => {
    if (!allowRegister && isRegister) {
      setIsRegister(false);
    }
  }, [allowRegister, isRegister]);

  const onSubmitLocal = async (e: React.FormEvent) => {
    e.preventDefault();
    setBusy(true);
    setLocalError(null);
    clearError();
    try {
      if (isRegister && allowRegister) {
        await registerLocal(email, password, displayName || undefined);
      } else {
        await loginLocal(email, password);
      }
    } catch (err) {
      setLocalError(err instanceof Error ? err.message : t("login.requestFailed"));
    } finally {
      setBusy(false);
    }
  };

  const err =
    localError ||
    (error === "session_replaced" ? t("login.sessionReplaced") : error);

  const localForm = (
    <>
      <form onSubmit={(e) => void onSubmitLocal(e)} style={styles.form}>
        {isRegister && allowRegister && (
          <input
            style={styles.input}
            placeholder={t("login.displayName")}
            value={displayName}
            onChange={(e) => setDisplayName(e.target.value)}
            autoComplete="name"
          />
        )}
        <input
          style={styles.input}
          type="email"
          placeholder={t("login.email")}
          value={email}
          onChange={(e) => setEmail(e.target.value)}
          required
          autoComplete="email"
        />
        <input
          style={styles.input}
          type="password"
          placeholder={t("login.password")}
          value={password}
          onChange={(e) => setPassword(e.target.value)}
          required
          minLength={isRegister ? 8 : 1}
          autoComplete={isRegister ? "new-password" : "current-password"}
        />
        <button type="submit" disabled={busy || loading} style={styles.primaryBtn}>
          {busy
            ? t("login.pleaseWait")
            : isRegister
              ? t("login.createAccount")
              : t("login.signInEmail")}
        </button>
      </form>
      {allowRegister ? (
        <button
          type="button"
          style={styles.linkBtn}
          onClick={() => {
            setIsRegister(!isRegister);
            setLocalError(null);
            clearError();
          }}
        >
          {isRegister ? t("login.toggleToSignIn") : t("login.toggleToRegister")}
        </button>
      ) : null}
    </>
  );

  return (
    <div style={styles.container}>
      <CardShell>
        <div style={styles.langRow}>
          <LanguageSwitcher className="lang-switcher--light" />
        </div>
        <div style={styles.brandLockup} aria-label={t("app.brandAria")}>
          <div style={styles.title}>{t("login.title")}</div>
          <div style={styles.titleBy}>{t("login.titleBy")}</div>
        </div>
        <p style={styles.subtitle}>{t("login.subtitle")}</p>

        {showExternalTab && (
          <div style={styles.tabs}>
            <button
              type="button"
              style={{ ...styles.tab, ...(tab === "work" ? styles.tabActive : {}) }}
              onClick={() => setTab("work")}
            >
              {t("login.tabWork")}
            </button>
            <button
              type="button"
              style={{ ...styles.tab, ...(tab === "external" ? styles.tabActive : {}) }}
              onClick={() => setTab("external")}
            >
              {t("login.tabExternal")}
            </button>
          </div>
        )}

        {tab === "work" ? (
          <div style={styles.section}>
            {microsoftAvailable && (
              <>
                <p style={styles.hint}>{t("login.workHint")}</p>
                <button
                  type="button"
                  onClick={() => void loginWorkMicrosoft()}
                  disabled={loading || busy}
                  style={styles.msButton}
                >
                  {t("login.workMicrosoft")}
                </button>

                <div style={styles.dividerRow}>
                  <span style={styles.dividerLine} />
                  <span style={styles.dividerText}>{t("common.or")}</span>
                  <span style={styles.dividerLine} />
                </div>
              </>
            )}

            <p style={styles.hint}>{t("login.localHint")}</p>
            {localForm}
          </div>
        ) : (
          <div style={styles.section}>
            {microsoftAvailable && (
              <>
                <p style={styles.hint}>{t("login.externalHint")}</p>
                <button
                  type="button"
                  onClick={() => void loginExternalMicrosoft()}
                  disabled={loading || busy}
                  style={styles.msButton}
                >
                  {t("login.externalMicrosoft")}
                </button>

                <div style={styles.dividerRow}>
                  <span style={styles.dividerLine} />
                  <span style={styles.dividerText}>{t("common.or")}</span>
                  <span style={styles.dividerLine} />
                </div>
              </>
            )}

            {localForm}
          </div>
        )}

        {err && <p style={styles.error}>{err}</p>}
        <p style={styles.footer}>{t("login.footer")}</p>
      </CardShell>
    </div>
  );
}

function CardShell({ children }: { children: React.ReactNode }) {
  return <div style={styles.card}>{children}</div>;
}

const styles: Record<string, React.CSSProperties> = {
  container: {
    display: "flex",
    alignItems: "center",
    justifyContent: "center",
    minHeight: "100vh",
      background: "#f7f7f9",
    padding: "1rem",
  },
  card: {
    backgroundColor: "#ffffff",
    borderRadius: "16px",
    padding: "2.5rem 2rem",
    maxWidth: "440px",
    width: "100%",
    boxShadow: "0 14px 34px oklch(20% 0.02 264 / 0.12)",
    border: "1px solid oklch(91% 0.005 264)",
    textAlign: "center",
    position: "relative",
  },
  langRow: {
    display: "flex",
    justifyContent: "flex-end",
    marginBottom: "0.5rem",
  },
  logoIcon: { fontSize: "3rem", marginBottom: "0.25rem" },
  brandLockup: {
    display: "flex",
    flexDirection: "column",
    alignItems: "center",
    gap: "2px",
    marginBottom: "0.35rem",
  },
  title: {
    fontSize: "1.85rem",
    fontWeight: 700,
    color: "#1a1a2e",
    margin: 0,
    letterSpacing: "-0.01em",
    lineHeight: 1.1,
  },
  titleBy: {
    fontSize: "0.85rem",
    fontWeight: 500,
    color: "#667085",
    margin: 0,
  },
  subtitle: { fontSize: "0.9rem", color: "#666", margin: "0 0 1.25rem 0" },
  tabs: { display: "flex", gap: "0.5rem", marginBottom: "1.25rem" },
  tab: {
    flex: 1,
    padding: "8px 12px",
    border: "1px solid #ddd",
    borderRadius: "8px",
    background: "#f5f5f5",
    cursor: "pointer",
    fontWeight: 600,
    fontSize: "0.85rem",
  },
  tabActive: { background: "#4152b3", color: "#fff", borderColor: "#4152b3" },
  section: { display: "flex", flexDirection: "column", gap: "0.75rem", textAlign: "left" },
  hint: { fontSize: "0.82rem", color: "#666", margin: 0 },
  msButton: {
    display: "flex",
    alignItems: "center",
    justifyContent: "center",
    padding: "12px 20px",
    fontSize: "0.95rem",
    fontWeight: 600,
    color: "#3c4043",
    backgroundColor: "#fff",
    border: "1px solid #dadce0",
    borderRadius: "8px",
    cursor: "pointer",
    width: "100%",
  },
  dividerRow: { display: "flex", alignItems: "center", gap: "0.75rem", margin: "0.5rem 0" },
  dividerLine: { flex: 1, height: "1px", background: "#e0e0e0" },
  dividerText: { fontSize: "0.75rem", color: "#999" },
  form: { display: "flex", flexDirection: "column", gap: "0.5rem" },
  input: {
    padding: "10px 12px",
    borderRadius: "8px",
    border: "1px solid #ccc",
    fontSize: "0.9rem",
  },
  primaryBtn: {
    padding: "12px",
    borderRadius: "8px",
    border: "none",
    background: "#4152b3",
    color: "#fff",
    fontWeight: 600,
    cursor: "pointer",
    marginTop: "0.25rem",
  },
  linkBtn: {
    background: "none",
    border: "none",
    color: "#4152b3",
    fontSize: "0.85rem",
    cursor: "pointer",
    textAlign: "center",
    padding: "0.5rem",
  },
  error: { color: "#c62828", fontSize: "0.85rem", marginTop: "1rem", marginBottom: 0 },
  footer: { fontSize: "0.72rem", color: "#aaa", marginTop: "1.5rem", marginBottom: 0 },
};
