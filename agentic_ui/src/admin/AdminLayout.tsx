import type { ReactNode } from "react";
import { useTranslation } from "react-i18next";
import LanguageSwitcher from "../components/LanguageSwitcher";
import "./adminTheme.css";

export type AdminNav = "dashboard" | "users" | "groups" | "usage" | "ingesting";

/** Set true to show Corpus ingest in the admin sidebar. */
export const ADMIN_INGESTING_NAV_ENABLED = true;

type Props = {
  nav: AdminNav;
  onNav: (nav: AdminNav) => void;
  title: string;
  subtitle: string;
  adminEmail?: string | null;
  onLogout: () => void;
  headerAction?: ReactNode;
  curatorOnly?: boolean;
  children: ReactNode;
};

export default function AdminLayout({
  nav,
  onNav,
  title,
  subtitle,
  adminEmail,
  onLogout,
  headerAction,
  curatorOnly = false,
  children,
}: Props) {
  const { t } = useTranslation();
  return (
    <div className="admin-root">
      <div className="admin-app">
        <aside className="admin-aside">
          <div className="admin-brand">{t("admin.brand")}</div>
          <div className="admin-brand-sub">
            {curatorOnly ? t("admin.brandSubIngest") : t("admin.brandSubPlatform")}
          </div>

          {!curatorOnly && (
            <>
              <div className="admin-nav-section">{t("admin.navManage")}</div>
              <NavButton label={t("admin.navDashboard")} active={nav === "dashboard"} onClick={() => onNav("dashboard")} />
              <NavButton label={t("admin.navUsers")} active={nav === "users"} onClick={() => onNav("users")} />
              <NavButton label={t("admin.navGroups")} active={nav === "groups"} onClick={() => onNav("groups")} />
              <NavButton label={t("admin.navUsage")} active={nav === "usage"} onClick={() => onNav("usage")} />
            </>
          )}
          {ADMIN_INGESTING_NAV_ENABLED && (
            <>
              {curatorOnly && <div className="admin-nav-section">{t("admin.navCorpus")}</div>}
              <NavButton label={t("admin.navIngesting")} active={nav === "ingesting"} onClick={() => onNav("ingesting")} />
            </>
          )}

          <div className="admin-aside-footer">
            {adminEmail && <div className="admin-aside-user">{adminEmail}</div>}
            <button type="button" className="admin-nav-item" onClick={onLogout}>
              {t("admin.signOut")}
            </button>
            <a href="/" className="admin-link" style={{ display: "block", marginTop: 12, paddingLeft: 14 }}>
              {t("admin.backToApp")}
            </a>
          </div>
        </aside>

        <main className="admin-main">
          <div className="admin-topbar">
            <div>
              <h1>{title}</h1>
              <div className="admin-subtitle">{subtitle}</div>
            </div>
            {headerAction}
            <LanguageSwitcher className="lang-switcher--light" compact />
          </div>
          {children}
        </main>
      </div>
    </div>
  );
}

function NavButton({
  label,
  active,
  onClick,
}: {
  label: string;
  active: boolean;
  onClick: () => void;
}) {
  return (
    <button type="button" className={`admin-nav-item${active ? " active" : ""}`} onClick={onClick}>
      {label}
    </button>
  );
}
