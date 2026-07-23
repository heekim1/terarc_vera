import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { useTranslation } from "react-i18next";
import { useApiAuth } from "../auth/ApiAuthContext";
import UsageDashboard, { type UsageRangePreset } from "./UsageDashboard";
import { fetchUsageDashboard } from "../services/api";
import "./userProfile.css";

const USAGE_POPUP_MAX_WIDTH = 760;

type PopupPosition = {
  top: number;
  left: number;
  width: number;
  maxHeight: number;
};

type MenuPosition = {
  top: number;
  left: number;
  width: number;
};

function getUserInitials(displayName: string | null, email: string | null): string {
  const name = (displayName || "").trim();
  if (name) {
    const parts = name.split(/\s+/).filter(Boolean);
    if (parts.length >= 2) {
      return (parts[0][0] + parts[parts.length - 1][0]).toUpperCase();
    }
    if (parts.length === 1 && parts[0].length >= 2) {
      return parts[0].slice(0, 2).toUpperCase();
    }
    if (parts.length === 1) {
      return parts[0][0].toUpperCase();
    }
  }
  const mail = (email || "").trim();
  if (mail) return mail.charAt(0).toUpperCase();
  return "U";
}

function getDisplayName(
  displayName: string | null,
  email: string | null,
  fallback: string,
): string {
  return (displayName || "").trim() || (email || "").trim() || fallback;
}

function computeMenuPosition(anchor: DOMRect, panelHeight: number): MenuPosition {
  const margin = 12;
  const gap = 6;
  const width = 220;
  let top = anchor.bottom + gap;
  let left = anchor.right - width;

  if (top + panelHeight > window.innerHeight - margin) {
    top = anchor.top - panelHeight - gap;
  }

  left = Math.max(margin, Math.min(left, window.innerWidth - width - margin));
  top = Math.max(margin, top);
  return { top, left, width };
}

function computePopupPosition(anchor: DOMRect): PopupPosition {
  const margin = 12;
  const gap = 8;
  const top = anchor.bottom + gap;
  const width = Math.min(USAGE_POPUP_MAX_WIDTH, window.innerWidth - margin * 2);
  let left = anchor.right - width;
  left = Math.max(margin, Math.min(left, window.innerWidth - width - margin));
  const maxHeight = Math.max(280, window.innerHeight - top - margin);
  return { top, left, width, maxHeight };
}

export default function UserProfile() {
  const { t } = useTranslation();
  const { user, logout } = useApiAuth();
  const [menuOpen, setMenuOpen] = useState(false);
  const [usageOpen, setUsageOpen] = useState(false);
  const [menuPos, setMenuPos] = useState<MenuPosition | null>(null);
  const [popupPos, setPopupPos] = useState<PopupPosition | null>(null);

  const triggerRef = useRef<HTMLButtonElement>(null);
  const menuRef = useRef<HTMLDivElement>(null);
  const popupRef = useRef<HTMLDivElement>(null);

  const loadUsage = useCallback(
    (range: UsageRangePreset) => fetchUsageDashboard(range),
    [],
  );

  const updateMenuPosition = useCallback(() => {
    const btn = triggerRef.current;
    if (!btn) return;
    const panelHeight = menuRef.current?.offsetHeight ?? 168;
    setMenuPos(computeMenuPosition(btn.getBoundingClientRect(), panelHeight));
  }, []);

  const updatePopupPosition = useCallback(() => {
    const btn = triggerRef.current;
    if (!btn) return;
    setPopupPos(computePopupPosition(btn.getBoundingClientRect()));
  }, []);

  useLayoutEffect(() => {
    if (!menuOpen) {
      setMenuPos(null);
      return;
    }
    updateMenuPosition();
  }, [menuOpen, updateMenuPosition]);

  useLayoutEffect(() => {
    if (!usageOpen) {
      setPopupPos(null);
      return;
    }
    updatePopupPosition();
  }, [usageOpen, updatePopupPosition]);

  useEffect(() => {
    if (!menuOpen) return;

    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") setMenuOpen(false);
    };
    const onReposition = () => updateMenuPosition();
    const onPointerDown = (event: MouseEvent) => {
      const target = event.target as Node;
      if (triggerRef.current?.contains(target)) return;
      if (menuRef.current?.contains(target)) return;
      setMenuOpen(false);
    };

    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("resize", onReposition);
    window.addEventListener("scroll", onReposition, true);
    document.addEventListener("mousedown", onPointerDown);

    return () => {
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("resize", onReposition);
      window.removeEventListener("scroll", onReposition, true);
      document.removeEventListener("mousedown", onPointerDown);
    };
  }, [menuOpen, updateMenuPosition]);

  useEffect(() => {
    if (!usageOpen) return;

    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") setUsageOpen(false);
    };
    const onReposition = () => updatePopupPosition();
    const onPointerDown = (event: MouseEvent) => {
      const target = event.target as Node;
      if (triggerRef.current?.contains(target)) return;
      if (popupRef.current?.contains(target)) return;
      setUsageOpen(false);
    };

    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("resize", onReposition);
    window.addEventListener("scroll", onReposition, true);
    document.addEventListener("mousedown", onPointerDown);

    return () => {
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("resize", onReposition);
      window.removeEventListener("scroll", onReposition, true);
      document.removeEventListener("mousedown", onPointerDown);
    };
  }, [usageOpen, updatePopupPosition]);

  if (!user) return null;

  const fullName = getDisplayName(user.display_name, user.email, t("profile.fallbackName"));
  const initials = getUserInitials(user.display_name, user.email);

  const accountMenu =
    menuOpen && menuPos
      ? createPortal(
          <div
            ref={menuRef}
            className="user-profile-menu"
            role="menu"
            style={{
              top: menuPos.top,
              left: menuPos.left,
              width: menuPos.width,
            }}
          >
            <div className="user-profile-menu-header">
              <span className="user-profile-menu-name">{fullName}</span>
              {user.email ? <span className="user-profile-menu-email">{user.email}</span> : null}
            </div>
            <div className="user-profile-menu-divider" />
            <button
              type="button"
              className="user-profile-menu-item"
              role="menuitem"
              onClick={() => {
                setMenuOpen(false);
                setUsageOpen(true);
              }}
            >
              {t("profile.usage")}
            </button>
            <button
              type="button"
              className="user-profile-menu-item user-profile-menu-item--danger"
              role="menuitem"
              onClick={() => {
                setMenuOpen(false);
                void logout();
              }}
            >
              {t("profile.signOut")}
            </button>
          </div>,
          document.body,
        )
      : null;

  const usagePopup =
    usageOpen && popupPos
      ? createPortal(
          <>
            <div
              className="user-profile-usage-backdrop"
              aria-hidden
              onClick={() => setUsageOpen(false)}
            />
            <div
              ref={popupRef}
              className="user-profile-usage-popup"
              role="dialog"
              aria-labelledby="usage-popup-title"
              style={{
                top: popupPos.top,
                left: popupPos.left,
                width: popupPos.width,
                maxHeight: popupPos.maxHeight,
              }}
            >
              <div className="user-profile-usage-popup-header">
                <h2 id="usage-popup-title" className="user-profile-usage-popup-title">
                  {t("profile.yourUsage")}
                </h2>
                <button
                  type="button"
                  className="user-profile-usage-close"
                  onClick={() => setUsageOpen(false)}
                  aria-label={t("profile.closeUsage")}
                >
                  ×
                </button>
              </div>
              <UsageDashboard fetchData={loadUsage} variant="app" />
            </div>
          </>,
          document.body,
        )
      : null;

  return (
    <>
      <button
        ref={triggerRef}
        type="button"
        className={`user-profile-trigger${menuOpen ? " active" : ""}`}
        onClick={() => setMenuOpen((open) => !open)}
        aria-expanded={menuOpen}
        aria-haspopup="menu"
        aria-label={t("profile.menuAria", { name: fullName })}
        title={fullName}
      >
        <span className="user-profile-avatar">{initials}</span>
      </button>
      {accountMenu}
      {usagePopup}
    </>
  );
}
