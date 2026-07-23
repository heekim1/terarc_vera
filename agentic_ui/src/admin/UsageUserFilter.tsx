import { useCallback, useEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { fetchAdminUser, fetchAdminUsers, type AdminUser } from "./adminApi";

function userLabel(user: AdminUser): string {
  return user.display_name || user.email || user.id;
}

type Props = {
  value: string;
  onChange: (userId: string) => void;
};

export default function UsageUserFilter({ value, onChange }: Props) {
  const { t } = useTranslation();
  const [query, setQuery] = useState("");
  const [results, setResults] = useState<AdminUser[]>([]);
  const [open, setOpen] = useState(false);
  const [loading, setLoading] = useState(false);
  const [selectedLabel, setSelectedLabel] = useState("");
  const rootRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!value) {
      setSelectedLabel("");
      return;
    }
    let cancelled = false;
    void fetchAdminUser(value)
      .then((user) => {
        if (!cancelled) setSelectedLabel(userLabel(user));
      })
      .catch(() => {
        if (!cancelled) setSelectedLabel(value);
      });
    return () => {
      cancelled = true;
    };
  }, [value]);

  useEffect(() => {
    const onDocClick = (event: MouseEvent) => {
      if (!rootRef.current?.contains(event.target as Node)) {
        setOpen(false);
      }
    };
    document.addEventListener("mousedown", onDocClick);
    return () => document.removeEventListener("mousedown", onDocClick);
  }, []);

  const runSearch = useCallback(async (term: string) => {
    const q = term.trim();
    if (q.length < 2) {
      setResults([]);
      return;
    }
    setLoading(true);
    try {
      const data = await fetchAdminUsers({ search: q, limit: 20 });
      setResults(data.items);
    } catch {
      setResults([]);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    if (!open) return;
    const timer = window.setTimeout(() => {
      void runSearch(query);
    }, 250);
    return () => window.clearTimeout(timer);
  }, [query, open, runSearch]);

  const selectUser = (user: AdminUser) => {
    setSelectedLabel(userLabel(user));
    setQuery("");
    setResults([]);
    setOpen(false);
    onChange(user.id);
  };

  const clearSelection = () => {
    setSelectedLabel("");
    setQuery("");
    setResults([]);
    setOpen(false);
    onChange("");
  };

  if (value && selectedLabel) {
    return (
      <div className="usage-user-filter">
        <span className="usage-user-filter-chip">
          {selectedLabel}
          <button
            type="button"
            className="usage-user-filter-clear"
            onClick={clearSelection}
            aria-label={t("admin.clearUserFilter")}
          >
            ×
          </button>
        </span>
      </div>
    );
  }

  return (
    <div className="usage-user-filter" ref={rootRef}>
      <input
        className="admin-input usage-user-filter-input"
        type="search"
        placeholder={t("admin.filterPlaceholder")}
        value={query}
        onChange={(e) => {
          setQuery(e.target.value);
          setOpen(true);
        }}
        onFocus={() => setOpen(true)}
        aria-expanded={open}
        aria-controls="usage-user-filter-list"
      />
      {open && query.trim().length >= 2 && (
        <div id="usage-user-filter-list" className="usage-user-filter-menu" role="listbox">
          {loading && <div className="usage-user-filter-empty">{t("admin.searching")}</div>}
          {!loading && results.length === 0 && (
            <div className="usage-user-filter-empty">{t("admin.noUsersFound")}</div>
          )}
          {!loading &&
            results.map((user) => (
              <button
                key={user.id}
                type="button"
                className="usage-user-filter-option"
                role="option"
                onClick={() => selectUser(user)}
              >
                <strong>{user.display_name || user.email || user.id}</strong>
                {user.email && user.display_name ? (
                  <span className="usage-user-filter-option-sub">{user.email}</span>
                ) : null}
              </button>
            ))}
        </div>
      )}
    </div>
  );
}
