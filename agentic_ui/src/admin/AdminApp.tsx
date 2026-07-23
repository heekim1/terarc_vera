import { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import AdminDashboard from "./AdminDashboard";
import AdminLoginPage from "./AdminLoginPage";
import { getAdminUser, isAdminOrCurator, isAdminSessionPresent } from "./adminSession";

function adminPath(): string {
  return window.location.pathname.replace(/\/+$/, "") || "/";
}

export default function AdminApp() {
  const { t } = useTranslation();
  const [ready, setReady] = useState(false);
  const [authed, setAuthed] = useState(false);

  const syncRoute = () => {
    const path = adminPath();
    const hasSession = isAdminSessionPresent() && isAdminOrCurator(getAdminUser());

    if (path === "/admin") {
      if (hasSession) {
        window.history.replaceState({}, "", "/admin/dashboard");
        setAuthed(true);
      } else {
        setAuthed(false);
      }
    } else if (path.startsWith("/admin/dashboard")) {
      if (!hasSession) {
        window.history.replaceState({}, "", "/admin");
        setAuthed(false);
      } else {
        setAuthed(true);
      }
    } else {
      setAuthed(!!hasSession);
    }
    setReady(true);
  };

  useEffect(() => {
    syncRoute();
    const onPop = () => syncRoute();
    window.addEventListener("popstate", onPop);
    return () => window.removeEventListener("popstate", onPop);
  }, []);

  const onLoginSuccess = () => {
    window.history.pushState({}, "", "/admin/dashboard");
    setAuthed(true);
  };

  if (!ready) {
    return (
      <div style={{ minHeight: "100vh", display: "flex", alignItems: "center", justifyContent: "center" }}>
        {t("admin.loading")}
      </div>
    );
  }

  if (!authed) {
    return <AdminLoginPage onSuccess={onLoginSuccess} />;
  }

  return <AdminDashboard />;
}
