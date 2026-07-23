import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import "./i18n";
import "./index.css";
import App from "./App.tsx";
import AuthProvider from "./auth/AuthProvider.tsx";
import ApiAuthProvider from "./auth/ApiAuthContext.tsx";
import AdminApp from "./admin/AdminApp.tsx";

function Root() {
  if (window.location.pathname.startsWith("/admin")) {
    return <AdminApp />;
  }
  return (
    <AuthProvider>
      <ApiAuthProvider>
        <App />
      </ApiAuthProvider>
    </AuthProvider>
  );
}

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <Root />
  </StrictMode>,
);
