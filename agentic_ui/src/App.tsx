import { useTranslation } from "react-i18next";
import LoginPage from "./components/LoginPage";
import UserProfile from "./components/UserProfile";
import ChatBox from "./components/ChatBox";
import LanguageSwitcher from "./components/LanguageSwitcher";
import ChartDemoPanel from "./dev/ChartDemoPanel";
import { useApiAuth } from "./auth/ApiAuthContext";
import "./App.css";
import "./dev/chartDemo.css";

function chartDemoEnabled(): boolean {
  if (!import.meta.env.DEV) return false;
  return new URLSearchParams(window.location.search).get("chartDemo") === "1";
}

function App() {
  const { isAuthenticated, loading } = useApiAuth();

  if (loading) {
    return <LoadingView />;
  }

  if (!isAuthenticated) {
    return <LoginPage />;
  }

  return <MainAppView />;
}

function LoadingView() {
  const { t } = useTranslation();
  return (
    <div
      className="app-container"
      style={{ alignItems: "center", justifyContent: "center" }}
    >
      <p style={{ opacity: 0.8 }}>{t("app.loading")}</p>
    </div>
  );
}

function MainAppView() {
  const { t } = useTranslation();
  const showChartDemo = chartDemoEnabled();
  return (
    <div className="app-container">
      <header className="app-header">
        <div className="header-left">
          <div className="header-brand" aria-label={t("app.brandAria")}>
            <span className="header-brand__name">{t("app.brandName")}</span>
            <span className="header-brand__by">{t("app.brandBy")}</span>
          </div>
          {showChartDemo && <span className="chart-demo-badge">Chart demo</span>}
        </div>
        <div className="header-right">
          <LanguageSwitcher compact />
          <UserProfile />
        </div>
      </header>
      {showChartDemo ? <ChartDemoPanel /> : <ChatBox />}
    </div>
  );
}

export default App;
