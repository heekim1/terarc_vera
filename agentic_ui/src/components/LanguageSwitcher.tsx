import { useTranslation } from "react-i18next";
import { SUPPORTED_LOCALES, type AppLocale, getAppLocale } from "../i18n";
import "./LanguageSwitcher.css";

type Props = {
  className?: string;
  compact?: boolean;
};

export default function LanguageSwitcher({ className = "", compact = false }: Props) {
  const { t, i18n } = useTranslation();
  const current = getAppLocale();

  const onChange = (next: AppLocale) => {
    void i18n.changeLanguage(next);
  };

  return (
    <label className={`lang-switcher ${compact ? "lang-switcher--compact" : ""} ${className}`.trim()}>
      {!compact && <span className="lang-switcher-label">{t("language.label")}</span>}
      <select
        className="lang-switcher-select"
        value={current}
        aria-label={t("language.label")}
        onChange={(e) => onChange(e.target.value as AppLocale)}
      >
        {SUPPORTED_LOCALES.map((code) => (
          <option key={code} value={code}>
            {t(`language.${code}`)}
          </option>
        ))}
      </select>
    </label>
  );
}
