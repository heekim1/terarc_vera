import i18n from "i18next";
import { initReactI18next } from "react-i18next";
import en from "./locales/en.json";
import ko from "./locales/ko.json";
import zh from "./locales/zh.json";

export const LOCALE_STORAGE_KEY = "predsciquery.locale";
export const SUPPORTED_LOCALES = ["en", "ko", "zh"] as const;
export type AppLocale = (typeof SUPPORTED_LOCALES)[number];

function normalizeLocale(raw: string | null | undefined): AppLocale {
  const value = (raw || "").trim().toLowerCase();
  if (value.startsWith("ko")) return "ko";
  if (value.startsWith("zh")) return "zh";
  if (value.startsWith("en")) return "en";
  return "en";
}

export function detectInitialLocale(): AppLocale {
  if (typeof window !== "undefined") {
    try {
      const stored = localStorage.getItem(LOCALE_STORAGE_KEY);
      if (stored) return normalizeLocale(stored);
    } catch {
      /* ignore */
    }
    return normalizeLocale(navigator.language || (navigator as Navigator & { userLanguage?: string }).userLanguage);
  }
  return "en";
}

export function persistLocale(locale: AppLocale): void {
  try {
    localStorage.setItem(LOCALE_STORAGE_KEY, locale);
  } catch {
    /* ignore */
  }
  if (typeof document !== "undefined") {
    document.documentElement.lang = locale === "zh" ? "zh-CN" : locale;
  }
}

void i18n.use(initReactI18next).init({
  resources: {
    en: { translation: en },
    ko: { translation: ko },
    zh: { translation: zh },
  },
  lng: detectInitialLocale(),
  fallbackLng: "en",
  interpolation: { escapeValue: false },
  returnNull: false,
});

persistLocale(normalizeLocale(i18n.language));

i18n.on("languageChanged", (lng) => {
  persistLocale(normalizeLocale(lng));
});

export function getAppLocale(): AppLocale {
  return normalizeLocale(i18n.language);
}

/** Backend English plan labels → i18n keys under chat.planSteps.* */
const PLAN_STEP_I18N_KEYS: Record<string, string> = {
  "Understand user request": "chat.planSteps.understandUserRequest",
  "Run agent reasoning": "chat.planSteps.runAgentReasoning",
  "Path: Chroma corpus search": "chat.planSteps.pathChromaCorpusSearch",
  "Use tool: Chroma corpus search": "chat.planSteps.useChromaCorpusSearch",
  "Use tool: Catalog SQL query": "chat.planSteps.useCatalogSqlQuery",
  "Use tool: Build chart": "chat.planSteps.useBuildChart",
  "Query catalog (direct SQL)": "chat.planSteps.queryCatalogDirectSql",
  "Build catalog chart": "chat.planSteps.buildCatalogChart",
  "Build attachment chart": "chat.planSteps.buildAttachmentChart",
  "Build message chart": "chat.planSteps.buildMessageChart",
  "Composing final answer from tool results…": "chat.planSteps.composingFinalAnswer",
  // ASCII fallback if ellipsis was normalized
  "Composing final answer from tool results...": "chat.planSteps.composingFinalAnswer",
  "Building sources appendix…": "chat.planSteps.buildingSourcesAppendix",
  "Building sources appendix...": "chat.planSteps.buildingSourcesAppendix",
  "Corpus search fallback (agent skipped Chroma corpus search)": "chat.planSteps.corpusSearchFallback",
  "Corpus search fallback (agent skipped chroma_corpus_search)": "chat.planSteps.corpusSearchFallback",
  "Summarize attachment": "chat.planSteps.summarizeAttachment",
  "Synthesize final response": "chat.planSteps.synthesizeFinalResponse",
  "Saving response": "chat.planSteps.savingResponse",
};

/** Translate backend plan/progress step labels; unknown steps pass through. */
export function translatePlanStep(step: string): string {
  const raw = (step || "").trim();
  if (!raw) return raw;
  const key = PLAN_STEP_I18N_KEYS[raw];
  return key ? i18n.t(key) : raw;
}

export default i18n;
