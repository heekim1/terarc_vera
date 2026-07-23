import type { Message } from "../components/ChatMessage";
import specs from "./chart_specs.json";
import sampleMarkdown from "./sample_assistant_message.md?raw";

export type ChartFixtureKey = "bar" | "pie" | "line" | "all";

function fence(spec: object): string {
  return "```chart\n" + JSON.stringify(spec, null, 2) + "\n```";
}

function messageFromSpec(key: ChartFixtureKey, content: string): Message {
  return {
    id: `chart-demo-${key}`,
    role: "assistant",
    content,
    timestamp: new Date(),
    modelLabel: "Chart demo",
  };
}

export function chartDemoMessage(key: ChartFixtureKey): Message {
  if (key === "all") {
    return messageFromSpec("all", sampleMarkdown.trim());
  }
  const spec = specs[key as keyof typeof specs];
  const table =
    key === "bar"
      ? "| label | count |\n|---|---|\n| Publication | 42 |\n| Poster | 28 |\n| Flyer | 9 |\n| Guideline | 6 |"
      : key === "pie"
        ? "| label | value |\n|---|---|\n| Literature Synthesis | 2100 |\n| Clinical Trial Match | 1200 |\n| PDF Report Gen | 600 |\n| CRM Account Sync | 300 |"
        : "| label | value |\n|---|---|\n| Week 1 | 140 |\n| Week 2 | 290 |\n| Week 3 | 480 |\n| Week 4 | 650 |";
  const content = `Here is a **${spec.title}** (UI fixture).\n\n${fence(spec)}\n\n${table}`;
  return messageFromSpec(key, content);
}

export const CHART_DEMO_KEYS: ChartFixtureKey[] = ["all", "bar", "pie", "line"];

export const CHART_UPLOAD_FIXTURES = [
  {
    file: "query_categories.csv",
    prompt: "create a pie chart from this file",
  },
  {
    file: "weekly_active_users.csv",
    prompt: "line chart of active users by week",
  },
  {
    file: "pipeline_report.txt",
    prompt: "pie chart of query categories",
  },
  {
    file: "metrics.log",
    prompt: "create multiple charts",
  },
] as const;
