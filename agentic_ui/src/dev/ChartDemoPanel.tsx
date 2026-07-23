import { useMemo, useState } from "react";
import ChatMessage from "../components/ChatMessage";
import {
  CHART_DEMO_KEYS,
  CHART_UPLOAD_FIXTURES,
  chartDemoMessage,
  type ChartFixtureKey,
} from "./chartFixtures";

const LABELS: Record<ChartFixtureKey, string> = {
  all: "All chart types",
  bar: "Bar chart",
  pie: "Pie chart",
  line: "Line chart",
};

export default function ChartDemoPanel() {
  const [fixture, setFixture] = useState<ChartFixtureKey>("all");
  const [bubbleMaxWidth, setBubbleMaxWidth] = useState(90);
  const message = useMemo(() => chartDemoMessage(fixture), [fixture]);

  return (
    <div className="chart-demo-panel">
      <div className="chart-demo-toolbar">
        <strong>Chart UI demo</strong>
        <span className="chart-demo-hint">Dev preview — add <code>?chartDemo=1</code> to the URL</span>
        <label className="chart-demo-width">
          Reply width
          <input
            type="range"
            min={50}
            max={100}
            step={5}
            value={bubbleMaxWidth}
            onChange={(e) => setBubbleMaxWidth(Number(e.target.value))}
          />
          {bubbleMaxWidth}%
        </label>
        <div className="chart-demo-tabs">
          {CHART_DEMO_KEYS.map((key) => (
            <button
              key={key}
              type="button"
              className={fixture === key ? "chart-demo-tab active" : "chart-demo-tab"}
              onClick={() => setFixture(key)}
            >
              {LABELS[key]}
            </button>
          ))}
        </div>
      </div>

      <div className="chart-demo-messages">
        <ChatMessage message={message} bubbleMaxWidth={bubbleMaxWidth} />
      </div>

      <section className="chart-demo-uploads">
        <h3>Upload fixtures (attach in chat)</h3>
        <p>Files live in <code>test_data/charts/</code> in the repo.</p>
        <ul>
          {CHART_UPLOAD_FIXTURES.map(({ file, prompt }) => (
            <li key={file}>
              <strong>{file}</strong> — try: <em>{prompt}</em>
            </li>
          ))}
        </ul>
      </section>
    </div>
  );
}
