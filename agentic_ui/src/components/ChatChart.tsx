export type ChartPoint = {
  label: string;
  value: number;
  sources?: Array<{ file?: string; quote?: string; page?: number }>;
};

export type ChartSpec = {
  type: "bar" | "pie" | "line";
  title: string;
  data: ChartPoint[];
  x_key?: string;
  y_key?: string;
  unit?: string;
  confidence?: string;
  notes?: string[] | string;
  caveats?: string[];
  mode?: string;
};

const PALETTE = [
  "#4152b3",
  "#0d9488",
  "#d97706",
  "#db2777",
  "#2563eb",
  "#059669",
  "#7c3aed",
  "#ea580c",
  "#0891b2",
  "#4f46e5",
  "#be123c",
  "#64748b",
];

function formatValue(n: number): string {
  if (!Number.isFinite(n)) return String(n);
  if (Math.abs(n) >= 1000) return n.toLocaleString(undefined, { maximumFractionDigits: 1 });
  if (Number.isInteger(n)) return String(n);
  return n.toLocaleString(undefined, { maximumFractionDigits: 3 });
}

function parseChartSpec(raw: unknown): ChartSpec | null {
  if (!raw || typeof raw !== "object") return null;
  const obj = raw as Record<string, unknown>;
  const inner =
    (obj.data
      ? obj
      : (obj.chart as Record<string, unknown> | undefined) || obj) || obj;
  if (!inner || typeof inner !== "object") return null;
  let type = String((inner as ChartSpec).type || "bar").toLowerCase();
  if (type === "donut" || type === "doughnut") type = "pie";
  if (type !== "bar" && type !== "pie" && type !== "line") type = "bar";
  const dataIn = (inner as { data?: unknown }).data;
  if (!Array.isArray(dataIn) || dataIn.length === 0) return null;

  const data: ChartPoint[] = [];
  const pushPoint = (labelRaw: unknown, valueRaw: unknown, sources?: ChartPoint["sources"]) => {
    const label = String(labelRaw ?? "").trim() || "(blank)";
    const value =
      typeof valueRaw === "number"
        ? valueRaw
        : Number(String(valueRaw ?? "").replace(/,/g, "").replace(/%/g, ""));
    if (!Number.isFinite(value)) return;
    data.push({ label, value, sources });
  };

  for (const row of dataIn) {
    if (!row || typeof row !== "object") continue;
    const r = row as Record<string, unknown>;
    // Nested LLM shape: { label, value: [{x,y}, ...] }
    if (Array.isArray(r.value)) {
      for (const pt of r.value) {
        if (!pt || typeof pt !== "object") continue;
        const p = pt as Record<string, unknown>;
        pushPoint(
          p.x ?? p.label ?? p.name,
          p.y ?? p.value,
          Array.isArray(p.sources) ? (p.sources as ChartPoint["sources"]) : undefined,
        );
      }
      continue;
    }
    pushPoint(
      r.label ?? r.x ?? r.name ?? r.key ?? r.category,
      r.value ?? r.y ?? r.count ?? r.n,
      Array.isArray(r.sources) ? (r.sources as ChartPoint["sources"]) : undefined,
    );
  }
  if (!data.length) return null;
  return {
    type: type as ChartSpec["type"],
    title: String((inner as ChartSpec).title || "Chart"),
    data,
    x_key: (inner as ChartSpec).x_key,
    y_key: (inner as ChartSpec).y_key,
    unit: (inner as ChartSpec).unit,
    confidence: (inner as ChartSpec).confidence,
    notes: (inner as ChartSpec).notes,
    caveats: (inner as ChartSpec).caveats,
    mode: (inner as ChartSpec).mode,
  };
}

export function tryParseChartJson(text: string): ChartSpec | null {
  const trimmed = (text || "").trim();
  if (!trimmed) return null;
  // Tolerate truncated fences / trailing prose after JSON
  const candidates = [trimmed];
  const firstBrace = trimmed.indexOf("{");
  const lastBrace = trimmed.lastIndexOf("}");
  if (firstBrace >= 0 && lastBrace > firstBrace) {
    candidates.push(trimmed.slice(firstBrace, lastBrace + 1));
  }
  for (const c of candidates) {
    try {
      const parsed = parseChartSpec(JSON.parse(c));
      if (parsed) return parsed;
    } catch {
      /* try next */
    }
  }
  return null;
}

function BarChart({ data }: { data: ChartPoint[] }) {
  const max = Math.max(...data.map((d) => Math.abs(d.value)), 1);
  return (
    <div className="chat-chart-bars" role="img" aria-label="Bar chart">
      {data.map((d, i) => (
        <div key={`${d.label}-${i}`} className="chat-chart-bar-row">
          <div className="chat-chart-bar-label" title={d.label}>
            {d.label}
          </div>
          <div className="chat-chart-bar-track">
            <div
              className="chat-chart-bar-fill"
              style={{
                width: `${Math.max(2, (Math.abs(d.value) / max) * 100)}%`,
                background: PALETTE[i % PALETTE.length],
              }}
              title={`${d.label}: ${formatValue(d.value)}`}
            />
          </div>
          <div className="chat-chart-bar-value">{formatValue(d.value)}</div>
        </div>
      ))}
    </div>
  );
}

function PieChart({ data }: { data: ChartPoint[] }) {
  const total = data.reduce((s, d) => s + Math.abs(d.value), 0) || 1;
  const size = 280;
  const cx = size / 2;
  const cy = size / 2;
  const r = 118;
  let angle = -Math.PI / 2;
  const slices: Array<{ path: string; color: string; label: string; value: number; pct: number }> = [];

  data.forEach((d, i) => {
    const frac = Math.abs(d.value) / total;
    const sweep = frac * Math.PI * 2;
    const x1 = cx + r * Math.cos(angle);
    const y1 = cy + r * Math.sin(angle);
    angle += sweep;
    const x2 = cx + r * Math.cos(angle);
    const y2 = cy + r * Math.sin(angle);
    const large = sweep > Math.PI ? 1 : 0;
    const path =
      frac >= 0.999
        ? `M ${cx} ${cy - r} A ${r} ${r} 0 1 1 ${cx - 0.01} ${cy - r} Z`
        : `M ${cx} ${cy} L ${x1} ${y1} A ${r} ${r} 0 ${large} 1 ${x2} ${y2} Z`;
    slices.push({
      path,
      color: PALETTE[i % PALETTE.length],
      label: d.label,
      value: d.value,
      pct: frac * 100,
    });
  });

  return (
    <div className="chat-chart-pie-wrap">
      <ul className="chat-chart-legend chat-chart-legend-pie">
        {slices.map((s, i) => (
          <li key={i}>
            <span className="chat-chart-swatch" style={{ background: s.color }} />
            <span className="chat-chart-legend-label" title={s.label}>
              {s.label}
            </span>
            <span className="chat-chart-legend-value">{Math.round(s.pct)}%</span>
          </li>
        ))}
      </ul>
      <svg
        className="chat-chart-pie-svg"
        viewBox={`0 0 ${size} ${size}`}
        preserveAspectRatio="xMidYMid meet"
        role="img"
        aria-label="Pie chart"
      >
        {slices.map((s, i) => (
          <path key={i} d={s.path} fill={s.color} stroke="rgba(248,250,252,0.92)" strokeWidth={2.5}>
            <title>{`${s.label}: ${formatValue(s.value)} (${s.pct.toFixed(1)}%)`}</title>
          </path>
        ))}
      </svg>
    </div>
  );
}

function LineChart({ data }: { data: ChartPoint[] }) {
  const w = 560;
  const h = 280;
  const padL = 52;
  const padR = 20;
  const padT = 24;
  const padB = 56;
  const values = data.map((d) => d.value);
  const minV = Math.min(...values, 0);
  const maxV = Math.max(...values, 1);
  const span = maxV - minV || 1;
  const innerW = w - padL - padR;
  const innerH = h - padT - padB;
  const pts = data.map((d, i) => {
    const x = padL + (data.length <= 1 ? innerW / 2 : (i / (data.length - 1)) * innerW);
    const y = padT + innerH - ((d.value - minV) / span) * innerH;
    return { x, y, ...d };
  });
  const polyline = pts.map((p) => `${p.x},${p.y}`).join(" ");

  return (
    <div className="chat-chart-line-wrap">
      <svg
        className="chat-chart-line-svg"
        viewBox={`0 0 ${w} ${h}`}
        preserveAspectRatio="xMidYMid meet"
        role="img"
        aria-label="Line chart"
      >
        <line x1={padL} y1={padT} x2={padL} y2={h - padB} stroke="rgba(148,163,184,0.5)" strokeWidth={1.5} />
        <line
          x1={padL}
          y1={h - padB}
          x2={w - padR}
          y2={h - padB}
          stroke="rgba(148,163,184,0.5)"
          strokeWidth={1.5}
        />
        <polyline fill="none" stroke="#4152b3" strokeWidth={3.5} points={polyline} />
        {pts.map((p, i) => (
          <g key={i}>
            <circle cx={p.x} cy={p.y} r={6} fill={PALETTE[i % PALETTE.length]} stroke="#fff" strokeWidth={1.5}>
              <title>{`${p.label}: ${formatValue(p.value)}`}</title>
            </circle>
            <text
              x={p.x}
              y={h - 18}
              textAnchor="middle"
              fill="oklch(35% 0.01 264)"
              fontSize={13}
              fontWeight={600}
            >
              {p.label.length > 12 ? `${p.label.slice(0, 11)}…` : p.label}
            </text>
          </g>
        ))}
        <text x={8} y={padT + 6} fill="oklch(35% 0.01 264)" fontSize={13} fontWeight={600}>
          {formatValue(maxV)}
        </text>
        <text x={8} y={h - padB} fill="oklch(35% 0.01 264)" fontSize={13} fontWeight={600}>
          {formatValue(minV)}
        </text>
      </svg>
      <ul className="chat-chart-legend chat-chart-legend-line">
        {pts.map((p, i) => (
          <li key={i}>
            <span className="chat-chart-swatch" style={{ background: PALETTE[i % PALETTE.length] }} />
            <span className="chat-chart-legend-label" title={p.label}>
              {p.label}
            </span>
            <span className="chat-chart-legend-value">{formatValue(p.value)}</span>
          </li>
        ))}
      </ul>
    </div>
  );
}

export default function ChatChart({ spec }: { spec: ChartSpec }) {
  return (
    <div className="chat-chart">
      <div className="chat-chart-title">{spec.title}</div>
      {spec.type === "pie" ? (
        <PieChart data={spec.data} />
      ) : spec.type === "line" ? (
        <LineChart data={spec.data} />
      ) : (
        <BarChart data={spec.data} />
      )}
      {spec.confidence && spec.confidence !== "parsed" ? (
        <div className="chat-chart-meta">Confidence: {spec.confidence}</div>
      ) : null}
      {Array.isArray(spec.caveats) && spec.caveats.length > 0 ? (
        <div className="chat-chart-meta">{spec.caveats.join(" · ")}</div>
      ) : null}
    </div>
  );
}
