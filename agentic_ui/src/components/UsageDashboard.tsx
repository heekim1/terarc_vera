import { useCallback, useEffect, useMemo, useState, type ReactNode } from "react";
import { useTranslation } from "react-i18next";
import "./usageDashboard.css";

export type UsageRangePreset = "1d" | "7d" | "30d" | "mtd" | "last_month";

export type UsageTotals = {
  input_tokens: number;
  output_tokens: number;
  total_tokens: number;
  llm_calls: number;
  requests: number;
  estimated_cost_usd?: number | null;
};

export type UsageSeriesPoint = {
  date: string;
  input_tokens: number;
  output_tokens: number;
  total_tokens: number;
  llm_calls: number;
  requests: number;
};

export type UsageByUserRow = {
  user_id: string;
  email: string | null;
  display_name: string | null;
  input_tokens: number;
  output_tokens: number;
  total_tokens: number;
  llm_calls: number;
  requests: number;
};

export type UsageByModelRow = {
  model: string;
  stack_id?: string | null;
  input_tokens: number;
  output_tokens: number;
  total_tokens: number;
  llm_calls: number;
  requests: number;
  estimated_cost_usd?: number | null;
  pricing_input_per_mtok?: number | null;
  pricing_output_per_mtok?: number | null;
  pricing_currency?: string;
};

export type UsageByUserModelRow = UsageByUserRow & UsageByModelRow;

export type UsagePaginated<T> = {
  items: T[];
  total: number;
  limit: number;
  offset: number;
};

export type UsageDashboardPagination = {
  byUserOffset?: number;
  byUserModelsOffset?: number;
  pageSize?: number;
};

export type UsageDashboardData = {
  range: UsageRangePreset;
  range_label: string;
  start: string;
  end: string;
  totals: UsageTotals;
  series: UsageSeriesPoint[];
  by_user?: UsagePaginated<UsageByUserRow>;
  by_model?: UsageByModelRow[];
  by_user_models?: UsagePaginated<UsageByUserModelRow>;
};

const RANGE_OPTION_IDS: UsageRangePreset[] = ["1d", "7d", "30d", "mtd", "last_month"];

const RANGE_LABEL_KEYS: Record<UsageRangePreset, string> = {
  "1d": "usage.range1d",
  "7d": "usage.range7d",
  "30d": "usage.range30d",
  mtd: "usage.rangeMtd",
  last_month: "usage.rangeLastMonth",
};

const DEFAULT_PAGE_SIZE = 15;

function fmt(n: number): string {
  return n.toLocaleString();
}

function fmtUsd(n: number | null | undefined): string {
  if (n == null || Number.isNaN(n)) return "—";
  if (n >= 1) return `$${n.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
  if (n >= 0.01) return `$${n.toFixed(3)}`;
  return `$${n.toFixed(4)}`;
}

function formatDayLabel(date: string): string {
  const d = new Date(`${date}T12:00:00Z`);
  if (Number.isNaN(d.getTime())) return date;
  return d.toLocaleDateString(undefined, { month: "short", day: "numeric", year: "numeric" });
}

function modelLabel(row: { model: string; stack_id?: string | null }): string {
  if (row.stack_id && row.stack_id !== row.model) {
    return `${row.model} (${row.stack_id})`;
  }
  return row.model;
}

function UsageTablePagination({
  total,
  limit,
  offset,
  onPageChange,
}: {
  total: number;
  limit: number;
  offset: number;
  onPageChange: (nextOffset: number) => void;
}) {
  const { t } = useTranslation();
  if (total <= limit) return null;
  const page = Math.floor(offset / limit) + 1;
  const pageCount = Math.max(1, Math.ceil(total / limit));
  const from = total === 0 ? 0 : offset + 1;
  const to = Math.min(offset + limit, total);

  return (
    <div className="usage-table-pagination">
      <span className="usage-dash-muted">
        {t("usage.rangeOf", { from, to, total: fmt(total) })}
      </span>
      <div className="usage-table-pagination-actions">
        <button
          type="button"
          className="usage-page-btn"
          disabled={page <= 1}
          onClick={() => onPageChange(Math.max(0, offset - limit))}
        >
          {t("common.previous")}
        </button>
        <span className="usage-page-indicator">{t("usage.pageOf", { page, total: pageCount })}</span>
        <button
          type="button"
          className="usage-page-btn"
          disabled={page >= pageCount}
          onClick={() => onPageChange(offset + limit)}
        >
          {t("common.next")}
        </button>
      </div>
    </div>
  );
}

function UsageMetricsTable({
  rows,
  columns,
}: {
  rows: Array<Record<string, string | number | null | undefined>>;
  columns: Array<{ key: string; label: string; render?: (row: Record<string, unknown>) => ReactNode }>;
}) {
  return (
    <div className="usage-table-wrap">
      <table className="usage-table">
        <thead>
          <tr>
            {columns.map((col) => (
              <th key={col.key}>{col.label}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, idx) => (
            <tr key={idx}>
              {columns.map((col) => (
                <td key={col.key}>
                  {col.render ? col.render(row as Record<string, unknown>) : String(row[col.key] ?? "—")}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

type Props = {
  fetchData: (
    range: UsageRangePreset,
    pagination?: UsageDashboardPagination,
  ) => Promise<UsageDashboardData>;
  showByUser?: boolean;
  userFilter?: React.ReactNode;
  variant?: "admin" | "app";
};

export default function UsageDashboard({
  fetchData,
  showByUser = false,
  userFilter,
  variant = "admin",
}: Props) {
  const { t } = useTranslation();
  const [range, setRange] = useState<UsageRangePreset>("7d");
  const [byUserOffset, setByUserOffset] = useState(0);
  const [byUserModelsOffset, setByUserModelsOffset] = useState(0);
  const [data, setData] = useState<UsageDashboardData | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      setData(
        await fetchData(range, {
          byUserOffset,
          byUserModelsOffset,
          pageSize: DEFAULT_PAGE_SIZE,
        }),
      );
    } catch (e) {
      setError(e instanceof Error ? e.message : t("usage.error"));
    } finally {
      setLoading(false);
    }
  }, [fetchData, range, byUserOffset, byUserModelsOffset, t]);

  useEffect(() => {
    void load();
  }, [load]);

  useEffect(() => {
    setByUserOffset(0);
    setByUserModelsOffset(0);
  }, [range]);

  const maxBar = useMemo(
    () => Math.max(1, ...(data?.series.map((p) => p.total_tokens) ?? [1])),
    [data?.series],
  );

  const rootClass = variant === "admin" ? "usage-dash usage-dash-admin" : "usage-dash usage-dash-app";

  return (
    <div className={rootClass}>
      <div className="usage-dash-header">
        <div>
          <h2 className="usage-dash-title">{t("usage.title")}</h2>
          {data && <p className="usage-dash-range-label">{data.range_label}</p>}
        </div>
        <div className="usage-dash-controls">
          {userFilter}
          <div className="usage-range-pills" role="tablist" aria-label={t("usage.periodAria")}>
            {RANGE_OPTION_IDS.map((id) => (
              <button
                key={id}
                type="button"
                role="tab"
                aria-selected={range === id}
                className={`usage-range-pill${range === id ? " active" : ""}`}
                onClick={() => setRange(id)}
              >
                {t(RANGE_LABEL_KEYS[id])}
              </button>
            ))}
          </div>
        </div>
      </div>

      {error && <div className="usage-dash-error">{error}</div>}
      {loading && !data && <p className="usage-dash-muted">{t("usage.loading")}</p>}

      {data && (
        <>
          <div className="usage-stat-grid">
            <UsageStat label={t("usage.totalTokens")} value={fmt(data.totals.total_tokens)} highlight />
            <UsageStat label={t("usage.inputTokens")} value={fmt(data.totals.input_tokens)} />
            <UsageStat label={t("usage.outputTokens")} value={fmt(data.totals.output_tokens)} />
            <UsageStat label={t("usage.queries")} value={fmt(data.totals.requests)} />
            <UsageStat label={t("usage.llmCalls")} value={fmt(data.totals.llm_calls)} />
            <UsageStat
              label={t("usage.estimatedCost")}
              value={fmtUsd(data.totals.estimated_cost_usd)}
              highlight
            />
          </div>

          <section className="usage-chart-card">
            <h3 className="usage-section-title">{t("usage.dailyTokens")}</h3>
            {data.series.length === 0 ? (
              <p className="usage-dash-muted">{t("usage.empty")}</p>
            ) : (
              <div className="usage-bar-chart">
                {data.series.map((point) => (
                  <div key={point.date} className="usage-bar-col">
                    <div className="usage-bar-tooltip" role="tooltip">
                      <div className="usage-bar-tooltip-date">{formatDayLabel(point.date)}</div>
                      <dl className="usage-bar-tooltip-stats">
                        <div className="usage-bar-tooltip-row highlight">
                          <dt>{t("usage.tooltipTotal")}</dt>
                          <dd>{fmt(point.total_tokens)}</dd>
                        </div>
                        <div className="usage-bar-tooltip-row">
                          <dt>{t("usage.tooltipInput")}</dt>
                          <dd>{fmt(point.input_tokens)}</dd>
                        </div>
                        <div className="usage-bar-tooltip-row">
                          <dt>{t("usage.tooltipOutput")}</dt>
                          <dd>{fmt(point.output_tokens)}</dd>
                        </div>
                        <div className="usage-bar-tooltip-row">
                          <dt>{t("usage.tooltipQueries")}</dt>
                          <dd>{fmt(point.requests)}</dd>
                        </div>
                        <div className="usage-bar-tooltip-row">
                          <dt>{t("usage.tooltipLlmCalls")}</dt>
                          <dd>{fmt(point.llm_calls)}</dd>
                        </div>
                      </dl>
                    </div>
                    <div
                      className="usage-bar-fill"
                      style={{ height: `${Math.max(4, (point.total_tokens / maxBar) * 100)}%` }}
                    />
                    <span className="usage-bar-label">{point.date.slice(5)}</span>
                  </div>
                ))}
              </div>
            )}
          </section>

          {(data.by_model?.length ?? 0) > 0 && (
            <section className="usage-chart-card">
              <h3 className="usage-section-title">{t("usage.byModel")}</h3>
              <p className="usage-dash-muted usage-section-hint">{t("usage.byModelHint")}</p>
              <UsageMetricsTable
                rows={data.by_model!}
                columns={[
                  {
                    key: "model",
                    label: t("usage.colModel"),
                    render: (row) => <strong>{modelLabel(row as UsageByModelRow)}</strong>,
                  },
                  {
                    key: "estimated_cost_usd",
                    label: t("usage.estimatedCost"),
                    render: (row) => fmtUsd((row as UsageByModelRow).estimated_cost_usd),
                  },
                  {
                    key: "total_tokens",
                    label: t("usage.totalTokens"),
                    render: (row) => fmt(Number(row.total_tokens ?? 0)),
                  },
                  { key: "input_tokens", label: t("usage.tooltipInput"), render: (row) => fmt(Number(row.input_tokens ?? 0)) },
                  {
                    key: "output_tokens",
                    label: t("usage.tooltipOutput"),
                    render: (row) => fmt(Number(row.output_tokens ?? 0)),
                  },
                  { key: "requests", label: t("usage.queries"), render: (row) => fmt(Number(row.requests ?? 0)) },
                  { key: "llm_calls", label: t("usage.llmCalls"), render: (row) => fmt(Number(row.llm_calls ?? 0)) },
                ]}
              />
            </section>
          )}

          {showByUser && (data.by_user?.items.length ?? 0) > 0 && (
            <section className="usage-chart-card">
              <h3 className="usage-section-title">{t("usage.byUser")}</h3>
              <UsageTablePagination
                total={data.by_user!.total}
                limit={data.by_user!.limit}
                offset={data.by_user!.offset}
                onPageChange={setByUserOffset}
              />
              <div className="usage-table-wrap">
                <table className="usage-table">
                  <thead>
                    <tr>
                      <th>{t("usage.colUser")}</th>
                      <th>{t("usage.totalTokens")}</th>
                      <th>{t("usage.tooltipInput")}</th>
                      <th>{t("usage.tooltipOutput")}</th>
                      <th>{t("usage.queries")}</th>
                      <th>{t("usage.llmCalls")}</th>
                    </tr>
                  </thead>
                  <tbody>
                    {data.by_user!.items.map((row) => (
                      <tr key={row.user_id}>
                        <td>
                          <strong>{row.display_name || row.email || row.user_id}</strong>
                          {row.email && row.display_name && (
                            <>
                              <br />
                              <span className="usage-dash-muted">{row.email}</span>
                            </>
                          )}
                        </td>
                        <td>{fmt(row.total_tokens)}</td>
                        <td>{fmt(row.input_tokens)}</td>
                        <td>{fmt(row.output_tokens)}</td>
                        <td>{fmt(row.requests)}</td>
                        <td>{fmt(row.llm_calls)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          )}

          {showByUser && (data.by_user_models?.items.length ?? 0) > 0 && (
            <section className="usage-chart-card">
              <h3 className="usage-section-title">{t("usage.byUserModel")}</h3>
              <UsageTablePagination
                total={data.by_user_models!.total}
                limit={data.by_user_models!.limit}
                offset={data.by_user_models!.offset}
                onPageChange={setByUserModelsOffset}
              />
              <UsageMetricsTable
                rows={data.by_user_models!.items}
                columns={[
                  {
                    key: "user",
                    label: t("usage.colUser"),
                    render: (row) => (
                      <>
                        <strong>{String(row.display_name || row.email || row.user_id)}</strong>
                        {row.email && row.display_name ? (
                          <>
                            <br />
                            <span className="usage-dash-muted">{String(row.email)}</span>
                          </>
                        ) : null}
                      </>
                    ),
                  },
                  {
                    key: "model",
                    label: t("usage.colModel"),
                    render: (row) => modelLabel(row as UsageByUserModelRow),
                  },
                  {
                    key: "estimated_cost_usd",
                    label: t("usage.estimatedCost"),
                    render: (row) => fmtUsd((row as UsageByUserModelRow).estimated_cost_usd),
                  },
                  {
                    key: "total_tokens",
                    label: t("usage.totalTokens"),
                    render: (row) => fmt(Number(row.total_tokens ?? 0)),
                  },
                  { key: "input_tokens", label: t("usage.tooltipInput"), render: (row) => fmt(Number(row.input_tokens ?? 0)) },
                  {
                    key: "output_tokens",
                    label: t("usage.tooltipOutput"),
                    render: (row) => fmt(Number(row.output_tokens ?? 0)),
                  },
                  { key: "requests", label: t("usage.queries"), render: (row) => fmt(Number(row.requests ?? 0)) },
                  { key: "llm_calls", label: t("usage.llmCalls"), render: (row) => fmt(Number(row.llm_calls ?? 0)) },
                ]}
              />
            </section>
          )}
        </>
      )}
    </div>
  );
}

function UsageStat({
  label,
  value,
  highlight = false,
}: {
  label: string;
  value: string;
  highlight?: boolean;
}) {
  return (
    <div className={`usage-stat${highlight ? " highlight" : ""}`}>
      <div className="usage-stat-label">{label}</div>
      <div className="usage-stat-value">{value}</div>
    </div>
  );
}
