# Chart UI test data

Sample files and fixtures for testing chat chart rendering (bar, pie, line).

## Quick UI preview (no backend)

1. Start the UI in dev mode (`npm run dev` in `agentic_ui/` or docker compose).
2. Log in, then open:

   **http://localhost:5173/?chartDemo=1**

3. Use the tabs to switch bar / pie / line / all, and the **Reply width** slider to check bubble sizing.

## Upload tests (end-to-end)

Attach files from this folder in chat and use the suggested prompts:

| File | Suggested prompt |
|------|------------------|
| `query_categories.csv` | `create a pie chart from this file` |
| `weekly_active_users.csv` | `line chart of active users by week` |
| `pipeline_report.txt` | `pie chart of query categories` |
| `metrics.log` | `create multiple charts` |

Expected for `metrics.log` + `create multiple charts`:
- Pie — 4 query intent categories
- Line — 4 weekly active user points

## Static chart JSON (no agent)

- `chart_specs.json` — raw chart objects per type
- `sample_assistant_message.md` — full assistant reply with ` ```chart ` fences + markdown tables

Use these to verify the UI parser/renderer without calling the backend.

## Backend unit tests

```bash
cd agentic_ai
python -m pytest tests/test_compute_chart.py -q
```

Copy path for local uploads:

```text
test_data/charts/
```
