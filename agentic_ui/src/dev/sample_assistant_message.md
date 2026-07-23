Here are 3 charts from sample data (for UI rendering tests).

```chart
{
  "type": "bar",
  "title": "Documents by resource_type (sample)",
  "data": [
    { "label": "Publication", "value": 42 },
    { "label": "Poster", "value": 28 },
    { "label": "Flyer", "value": 9 },
    { "label": "Guideline", "value": 6 }
  ],
  "x_key": "label",
  "y_key": "count",
  "confidence": "parsed"
}
```

| label | count |
|---|---|
| Publication | 42 |
| Poster | 28 |
| Flyer | 9 |
| Guideline | 6 |

```chart
{
  "type": "pie",
  "title": "Query categories (sample)",
  "data": [
    { "label": "Literature Synthesis", "value": 2100 },
    { "label": "Clinical Trial Match", "value": 1200 },
    { "label": "PDF Report Gen", "value": 600 },
    { "label": "CRM Account Sync", "value": 300 }
  ],
  "x_key": "label",
  "y_key": "value",
  "confidence": "extracted"
}
```

| label | value |
|---|---|
| Literature Synthesis | 2100 |
| Clinical Trial Match | 1200 |
| PDF Report Gen | 600 |
| CRM Account Sync | 300 |

```chart
{
  "type": "line",
  "title": "Active users by week (sample)",
  "data": [
    { "label": "Week 1", "value": 140 },
    { "label": "Week 2", "value": 290 },
    { "label": "Week 3", "value": 480 },
    { "label": "Week 4", "value": 650 }
  ],
  "x_key": "label",
  "y_key": "value",
  "confidence": "extracted"
}
```

| label | value |
|---|---|
| Week 1 | 140 |
| Week 2 | 290 |
| Week 3 | 480 |
| Week 4 | 650 |
