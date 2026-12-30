# BharatDLM research dashboard

This lightweight dashboard generator reads the machine-produced baseline CSVs, paired comparison CSV, confidence audit CSV and run configuration. It creates a standalone HTML page and displays N/A where the artifacts do not support a metric.

From the repository root:

```sh
python3 research_dashboard/build_dashboard.py
open research_dashboard/index.html
```

Rebuild after producing new result CSVs. No external chart service or invented data is used.
