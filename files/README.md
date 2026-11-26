# Software Operations Analytics (base project)

Computes DORA-style delivery metrics and incident/SLA metrics.

## Run
    pip install -r requirements.txt
    python software_ops_analytics.py

## Use your own data (CSV)
- deployments: deploy_id, service, commit_time, deploy_time, failed (True/False)
- incidents: incident_id, service, severity (P1/P2/P3), opened, resolved

    python software_ops_analytics.py --deployments deploys.csv --incidents incidents.csv

## Output (./output)
report.txt, monthly_trends.png, service_health.png, lead_time_hist.png, summary CSVs
