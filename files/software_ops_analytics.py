"""
Software Operations Analytics - Base Project
--------------------------------------------
Analyzes software delivery and operations data:
  * Deployment frequency, lead time for changes, change failure rate (DORA)
  * Incident volume, MTTR (mean time to restore), SLA breach rate
  * Monthly trends, per-service health, and simple anomaly flags

Run:  python software_ops_analytics.py
Optional: python software_ops_analytics.py --deployments my_deploys.csv --incidents my_incidents.csv
Outputs go to ./output (charts, CSV summaries, report.txt)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("output")
SERVICES = ["auth", "payments", "search", "notifications", "reporting"]
SLA_HOURS = {"P1": 1, "P2": 4, "P3": 24}


# ---------------------------------------------------------------- data
def generate_sample_data(seed=42, days=180):
    """Create synthetic deployment and incident data."""
    rng = np.random.default_rng(seed)
    start = pd.Timestamp.today().normalize() - pd.Timedelta(days=days)

    n_dep = 600
    deploy_time = start + pd.to_timedelta(rng.uniform(0, days * 24, n_dep), unit="h")
    service = rng.choice(SERVICES, n_dep, p=[.2, .25, .2, .15, .2])
    lead_hours = rng.gamma(2.0, 10, n_dep)  # commit -> production
    failed = rng.random(n_dep) < np.where(service == "payments", 0.18, 0.09)
    deployments = pd.DataFrame({
        "deploy_id": range(1, n_dep + 1),
        "service": service,
        "commit_time": deploy_time - pd.to_timedelta(lead_hours, unit="h"),
        "deploy_time": deploy_time,
        "failed": failed,
    }).sort_values("deploy_time").reset_index(drop=True)

    # Incidents: mostly caused by failed deployments, plus some random ones
    rows = []
    for _, d in deployments[deployments.failed].iterrows():
        if rng.random() < 0.7:
            rows.append((d.service, d.deploy_time + pd.Timedelta(minutes=int(rng.integers(1, 60)))))
    for _ in range(25):
        rows.append((rng.choice(SERVICES), start + pd.Timedelta(hours=float(rng.uniform(0, days * 24)))))
    inc = pd.DataFrame(rows, columns=["service", "opened"])
    inc["severity"] = rng.choice(["P1", "P2", "P3"], len(inc), p=[.12, .38, .5])
    scale = inc.severity.map({"P1": 1.5, "P2": 4, "P3": 14})
    inc["resolved"] = inc.opened + pd.to_timedelta(rng.gamma(2, scale / 2), unit="h")
    inc.insert(0, "incident_id", range(1, len(inc) + 1))
    return deployments, inc.sort_values("opened").reset_index(drop=True)


def load_data(dep_path, inc_path):
    if dep_path and inc_path:
        dep = pd.read_csv(dep_path, parse_dates=["commit_time", "deploy_time"])
        inc = pd.read_csv(inc_path, parse_dates=["opened", "resolved"])
        return dep, inc
    return generate_sample_data()


# ------------------------------------------------------------- metrics
def compute_metrics(dep, inc):
    dep = dep.copy()
    inc = inc.copy()
    dep["lead_time_h"] = (dep.deploy_time - dep.commit_time).dt.total_seconds() / 3600
    inc["ttr_h"] = (inc.resolved - inc.opened).dt.total_seconds() / 3600
    inc["sla_h"] = inc.severity.map(SLA_HOURS)
    inc["sla_breach"] = inc.ttr_h > inc.sla_h

    span_days = max((dep.deploy_time.max() - dep.deploy_time.min()).days, 1)
    overall = {
        "Total deployments": len(dep),
        "Deployments per day": round(len(dep) / span_days, 2),
        "Median lead time (h)": round(dep.lead_time_h.median(), 1),
        "Change failure rate (%)": round(dep.failed.mean() * 100, 1),
        "Total incidents": len(inc),
        "MTTR (h)": round(inc.ttr_h.mean(), 2),
        "SLA breach rate (%)": round(inc.sla_breach.mean() * 100, 1),
    }

    by_service = (
        dep.groupby("service").agg(deployments=("deploy_id", "count"),
                                   failure_rate=("failed", "mean"),
                                   median_lead_h=("lead_time_h", "median"))
        .join(inc.groupby("service").agg(incidents=("incident_id", "count"),
                                         mttr_h=("ttr_h", "mean"),
                                         sla_breach_rate=("sla_breach", "mean")))
        .fillna(0).round(2)
    )

    dep["month"] = dep.deploy_time.dt.to_period("M")
    inc["month"] = inc.opened.dt.to_period("M")
    monthly = (
        dep.groupby("month").agg(deployments=("deploy_id", "count"),
                                 failure_rate=("failed", "mean"))
        .join(inc.groupby("month").agg(incidents=("incident_id", "count"),
                                       mttr_h=("ttr_h", "mean")))
        .fillna(0).round(2)
    )
    return overall, by_service, monthly, dep, inc


def flag_anomalies(inc, z_threshold=2.0):
    """Flag days with unusually high incident counts (z-score)."""
    daily = inc.set_index("opened").resample("D").size()
    z = (daily - daily.mean()) / (daily.std() or 1)
    return daily[z > z_threshold].rename("incidents")


# -------------------------------------------------------------- charts
def make_charts(by_service, monthly, dep, inc):
    OUT.mkdir(exist_ok=True)
    m = monthly.copy()
    m.index = m.index.astype(str)

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    m.deployments.plot(kind="bar", ax=ax[0], color="#378ADD", title="Deployments per month")
    m.incidents.plot(kind="bar", ax=ax[1], color="#D85A30", title="Incidents per month")
    plt.tight_layout(); plt.savefig(OUT / "monthly_trends.png", dpi=130); plt.close()

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    (by_service.failure_rate * 100).plot(kind="bar", ax=ax[0], color="#BA7517",
                                         title="Change failure rate by service (%)")
    by_service.mttr_h.plot(kind="bar", ax=ax[1], color="#1D9E75", title="MTTR by service (hours)")
    plt.tight_layout(); plt.savefig(OUT / "service_health.png", dpi=130); plt.close()

    plt.figure(figsize=(6, 4))
    dep.lead_time_h.clip(upper=100).plot(kind="hist", bins=30, color="#7F77DD",
                                         title="Lead time distribution (h, capped at 100)")
    plt.tight_layout(); plt.savefig(OUT / "lead_time_hist.png", dpi=130); plt.close()


# -------------------------------------------------------------- report
def write_report(overall, by_service, anomalies):
    lines = ["SOFTWARE OPERATIONS ANALYTICS REPORT", "=" * 40, ""]
    lines += [f"{k:<28}{v}" for k, v in overall.items()]
    lines += ["", "Per-service summary", "-" * 40, by_service.to_string(), ""]
    worst = by_service.failure_rate.idxmax()
    lines.append(f"Highest change failure rate: {worst} "
                 f"({by_service.loc[worst, 'failure_rate'] * 100:.1f}%)")
    slow = by_service.mttr_h.idxmax()
    lines.append(f"Slowest recovery (MTTR): {slow} ({by_service.loc[slow, 'mttr_h']:.2f} h)")
    lines += ["", "Incident spike days (z > 2):",
              anomalies.to_string() if len(anomalies) else "None detected"]
    text = "\n".join(lines)
    (OUT / "report.txt").write_text(text)
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--deployments"); ap.add_argument("--incidents")
    args = ap.parse_args()

    dep, inc = load_data(args.deployments, args.incidents)
    overall, by_service, monthly, dep, inc = compute_metrics(dep, inc)
    OUT.mkdir(exist_ok=True)
    dep.to_csv(OUT / "deployments.csv", index=False)
    inc.to_csv(OUT / "incidents.csv", index=False)
    by_service.to_csv(OUT / "service_summary.csv")
    monthly.to_csv(OUT / "monthly_summary.csv")
    make_charts(by_service, monthly, dep, inc)
    print(write_report(overall, by_service, flag_anomalies(inc)))
    print(f"\nCharts and CSVs saved in ./{OUT}/")


if __name__ == "__main__":
    main()
