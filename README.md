# 🪐 TESS-Lakehouse: AWS Serverless Exoplanet Data Lakehouse & GenAI Platform

[![CI Pipeline](https://github.com/Shawn-Lobo/TESS-Lakehouse/actions/workflows/ci.yml/badge.svg)](https://github.com/Shawn-Lobo/TESS-Lakehouse/actions/workflows/ci.yml)
![AWS](https://img.shields.io/badge/AWS-me--central--1-orange)
![Terraform](https://img.shields.io/badge/Terraform-%3E%3D1.5.0-7B42BC)
![Python](https://img.shields.io/badge/Python-3.11-blue)

**TESS-Lakehouse** is an end-to-end **serverless data lakehouse and Generative AI portfolio platform** built on AWS. This pipeline automates the ingestion, transformation, deduplicated lifetime cataloging, SQL ranking, and AI-assisted vetting of exoplanet telemetry from the **NASA Exoplanet Archive** and **TESS (Transiting Exoplanet Survey Satellite)** mission catalogs.

Designed around **AWS Well-Architected** principles—**Operational Excellence** (Terraform IaC + GitHub Actions CI/CD & weekly scheduled runs), **Security** (least-privilege IAM roles + private encrypted S3 buckets), and **Cost Optimization / FinOps** (Snappy Parquet, S3 lifecycle tiering, 100 MB Athena scan cutoff, and zero-cost local execution mode).

---

## 🏗️ Cloud Architecture

```mermaid
flowchart LR
    subgraph External["External Data Sources"]
        NASA["NASA Exoplanet Archive<br/>(TAP API - Weekly Thursday Updates)"]
    end

    subgraph Orchestration["Scheduling & Compute"]
        GHA["GitHub Actions / Lambda Entrypoints<br/>(Weekly Friday 06:00 UTC)"]
        ING["Python Ingestion Worker<br/>(src/ingest_nasa.py)"]
        ETL["Python ETL & Physics Engine<br/>(src/transform_parquet.py)"]
        LIFE["Lifetime Catalog Tracker<br/>(src/lifetime_tracker.py)"]
    end

    subgraph DataLake["S3 Medallion Data Lake (me-central-1)"]
        B[("S3 Bronze<br/>Raw Hive CSVs")]
        S[("S3 Silver<br/>Snappy Parquet")]
        G[("S3 Gold & Repo Catalog<br/>Vetting Briefs + Lifetime CSV/MD")]
    end

    subgraph AnalyticsAI["Catalog, SQL & GenAI"]
        GLUE["AWS Glue<br/>Data Catalog & Friday Crawler"]
        ATH["Amazon Athena<br/>Serverless SQL (100 MB Guardrail)"]
        BED["Amazon Bedrock<br/>Vetting Briefs (me-central-1 + Fallback)"]
    end

    GHA -->|Triggers Weekly| ING
    NASA -->|ADQL / TAP CSV| ING
    ING -->|Raw Snapshots| B
    B --> ETL
    ETL -->|Snappy Parquet| S
    S --> LIFE
    S --> GLUE
    GLUE --> ATH
    ATH --> G
    S --> BED
    BED -->|Markdown Brief| G
```

---

## 🎯 Key Engineering Highlights

* **Upstream SLA-Aligned Scheduling (FinOps):** Because the NASA Exoplanet Archive publishes confirmed catalog updates weekly on Thursdays, the automated GitHub Actions pipeline runs every **Friday at 06:00 UTC** (`0 6 * * 5`), followed by the AWS Glue Crawler at **06:30 UTC** (`cron(30 6 ? * FRI *)`).
* **Medallion Architecture & Columnar Storage:** Raw TAP dumps are preserved in **S3 Bronze** (30-day lifecycle transition to `STANDARD_IA`, 365-day expiration), enriched with stellar luminosity, habitable-zone flags, rocky-size classification, and Earth Similarity Index (ESI) in Snappy-compressed **Apache Parquet** (**S3 Silver**).
* **Deduplicated Multi-Planet Lifetime Catalog:** `src/lifetime_tracker.py` maintains `data/tess_lifetime_records.csv` deduplicated by composite `(tic_id, toi)`—preserving multiple planet candidates orbiting the same host star while tracking `first_seen_date` and `last_seen_date`—and renders `data/LIFETIME_DISCOVERIES.md`.
* **Regional Alignment (`me-central-1`) & 3-Tier AI Fallback:** All Terraform resources target `me-central-1`. `src/bedrock_analyst.py` supports a 3-tier execution chain—**Amazon Bedrock** (`converse` API in `me-central-1` with `BEDROCK_FALLBACK_REGION` failover), an optional **local Ollama GPU mode** (`USE_LOCAL_OLLAMA=true` via zero-dependency `urllib.request`), and a **deterministic offline Markdown fallback** when both are disabled.
* **100% Infrastructure as Code (Terraform):** S3 buckets, encryption, public access blocks, lifecycle rules, IAM least-privilege policies, Glue Catalog/Crawler, and Athena Workgroup (100 MB scan cutoff) are declared in `terraform/main.tf`.

---

## 📂 Repository Structure

```text
TESS-Lakehouse/
├── .github/
│   └── workflows/
│       ├── ci.yml                       # Ruff lint, Pytest offline suite & Terraform validate
│       └── pipeline.yml                 # Scheduled Friday pipeline & lifetime catalog updates
├── data/
│   ├── tess_lifetime_records.csv        # Deduplicated (tic_id, toi) lifetime discovery CSV
│   └── LIFETIME_DISCOVERIES.md          # Human-readable lifetime summary & Top 20 HZ table
├── sql/
│   └── habitable_zone_candidates.sql    # Serverless Athena ranking & multi-planet join query
├── src/
│   ├── storage.py                       # Shared S3 / local Silver Parquet lookup helpers
│   ├── ingest_nasa.py                   # NASA TAP API ingestion -> S3 Bronze / Local
│   ├── transform_parquet.py             # Cleaning, physics enrichment -> Snappy Parquet
│   ├── lifetime_tracker.py              # Deduplicated lifetime CSV & Markdown generator
│   └── bedrock_analyst.py               # Bedrock Converse vetting brief (with fallback)
├── terraform/
│   └── main.tf                          # S3, IAM, Glue Catalog/Crawler & Athena IaC
├── tests/
│   └── test_pipeline.py                 # Offline unit tests
├── GEMINI.md                            # Project architecture context & engineering rules
├── requirements.txt                     # Pinned Python dependencies
└── README.md
```

---

## 🚀 Quick Start

### 1. Local Pipeline Test (Zero AWS Cost)
```bash
# Install dependencies
pip install -r requirements.txt

# Step 1: Ingest live confirmed exoplanets & TOI candidates from NASA TAP API
python src/ingest_nasa.py

# Step 2: Clean telemetry, compute habitable-zone & ESI metrics -> Parquet
python src/transform_parquet.py

# Step 3: Update deduplicated lifetime CSV & Markdown summary
python src/lifetime_tracker.py

# Step 4: Generate Gold vetting brief (uses deterministic local offline mode by default)
python src/bedrock_analyst.py

# Step 4b (Optional): Generate full LLM vetting brief locally via Ollama (zero AWS cost)
USE_LOCAL_OLLAMA=true OLLAMA_MODEL=qwen2.5-coder:14b python src/bedrock_analyst.py

```

### 2. Run Lint & Offline Unit Tests
```bash
ruff check --ignore UP src tests
PYTHONPATH=. pytest -v
```

### 3. Deploy Cloud Infrastructure (AWS `me-central-1` / UAE Region)
```bash
cd terraform
terraform init
terraform plan
terraform apply
```

### 4. Run Pipeline Against AWS S3 Data Lake & Bedrock
```bash
export BRONZE_BUCKET_NAME=$(terraform -chdir=terraform output -raw bronze_bucket)
export SILVER_BUCKET_NAME=$(terraform -chdir=terraform output -raw silver_bucket)
export GOLD_BUCKET_NAME=$(terraform -chdir=terraform output -raw gold_bucket)
export ENABLE_BEDROCK=true
export BEDROCK_REGION=me-central-1
export BEDROCK_FALLBACK_REGION=us-east-1

python src/ingest_nasa.py
python src/transform_parquet.py
python src/lifetime_tracker.py
python src/bedrock_analyst.py
```

### 5. Tear Down Resources (FinOps Cleanup)
```bash
cd terraform
terraform destroy
```

---

## 🗺️ Roadmap (Planned Enhancements)

- **MAST Photometric Light Curves & BLS Transit Scanner:** Fetch FITS light-curve telemetry via `lightkurve` and compute Box Least Squares (BLS) periodograms for unvetted TOIs.
- **Containerized / Layer-Backed AWS Lambda Deployment:** Provision AWS Lambda functions (`ingest_nasa.lambda_handler`, `transform_parquet.lambda_handler`) and EventBridge rules in Terraform using a Lambda container image or `pandas`/`pyarrow` layer.
- **Natural-Language-to-Athena-SQL:** Extend `src/bedrock_analyst.py` to translate natural-language astrophysics questions into validated Athena SQL against `tess_lakehouse_db`.

---

## 💰 Estimated Monthly Cost Breakdown

| AWS Service | Usage Pattern | Estimated Monthly Cost |
| :--- | :--- | :--- |
| **Amazon S3** | < 100 MB Parquet & CSV storage + lifecycle rules | ~$0.01 |
| **GitHub Actions / Scheduled Pipeline** | 4 weekly executions/month | $0.00 (Free Tier / Public Repo) |
| **AWS Glue Crawler** | 4 weekly schema runs (~1 min each) | ~$0.30 |
| **Amazon Athena** | Ad-hoc SQL queries over compressed Parquet (100 MB guardrail) | ~$0.05 |
| **Amazon Bedrock** | On-demand inference for candidate vetting summaries | ~$0.50 – $1.00 |
| **Total Estimated Spend** | | **< $2.00 / month** |

---

## 👤 Author
**Shawn Lobo**  
*AWS Certified Solutions Architect – Associate | AWS Certified AI Practitioner*  
[GitHub](https://github.com/Shawn-Lobo)
