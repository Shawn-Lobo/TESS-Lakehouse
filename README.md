# 🪐 TESS-Lakehouse: AWS Serverless Exoplanet Data Lakehouse & GenAI Platform

[![CI Pipeline](https://github.com)](https://github.com)
![AWS](https://shields.io)
![Terraform](https://shields.io)
![Python](https://shields.io)

**TESS-Lakehouse** is an end-to-end, production-grade **serverless data lakehouse and Generative AI platform** built on AWS. This pipeline automates the ingestion, transformation, cataloging, and natural-language querying of astronomical telemetry from the **NASA Exoplanet Archive** and **TESS (Transiting Exoplanet Survey Satellite)** mission data.

Designed around **AWS Well-Architected** principles—specifically **Operational Excellence** (100% Terraform IaC + GitHub Actions CI/CD), **Security** (least-privilege IAM roles), and **Cost Optimization / FinOps** (<\$2/month serverless execution).

---

## 🏗️ Cloud Architecture

```mermaid
flowchart LR
    subgraph External["External Data Sources"]
        NASA["NASA Exoplanet Archive<br/>(TAP API - Weekly Thursday Updates)"]
        MAST["MAST TESS Data<br/>(Photometric Light Curves)"]
    end

    subgraph Orchestration["Scheduling & Compute"]
        EB["Amazon EventBridge<br/>(Weekly Friday Cron)"]
        ING["Python Ingestion Worker<br/>(AWS Lambda / Local)"]
        ETL["Python ETL & BLS Scanner<br/>(Pandas / PyArrow / Lightkurve)"]
    end

    subgraph DataLake["S3 Medallion Data Lake"]
        B[("S3 Bronze<br/>Raw CSV / FITS")]
        S[("S3 Silver<br/>Partitioned Parquet")]
        G[("S3 Gold<br/>Athena Query Results")]
    end

    subgraph AnalyticsAI["Catalog, SQL & GenAI"]
        GLUE["AWS Glue<br/>Data Catalog & Crawler"]
        ATH["Amazon Athena<br/>Serverless SQL"]
        BED["Amazon Bedrock<br/>NL-to-SQL & Vetting Summaries"]
    end

    EB -->|Triggers Weekly| ING
    NASA -->|REST / TAP| ING
    MAST -->|FITS Telemetry| ING
    ING -->|Raw Snapshots| B
    B --> ETL
    ETL -->|Snappy Parquet| S
    S --> GLUE
    GLUE --> ATH
    ATH --> G
    ATH <-->|boto3 RAG / SQL| BED
```

---

## 🎯 Key Engineering Highlights

* **Upstream SLA-Aligned Scheduling (FinOps):** Because the NASA Exoplanet Archive publishes confirmed catalog updates weekly on Thursdays, ingestion is scheduled via **Amazon EventBridge** every **Friday at 06:00 UTC** (`cron(0 6 ? * FRI *)`). This eliminates redundant daily compute invocations while keeping data fresh.
* **Medallion Architecture & Columnar Storage:** Raw API dumps are preserved in **S3 Bronze** (with 30-day lifecycle tiering to `STANDARD_IA`), cleaned and enriched with habitable-zone classification flags, and converted to Snappy-compressed **Apache Parquet** in **S3 Silver** to minimize Amazon Athena scan costs.
* **100% Infrastructure as Code (Terraform):** Every S3 bucket, lifecycle rule, IAM least-privilege policy, Glue Crawler, and Athena Workgroup is provisioned declaratively in `/terraform` with zero manual console configuration.
* **Generative AI Integration (Amazon Bedrock):** Connects `boto3` Bedrock runtime APIs to the curated Gold layer to translate natural-language astrophysics questions into Athena SQL and generate automated candidate vetting reports.

---

## 📂 Repository Structure

```text
TESS-Lakehouse/
├── .github/
│   └── workflows/
│       └── ci.yml                       # Automated Python & Terraform CI checks
├── terraform/
│   └── main.tf                          # S3, IAM, Glue Catalog, Crawler & Athena IaC
├── src/
│   ├── ingest_nasa.py                   # NASA TAP API ingestion -> S3 Bronze / Local
│   └── transform_parquet.py             # Data cleaning & feature engineering -> Parquet
├── sql/
│   └── habitable_zone_candidates.sql    # Serverless Athena analytical queries
├── requirements.txt                     # Python dependencies
└── README.md
```

---

## 🚀 Quick Start

### 1. Local Pipeline Test (Zero AWS Cost)
```bash
# Install dependencies
pip install -r requirements.txt

# Step 1: Ingest live confirmed exoplanet catalog from NASA TAP API
python src/ingest_nasa.py

# Step 2: Clean telemetry, flag habitable-zone candidates & export to Parquet
python src/transform_parquet.py
```

### 2. Deploy Cloud Infrastructure (AWS `me-central-1` / Dubai Region)
```bash
cd terraform
terraform init
terraform plan
terraform apply
```

### 3. Run Pipeline Against AWS S3 Data Lake
```bash
export BRONZE_BUCKET_NAME=\$(terraform -chdir=terraform output -raw bronze_bucket)
export SILVER_BUCKET_NAME=\$(terraform -chdir=terraform output -raw silver_bucket)

python src/ingest_nasa.py
python src/transform_parquet.py
```

### 4. Tear Down Resources (FinOps Cleanup)
```bash
cd terraform
terraform destroy
```

---

## 💰 Estimated Monthly Cost Breakdown

| AWS Service | Usage Pattern | Estimated Monthly Cost |
| :--- | :--- | :--- |
| **Amazon S3** | < 100 MB Parquet & CSV storage + lifecycle rules | ~$0.01 |
| **AWS Lambda / EventBridge** | 4 weekly executions/month (< 30s runtime) | $0.00 (Free Tier) |
| **AWS Glue Crawler** | 4 weekly schema runs (~1 min each) | ~$0.30 |
| **Amazon Athena** | Ad-hoc SQL queries over compressed Parquet | ~$0.05 |
| **Amazon Bedrock** | On-demand inference for NL-to-SQL summaries | ~$0.50 – $1.00 |
| **Total Estimated Spend** | | **< $2.00 / month** |

---

## 👤 Author
**Shawn Lobo**  
*AWS Certified Solutions Architect – Associate | AWS Certified AI Practitioner*  
[GitHub](https://github.com)
