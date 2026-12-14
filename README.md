# 🪐 TESS-Lakehouse: AWS Serverless Exoplanet Data Lakehouse & GenAI Platform

[![CI Pipeline](https://github.com)](https://github.com)
![AWS](https://shields.io)
![Terraform](https://shields.io)
![Python](https://shields.io)

**TESS-Lakehouse** is an end-to-end **serverless data lakehouse, photometric transit verification, and Generative AI portfolio platform** built on AWS. This pipeline automates the ingestion, physics enrichment, deduplicated lifetime cataloging, multi-core Box Least Squares (BLS) light-curve vetting, SQL ranking, and AI-assisted vetting of exoplanet telemetry from the **NASA Exoplanet Archive** and **MAST TESS (Transiting Exoplanet Survey Satellite)** mission archives.

Designed around **AWS Well-Architected** principles—**Operational Excellence** (Terraform IaC + GitHub Actions CI/CD & weekly scheduled runs), **Security** (least-privilege IAM roles + private encrypted S3 buckets), and **Cost Optimization / FinOps** (Snappy Parquet, S3 lifecycle tiering, 100 MB Athena scan cutoff, and zero-cost local execution mode).

---

## 🏗️ Cloud Architecture

```mermaid
flowchart LR
    subgraph External["External Data Sources"]
        NASA["NASA Exoplanet Archive<br/>(TAP API - Weekly Thursday Updates)"]
        MAST["MAST TESS Archive<br/>(SPOC / QLP FITS Light Curves)"]
    end

    subgraph Orchestration["Scheduling & Compute"]
        GHA["GitHub Actions / Compute Entrypoints<br/>(Weekly Friday 06:00 UTC)"]
        ING["Python Ingestion Worker<br/>(src/ingest_nasa.py)"]
        ETL["Python ETL & Physics Engine<br/>(src/transform_parquet.py)"]
        BLS["Multi-Core BLS Transit Scanner<br/>(src/lightcurve_scanner.py)"]
        LIFE["Lifetime Catalog Tracker<br/>(src/lifetime_tracker.py)"]
    end

    subgraph DataLake["S3 Medallion Data Lake (me-central-1)"]
        B[("S3 Bronze<br/>Raw Hive CSVs + MAST Cache")]
        S[("S3 Silver<br/>Snappy Parquet + HZ BLS Vetted")]
        G[("S3 Gold & Repo Catalog<br/>AI Vetting Briefs + Vetted & Lifetime CSVs")]
    end

    subgraph AnalyticsAI["Catalog, SQL & GenAI"]
        GLUE["AWS Glue<br/>Data Catalog & Friday Crawler"]
        ATH["Amazon Athena<br/>Serverless SQL (100 MB Guardrail)"]
        BED["Amazon Bedrock / Local Ollama<br/>Vetting Briefs (3-Tier Fallback)"]
    end

    GHA -->|Triggers Weekly| ING
    NASA -->|ADQL / TAP CSV| ING
    ING -->|Raw Snapshots| B
    B --> ETL
    ETL -->|Snappy Parquet| S
    S --> LIFE
    S --> BLS
    MAST -->|2-Min & FFI Flux| BLS
    BLS -->|BLS-Enriched Parquet| S
    BLS -->|hz_vetted_candidates.csv| G
    S --> GLUE
    GLUE --> ATH
    ATH --> G
    S --> BED
    BED -->|Markdown Brief| G
```

---

## 🎯 Key Engineering Highlights

* **Multi-Core Coarse-to-Fine BLS Transit Verification (`src/lightcurve_scanner.py`):** Downloads real TESS photometry from MAST via `lightkurve`, stitches and detrends multi-sector light curves, and runs a hardware-agnostic `ProcessPoolExecutor` (`min(60, os.cpu_count() or 1)`) **two-stage coarse-to-fine Box Least Squares (BLS)** periodogram—delivering a **~34× speedup** on multi-year sector gaps while recovering true orbital periods (such as resolving the ~39.90-day true period of duo-transit candidate **TOI 4353.01 / TIC 176797879** at `SDE = 22.53`).
* **Integer-Harmonic Period Matching:** Automatically detects both direct 1:1 catalog orbital period matches and integer sub-harmonics (`1×` to `20×` multiples within 5% tolerance), preventing multi-year duo-transits and multi-planet harmonics from being misclassified as period mismatches.
* **Blind CTOI Discovery Engine (`src/ctoi_discovery.py`):** Queries unalerted faint M/K dwarfs (`Tmag 12.5–14.5`, `d <= 100 pc`, `Teff <= 3900 K`) in the MAST TESS Input Catalog (cached locally and in S3 Bronze as Snappy Parquet for sub-second startup), runs multi-core BLS transit searches, filters out diluted eclipsing binaries via `2×P` odd-vs.-even transit depth ratios (`>= 0.70`) and planetary depth bounds (`100–10,000 ppm`), and generates phase-folded PNG verification plots alongside auto-saved `ctoi_discoveries.csv` reports.
* **Upstream SLA-Aligned Scheduling (FinOps):** Because the NASA Exoplanet Archive publishes confirmed catalog updates weekly on Thursdays, the automated GitHub Actions pipeline runs every **Friday at 06:00 UTC** (`0 6 * * 5`), followed by the AWS Glue Crawler at **06:30 UTC** (`cron(30 6 ? * FRI *)`).
* **Medallion Architecture & Columnar Storage:** Raw TAP dumps are preserved in **S3 Bronze** (30-day lifecycle transition to `STANDARD_IA`, 365-day expiration), enriched with stellar luminosity, habitable-zone flags, rocky-size classification, Earth Similarity Index (ESI), and BLS transit metrics in Snappy-compressed **Apache Parquet** (**S3 Silver**), and exported as human-readable CSVs and AI briefs in **S3 Gold**.
* **Deduplicated Multi-Planet Lifetime Catalog:** `src/lifetime_tracker.py` maintains `data/tess_lifetime_records.csv` deduplicated by composite `(tic_id, toi)`—preserving multiple planet candidates orbiting the same host star while tracking `first_seen_date` and `last_seen_date`—and renders `data/LIFETIME_DISCOVERIES.md`.
* **Regional Alignment (`me-central-1`) & 3-Tier AI Fallback:** All Terraform resources target `me-central-1`. `src/bedrock_analyst.py` automatically loads `.env` via `python-dotenv`, enforces strict astrophysical false-positive guardrails (`pl_trandep <= 10,000 ppm`, `st_rad <= 1.5 R_Sun`, Fulton radius valley regime, and BLS harmonic verification), and supports a 3-tier execution chain—**Amazon Bedrock** (`converse` API in `me-central-1` with `BEDROCK_FALLBACK_REGION` failover), a **local Ollama GPU mode** (`USE_LOCAL_OLLAMA=true` via zero-dependency `urllib.request`), and a **deterministic offline Markdown fallback**.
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
│   ├── gold/                            # AI-generated TFOP Habitable Zone briefs & vetted CSVs
│   ├── tess_lifetime_records.csv        # Deduplicated (tic_id, toi) lifetime discovery CSV
│   └── LIFETIME_DISCOVERIES.md          # Human-readable lifetime summary & Top 20 HZ table
├── sql/
│   └── habitable_zone_candidates.sql    # Serverless Athena ranking & multi-planet join query
├── src/
│   ├── storage.py                       # Shared S3 / local Silver Parquet lookup helpers
│   ├── ingest_nasa.py                   # NASA TAP API ingestion -> S3 Bronze / Local
│   ├── transform_parquet.py             # Cleaning, physics enrichment -> Snappy Parquet
│   ├── lightcurve_scanner.py            # Multi-core MAST light-curve & BLS transit scanner
│   ├── ctoi_discovery.py                # Blind CTOI discovery sweep, odd/even check & PNG plots
│   ├── lifetime_tracker.py              # Deduplicated lifetime CSV & Markdown generator
│   └── bedrock_analyst.py               # Bedrock Converse / Ollama vetting brief (with fallback)
├── terraform/
│   └── main.tf                          # S3, IAM, Glue Catalog/Crawler & Athena IaC
├── tests/
│   └── test_pipeline.py                 # Offline unit tests
├── .env.example                         # Environment configuration template (Ollama, Bedrock, S3)
├── pyproject.toml                       # Pytest configuration (verbose output & pythonpath)
├── requirements.txt                     # Pinned Python dependencies
└── README.md
```

---

## 🚀 Quick Start

### 1. Configure Environment & Run Local Pipeline (Zero AWS Cost)
```bash
# Install dependencies
pip install -r requirements.txt

# Copy the environment template (configure Ollama, Bedrock, or S3 buckets)
cp .env.example .env

# Step 1: Ingest live confirmed exoplanets & TOI candidates from NASA TAP API
python src/ingest_nasa.py

# Step 2: Clean telemetry, compute habitable-zone & ESI metrics -> Parquet & update lifetime catalog
python src/transform_parquet.py

# Step 3: Run multi-core MAST light-curve & BLS transit verification on Habitable Zone TOIs
# (Optional: pass --limit 10 for a quick test run, or --tic-id 176797879 for a single star)
python src/lightcurve_scanner.py

# Step 4: Generate Gold vetting brief (reads .env automatically for Ollama/Bedrock, or falls back offline)
python src/bedrock_analyst.py

# Step 5 (Optional): Run a blind CTOI discovery sweep on unalerted faint FFI stars
python src/ctoi_discovery.py --limit 25

```

### 2. Run Lint & Offline Unit Tests
```bash
ruff check .
pytest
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
python src/lightcurve_scanner.py
python src/bedrock_analyst.py
```

### 5. Tear Down Resources (FinOps Cleanup)
```bash
cd terraform
terraform destroy
```

---

## 🗺️ Roadmap (Planned Enhancements)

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
| **Amazon Bedrock** | On-demand inference for candidate vetting summaries ($0 if using local Ollama) | ~$0.50 – $1.00 |
| **Total Estimated Spend** | | **< $2.00 / month** |

---

## 👤 Author
**Shawn Lobo**  
*AWS Certified Solutions Architect – Associate | AWS Certified AI Practitioner*  
[GitHub](https://github.com/Shawn-Lobo)
