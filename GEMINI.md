# TESS-Lakehouse Project Context & Rules

## 1. Purpose & Goal
**TESS-Lakehouse** is a cloud data engineering and exoplanet analytics portfolio project.
- Ingests live space telescope observation data from NASA's Exoplanet Archive / TESS (Transiting Exoplanet Survey Satellite) TAP API (`pscomppars` and `toi` tables).
- Processes, cleans, and classifies exoplanet candidates (computing stellar luminosity, habitable-zone flags, rocky/terrestrial flags, planet class, and Earth Similarity Index / ESI).
- Stores data in an AWS S3 Bronze / Silver / Gold medallion lakehouse.
- Generates AI analytical vetting briefs via Amazon Bedrock (with deterministic offline fallback).

## 2. Tech Stack & Architecture
- **Python (`src/`):**
  - `src/ingest_nasa.py`: NASA TAP API ingestion to S3 Bronze or local `data/bronze/` (Hive-partitioned CSVs by `ingest_date=YYYY-MM-DD`).
  - `src/transform_parquet.py`: Cleaning, deduplication, physics feature enrichment, and Snappy-compressed Parquet export to S3 Silver or local `data/silver/`.
  - `src/bedrock_analyst.py`: Top habitable-zone candidate retrieval and Amazon Bedrock (`converse` API) vetting brief generation to S3 Gold or local `data/gold/` (offline fallback when `ENABLE_BEDROCK` is not `"true"`).
  - Deduplicated lifetime tracking: Maintains `data/tess_lifetime_records.csv` and `data/LIFETIME_DISCOVERIES.md`.
- **SQL (`sql/`):**
  - `sql/habitable_zone_candidates.sql`: Amazon Athena (Trino/Presto) ranking query over `tess_lakehouse_db.confirmed_planets` and `tess_lakehouse_db.tess_candidates`.
- **Terraform (`terraform/main.tf`):**
  - Infrastructure as Code targeting AWS region `me-central-1` (Middle East - UAE) for S3 Bronze/Silver/Gold buckets, Bronze FinOps lifecycle policies, AWS Glue Data Catalog (`tess_lakehouse_db`) & Crawler, Athena Workgroup (`tess-lakehouse-workgroup`, 100 MB scan guardrail), and least-privilege IAM roles.
- **GitHub Actions (`.github/workflows/`):**
  - CI/CD for Python linting (`ruff`), offline unit testing (`pytest`), Terraform formatting/validation, and scheduled automated pipeline runs.

## 3. Key Requirements & Constraints
- **AWS Region:** Keep all AWS resources compatible with `me-central-1`.
- **Lifetime Discovery Records:**
  - Maintain a deduplicated lifetime record of discoveries in `data/tess_lifetime_records.csv` (deduplicated by `tic_id` / TOI).
  - Maintain a human-readable summary in `data/LIFETIME_DISCOVERIES.md`.
- **Quality & Validation Gates:**
  - All Python changes must pass `ruff check --ignore UP src tests` and `PYTHONPATH=. pytest -v`.
  - All Terraform changes must pass `terraform fmt -check`, `terraform init -backend=false`, and `terraform validate` (run from `terraform/`).
  - Keep unit tests offline-safe (no live AWS credentials or network calls required).
