# 🪐 TESS-Lakehouse: AWS Serverless Exoplanet Data Lakehouse

[![CI Pipeline](https://github.com/Shawn-Lobo/TESS-Lakehouse/actions/workflows/ci.yml/badge.svg)](https://github.com/Shawn-Lobo/TESS-Lakehouse/actions/workflows/ci.yml)
![AWS](https://img.shields.io/badge/AWS-me--central--1-FF9900?logo=amazonwebservices&logoColor=white)
![Terraform](https://img.shields.io/badge/Terraform-IaC-7B42BC?logo=terraform&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)


**TESS-Lakehouse** is an end-to-end **serverless data lakehouse, photometric transit verification, blind exoplanet discovery, deep candidate vetting, and Generative AI portfolio platform** built on AWS. 

This pipeline automates the ingestion, physics enrichment, deduplicated lifetime cataloging, multi-core Box Least Squares (BLS) light-curve vetting, blind CTOI discovery across **~80,850** nearby cool dwarfs, automated multi-sector false-positive vetting, SQL ranking, and AI-assisted vetting of exoplanet telemetry from the **NASA Exoplanet Archive** and **MAST TESS (Transiting Exoplanet Survey Satellite)** mission archives.


Designed around **AWS Well-Architected** principles—**Operational Excellence** (Terraform IaC + GitHub Actions CI/CD & weekly scheduled runs), **Security** (least-privilege IAM roles + private encrypted S3 buckets), and **Cost Optimization / FinOps** (Snappy Parquet, S3 lifecycle tiering, 100 MB Athena scan cutoff, and zero-cost local execution mode).

---

## 🏗️ Cloud Architecture

```mermaid
flowchart LR
    subgraph External["External Data Sources"]
        NASA["NASA Exoplanet Archive<br/>(TAP API - Weekly Thursday Updates)"]
        MAST["MAST TESS Archive<br/>(SPOC / TESS-SPOC / QLP FITS)"]
        EXOFOP["ExoFOP-TESS<br/>(Public CTOI & TIC Crowding)"]
    end

    subgraph Orchestration["Scheduling & Compute"]
        GHA["GitHub Actions / Compute Entrypoints<br/>(Weekly Friday 06:00 UTC)"]
        ING["Python Ingestion Worker<br/>(src/ingest_nasa.py)"]
        ETL["Python ETL & Physics Engine<br/>(src/transform_parquet.py)"]
        BLS["Multi-Core BLS Transit Scanner<br/>(src/lightcurve_scanner.py)"]
        DISC["Blind CTOI Discovery Sweep<br/>(src/ctoi_discovery.py)"]
        VET["Automated Deep CTOI Vetter<br/>(src/ctoi_vetter.py)"]
        LIFE["Lifetime & Funnel Trackers<br/>(lifetime_tracker / ctoi_tracker)"]
    end

    subgraph DataLake["S3 Medallion Data Lake (me-central-1)"]
        B[("S3 Bronze<br/>Raw Hive CSVs + TIC & MAST Cache")]
        S[("S3 Silver<br/>Snappy Parquet + HZ BLS Vetted")]
        G[("S3 Gold & Repo Catalog<br/>AI Briefs, CTOI Dossiers & Funnel Ledgers")]
    end

    subgraph AnalyticsAI["Catalog, SQL & GenAI"]
        GLUE["AWS Glue<br/>Data Catalog & Friday Crawler"]
        ATH["Amazon Athena<br/>Serverless SQL (100 MB Guardrail)"]
        BED["Amazon Bedrock / Local Ollama<br/>Vetting Briefs & NL-to-Athena-SQL"]
    end

    GHA -->|Triggers Weekly| ING
    NASA -->|ADQL / TAP CSV| ING
    ING -->|Raw Snapshots| B
    B --> ETL
    ETL -->|Snappy Parquet| S
    S --> LIFE
    S --> BLS
    MAST -->|2-Min & FFI Flux| BLS
    MAST -->|~80k FFI M/K Dwarfs| DISC
    DISC -->|Flagged CTOIs| VET
    MAST -->|All Available Sectors| VET
    EXOFOP -->|Claim & Dilution Checks| VET
    VET -->|Dossiers & Vetted CSVs| G
    VET --> LIFE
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
* **Resumable Blind CTOI Discovery Engine (`src/ctoi_discovery.py`):** Queries ~80,000 unalerted faint M/K dwarfs (`Tmag 12.5–14.5`, `d <= 100 pc`, `Teff <= 3900 K`) in the MAST TESS Input Catalog (cached locally and in S3 Bronze as Snappy Parquet for sub-second startup), supports batch queuing across runs, runs multi-core BLS transit searches, filters out diluted eclipsing binaries via `2×P` odd-vs.-even transit depth ratios (`>= 0.70`) and planetary depth bounds (`100–10,000 ppm`), and saves phase-folded PNG verification plots alongside `ctoi_discoveries.csv`.
* **Automated Deep CTOI Candidate Vetter (`src/ctoi_vetter.py`):** Vets flagged `is_ctoi_candidate == True` targets across up to 15 official sectors (SPOC -> TESS-SPOC -> QLP, with a background-subtracted, PCA-detrended TESScut FFI cutout fallback and custom image-moment centroid extraction for faint FFI-only stars) before ExoFOP submission—trimming `1.5 d` off orbit boundaries and masking high-jitter chunks to reject momentum-dump ramps (`~13.7 d` / `~27.4 d`), enforcing a Keplerian transit duty-cycle guardrail (`<= 10%` and `<= 1.5×` equatorial limit) to reject starspot rotation, checking individual un-folded epoch consistency (`t0 + n * P`) and held-out latest-sector recovery, measuring both in-aperture `mom_centr1/2` shifts (`<= 2.0"`) and full-cutout `(Out-of-Transit - In-Transit)` pixel-level difference-image centroids (`<= 0.75 px` / `~15.75"`, catching edge-of-aperture Nearby Eclipsing Binaries), verifying unclaimed periods on ExoFOP-TESS and TIC neighbor dilution within `42"`, and generating diagnostic PNGs (including Direct & Difference SNR heatmaps), ExoFOP Markdown dossiers (`BTJD -> BJD_TDB`), and ExoFOP bulk-upload CSVs (`TIC<id>_0X_ctoi.csv`) for every `PASS` candidate.
* **Global CTOI Discovery & Vetting Funnel Ledger (`src/ctoi_tracker.py`):** Aggregates and deduplicates all `data/gold/ingest_date=*/ctoi_discoveries.csv` and `ctoi_vetted_results.csv` runs by `tic_id` into `data/ctoi_tracker.csv` and `data/CTOI_TRACKER.md`, tracking cumulative scanned stars, flagged CTOIs, and `PASS` / `REVIEW` / `FAIL` verdicts—and automatically generating both the Markdown dossier and ExoFOP `TIC<id>_0X_ctoi.csv` bulk-upload file whenever a `REVIEW` candidate is manually promoted to `PASS`.
* **Upstream SLA-Aligned Scheduling (FinOps):** Because the NASA Exoplanet Archive publishes confirmed catalog updates weekly on Thursdays, the automated GitHub Actions pipeline runs every **Friday at 06:00 UTC** (`0 6 * * 5`), followed by the AWS Glue Crawler at **06:30 UTC** (`cron(30 6 ? * FRI *)`).
* **Medallion Architecture & Columnar Storage:** Raw TAP dumps are preserved in **S3 Bronze** (30-day lifecycle transition to `STANDARD_IA`, 365-day expiration), enriched with stellar luminosity, habitable-zone flags, rocky-size classification, Earth Similarity Index (ESI), and BLS transit metrics in Snappy-compressed **Apache Parquet** (**S3 Silver**), and exported as human-readable CSVs and AI briefs in **S3 Gold**.
* **Deduplicated Multi-Planet Lifetime Catalog:** `src/lifetime_tracker.py` maintains `data/tess_lifetime_records.csv` deduplicated by composite `(tic_id, toi)`—preserving multiple planet candidates orbiting the same host star while tracking `first_seen_date` and `last_seen_date`—and renders `data/LIFETIME_DISCOVERIES.md`.
* **Regional Alignment (`me-central-1`) & 3-Tier AI Fallback:** All Terraform resources target `me-central-1`. `src/bedrock_analyst.py` automatically loads `.env` via `python-dotenv`, enforces strict astrophysical false-positive guardrails (`pl_trandep <= 10,000 ppm`, `st_rad <= 1.5 R_Sun`, Fulton radius valley regime, and BLS harmonic verification), and supports a 3-tier execution chain—**Amazon Bedrock** (`converse` API in `me-central-1` with `BEDROCK_FALLBACK_REGION` failover), a **local Ollama GPU mode** (`USE_LOCAL_OLLAMA=true` via zero-dependency `urllib.request`), and a **deterministic offline Markdown fallback**.
* **Natural-Language-to-Athena-SQL (`src/bedrock_analyst.py --ask`):** Translates plain-English astrophysics questions into validated, read-only `tess_lakehouse_db` SQL queries via Amazon Bedrock or local Ollama (`qwen2.5-coder:14b`), enforces strict keyword/schema guardrails and `LIMIT` caps, executes against Amazon Athena (`100 MB` workgroup scan guardrail) or local Silver Parquet tables at `$0` cost, and generates a grounded plain-English summary.
* **100% Infrastructure as Code (Terraform):** S3 buckets, encryption, public access blocks, lifecycle rules, IAM least-privilege policies, Glue Catalog/Crawler, and Athena Workgroup (100 MB scan cutoff) are declared in `terraform/main.tf`.

---

## 🔭 Vetting Case Study: Catching an Edge-of-Aperture Nearby Eclipsing Binary (`TIC 354032501`)

During a blind CTOI discovery and deep-vetting sweep over faint M/K dwarfs (`Tmag 12.5–14.5`, `d <= 100 pc`), **TESS-Lakehouse** flagged a high-SNR (`23.08`), 6-transit periodic signal (`P = 1.627028 d`, `Depth = 5908.6 ppm`) on the M-dwarf **TIC 354032501** (`Tmag = 12.53`, `Teff = 3627 K`, `d = 97.1 pc`) that initially passed every 1D light-curve and in-aperture `mom_centr1/2` check (`0.08"` shift):

* **Why Standard In-Aperture Centroids Missed It:** `SPOC` `mom_centr1/2` tracks the center of light only inside the small target photometric aperture, missing deep eclipses from faint neighbors sitting just outside the aperture edge whose PSF wings spill into the target pixels.
* **Pixel-Level Difference-Image Catch (`diff_image: FAIL`):** Adding full-cutout `(Out-of-Transit - In-Transit)` pixel difference imaging (`check_difference_image_centroid`) immediately localized the dimming (`SNR ≈ 50` peak) to an unresolved southern neighbor **`~2.4 px` (`~50"`) away** from TIC 354032501, automatically reclassifying the candidate from `PASS` to `FAIL` (`NEB`) before submission.

### Automated Vetting Output (`src/ctoi_vetter.py`)
```text
[1/1] TIC 354032501  P=1.62508 d
    duty_cycle         PASS   duty cycle 5.1% within Keplerian limit
    transit_shape      PASS   U/box-shaped profile (ratio 1.11) and balanced epoch SNRs
    odd_even           PASS   odd/even ratio 0.85 and no secondary eclipse (SNR -1.5)
    epoch_consistency  PASS   6/6 clean windows show a dip
    out_of_sample      PASS   sector 75: 6/6 predicted transits confirmed
    centroid           PASS   centroid shift 0.08" <= 2.0" over 6 transits
    diff_image         FAIL   NEB offset 2.41 px (50.6") > 0.75 px (diff centroid (5.8, 2.9) vs target (5.1, 5.3))
    exofop_ctoi        PASS   1 other public entr(ies) on this TIC, none at this period
    contamination      PASS   neighbour flux ratio 0.209 within 2 px
  -> verdict: FAIL
```

### Diagnostic Verification Plots (Including Pixel Difference SNR)

![TIC 354032501 Individual Transits, Difference Image & Automated Vetting Summary](docs/images/TIC354032501_transits.png)

![TIC 354032501 Sector 75 Trimmed Light Curve](docs/images/TIC354032501_sectors.png)



### Automated Vetting Output (`src/ctoi_vetter.py`)
```text
[1/4] TIC 354032501  P=1.62508 d
    duty_cycle         PASS   duty cycle 5.1% within Keplerian limit
    transit_shape      PASS   U/box-shaped profile (ratio 1.11) and balanced epoch SNRs
    odd_even           PASS   odd/even ratio 0.85 and no secondary eclipse (SNR -1.5)
    epoch_consistency  PASS   6/6 clean windows show a dip
    out_of_sample      PASS   sector 75: 6/6 predicted transits confirmed
    centroid           PASS   centroid shift 0.08" <= 2.0" over 6 transits
    exofop_ctoi        PASS   1 other public entr(ies) on this TIC, none at this period
    contamination      PASS   neighbour flux ratio 0.209 within 2 px
  -> verdict: PASS
```

### Diagnostic Verification Plots

![TIC 354032501.02 Individual Transits & Automated Vetting Summary](docs/images/TIC354032501_transits.png)

![TIC 354032501.02 Sector 75 Trimmed Light Curve](docs/images/TIC354032501_sectors.png)


## 📂 Repository Structure

```text
TESS-Lakehouse/
├── .github/
│   └── workflows/
│       ├── ci.yml                       # Ruff lint, Pytest offline suite & Terraform validate
│       └── pipeline.yml                 # Scheduled Friday pipeline & lifetime catalog updates
├── data/
│   ├── gold/                            # AI briefs, vetted CSVs, ExoFOP dossiers & TIC<id>_0X_ctoi.csv uploads
│   ├── tess_lifetime_records.csv        # Deduplicated (tic_id, toi) lifetime discovery CSV
│   ├── LIFETIME_DISCOVERIES.md          # Human-readable lifetime summary & Top 20 HZ table
│   ├── ctoi_tracker.csv                 # Cumulative CTOI sweep & vetting funnel metrics
│   └── CTOI_TRACKER.md                  # Human-readable global CTOI discovery/vetting tracker
├── sql/
│   └── habitable_zone_candidates.sql    # Serverless Athena ranking & multi-planet join query
├── scripts/
│   ├── run_daily_ctoi.bat               # Interactive multi-batch CTOI sweep + deep vetting with [R]etry & session logging
│   └── run_weekly_pipeline.bat          # Weekly NASA ETL, BLS scan & AI brief with stage [R]etry & runtime logging
├── src/
│   ├── storage.py                       # Shared S3 / local Silver Parquet lookup helpers
│   ├── lambda_handler.py                # AWS Lambda entrypoint orchestrating weekly Bronze/Silver ETL
│   ├── ingest_nasa.py                   # NASA TAP API ingestion -> S3 Bronze / Local
│   ├── transform_parquet.py             # Cleaning, physics enrichment -> Snappy Parquet
│   ├── lightcurve_scanner.py            # Multi-core MAST light-curve & BLS transit scanner
│   ├── ctoi_discovery.py                # Resumable blind CTOI discovery sweep & odd/even check
│   ├── ctoi_vetter.py                   # Multi-sector deep CTOI vetter, dossier & ExoFOP CSV builder
│   ├── ctoi_tracker.py                  # Global CTOI funnel ledger & manual review promotion CLI
│   ├── lifetime_tracker.py              # Deduplicated lifetime CSV & Markdown generator
│   └── bedrock_analyst.py               # Bedrock Converse / Ollama vetting brief (with fallback)
├── terraform/
│   └── main.tf                          # S3, IAM, Glue Catalog/Crawler & Athena IaC
├── tests/
│   └── test_pipeline.py                 # Offline unit tests
├── .env.example                         # Environment configuration template (Ollama, Bedrock, S3)
├── pyproject.toml                       # Pytest configuration (strict warning filters, verbose output & pythonpath)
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
python src/bedrock_analyst.py --ask "Which unconfirmed rocky habitable zone candidates are within 40 parsecs?"

# Step 5 (Optional): Run a resumable blind CTOI discovery batch & automated deep vetting
python src/ctoi_discovery.py
python src/ctoi_vetter.py

```

### Windows Automation Scripts (`scripts/`)
Both scripts work natively in **PowerShell 7** and **Command Prompt**, feature stage-isolated `[R]etry` recovery on transient MAST/TAP errors, and append run summaries (`Started`, `Finished`, `Elapsed`, `Status`) to gitignored local logs (`logs\daily_sweep.log` and `logs\weekly_pipeline.log`). Pass `--nopause` for unattended **Windows Task Scheduler** execution:

```bat
:: Interactive multi-batch CTOI discovery sweep (100 stars/batch) + automated deep vetting
scripts\run_daily_ctoi.bat

:: Weekly NASA TAP ingestion, Silver Parquet transform, BLS scan & AI vetting brief
:: Recommended: Fridays at 10:00 AM GST (06:00 UTC) — catches NASA's Thursday US Pacific weekly release 30 mins before the 06:30 UTC Glue Crawler
scripts\run_weekly_pipeline.bat
```


### 2. Run Lint & Offline Unit Tests
```bash
ruff check --ignore UP src tests
pytest -v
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

- **Terraform Wiring for AWS Lambda & EventBridge:** Wire the `src/lambda_handler.py` entrypoint into `terraform/main.tf` with a container image or layer and EventBridge cron rule for serverless Friday runs.
- **Multi-Survey Discovery Expansion (Roman, PLATO, K2/Kepler):** Extend BLS sweeps to archival K2/Kepler light curves and upcoming Nancy Grace Roman and PLATO survey datasets.
- **Multi-Mission Vetting Cross-Match (Gaia, ZTF, HST/JWST):** Query Gaia DR3/DR4 astrometry (`RUWE`), ZTF baselines, and archival HST/JWST observations on MAST to rule out close binaries and flag atmospheric targets.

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
