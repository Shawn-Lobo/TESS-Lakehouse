# TESS-Lakehouse Global CTOI Discovery & Vetting Funnel

_Last updated: 2026-12-15 06:51 UTC (deduplicated by `tic_id` across all `data/gold/ingest_date=*` runs)._

| Funnel Stage | Unique TIC Stars | Share |
|---|---:|---:|
| **0. Cached MAST TIC Target Pool** (`d <= 100 pc`, M/K dwarfs) | 80,850 | 80,714 remaining |
| **1. Blind Sweep Scanned** (`ctoi_discovery.py`) | 136 | 0.17% of pool |
| **2. Flagged CTOI Candidates** (`is_ctoi_candidate == True`) | 34 | 25.0% of scanned |
| **3. Deep-Vetted Total** (`ctoi_vetter.py`) | 29 | — |
| &nbsp;&nbsp;&nbsp;• **PASS** (ExoFOP Dossier Ready) | 0 | 0.0% of vetted |
| &nbsp;&nbsp;&nbsp;• **REVIEW** (Needs Manual Inspection) | 2 | — |
| &nbsp;&nbsp;&nbsp;• **FAIL** (Rejected False Positive) | 27 | — |
| **4. Pending Deep Vetting** | 5 | — |
