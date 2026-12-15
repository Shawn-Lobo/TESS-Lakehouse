# TESS-Lakehouse Global CTOI Discovery & Vetting Funnel

_Last updated: 2026-12-15 05:27 UTC (deduplicated by `tic_id` across all `data/gold/ingest_date=*` runs)._

| Funnel Stage | Unique TIC Stars | Share |
|---|---:|---:|
| **1. Blind Sweep Scanned** (`ctoi_discovery.py`) | 125 | 100.0% |
| **2. Flagged CTOI Candidates** (`is_ctoi_candidate == True`) | 29 | 23.2% of scanned |
| **3. Deep-Vetted Total** (`ctoi_vetter.py`) | 23 | — |
| &nbsp;&nbsp;&nbsp;• **PASS** (ExoFOP Dossier Ready) | 0 | 0.0% of vetted |
| &nbsp;&nbsp;&nbsp;• **REVIEW** (Needs Manual Inspection) | 1 | — |
| &nbsp;&nbsp;&nbsp;• **FAIL** (Rejected False Positive) | 22 | — |
| **4. Pending Deep Vetting** | 6 | — |
