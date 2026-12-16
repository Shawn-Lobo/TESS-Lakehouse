# TESS-Lakehouse Global CTOI Discovery & Vetting Funnel

_Last updated: 2026-12-16 06:06 UTC (deduplicated by `tic_id` across all `data/gold/ingest_date=*` runs)._

| Funnel Stage | Unique TIC Stars | Share |
|---|---:|---:|
| **0. Cached MAST TIC Target Pool** (`d <= 100 pc`, M/K dwarfs) | 80,850 | 80,319 remaining |
| **1. Blind Sweep Scanned** (`ctoi_discovery.py`) | 531 | 0.66% of pool |
| **2. Flagged CTOI Candidates** (`is_ctoi_candidate == True`) | 124 | 23.4% of scanned |
| **3. Deep-Vetted Total** (`ctoi_vetter.py`) | 125 | — |
| &nbsp;&nbsp;&nbsp;• **PASS** (ExoFOP Dossier Ready) | 0 | 0.0% of vetted |
| &nbsp;&nbsp;&nbsp;• **REVIEW** (Needs Manual Inspection) | 4 | — |
| &nbsp;&nbsp;&nbsp;• **FAIL** (Rejected False Positive) | 121 | — |
| **4. Pending Deep Vetting** | 0 | — |
