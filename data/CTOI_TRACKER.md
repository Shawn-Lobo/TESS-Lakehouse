# TESS-Lakehouse Global CTOI Discovery & Vetting Funnel

_Last updated: 2026-12-18 09:01 UTC (deduplicated by `tic_id` across all `data/gold/ingest_date=*` runs)._

| Funnel Stage | Unique TIC Stars | Share |
|---|---:|---:|
| **0. Cached MAST TIC Target Pool** (`d <= 100 pc`, M/K dwarfs) | 80,850 | 79,550 remaining |
| **1. Blind Sweep Scanned** (`ctoi_discovery.py`) | 1,300 | 1.61% of pool |
| **2. Flagged CTOI Candidates** (`is_ctoi_candidate == True`) | 278 | 21.4% of scanned |
| **3. Deep-Vetted Total** (`ctoi_vetter.py`) | 278 | — |
| &nbsp;&nbsp;&nbsp;• **PASS** (ExoFOP Dossier Ready) | 0 | 0.0% of vetted |
| &nbsp;&nbsp;&nbsp;• **REVIEW** (Needs Manual Inspection) | 0 | — |
| &nbsp;&nbsp;&nbsp;• **FAIL** (Rejected False Positive) | 278 | — |
| **4. Pending Deep Vetting** | 0 | — |
