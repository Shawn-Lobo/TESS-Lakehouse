# TESS-Lakehouse Global CTOI Discovery & Vetting Funnel

_Last updated: 2026-12-19 15:14 UTC (deduplicated by `tic_id` across all `data/gold/ingest_date=*` runs)._

| Funnel Stage | Unique TIC Stars | Share |
|---|---:|---:|
| **0. Cached MAST TIC Target Pool** (`d <= 100 pc`, M/K dwarfs) | 80,850 | 78,487 remaining |
| **1. Blind Sweep Scanned** (`ctoi_discovery.py`) | 2,363 | 2.92% of pool |
| **2. Flagged CTOI Candidates** (`is_ctoi_candidate == True`) | 479 | 20.3% of scanned |
| **3. Deep-Vetted Total** (`ctoi_vetter.py`) | 456 | — |
| &nbsp;&nbsp;&nbsp;• **PASS** (ExoFOP Dossier Ready) | 0 | 0.0% of vetted |
| &nbsp;&nbsp;&nbsp;• **REVIEW** (Needs Manual Inspection) | 0 | — |
| &nbsp;&nbsp;&nbsp;• **FAIL** (Rejected False Positive) | 456 | — |
| **4. Pending Deep Vetting** | 23 | — |
