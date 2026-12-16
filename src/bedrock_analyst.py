import argparse
import io
import json
import logging
import os
import re
import sqlite3
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.error import URLError

import boto3
import pandas as pd
from botocore.exceptions import BotoCoreError, ClientError
from dotenv import load_dotenv

load_dotenv()

try:
    from src.storage import read_latest_silver_parquet
except ImportError:
    from storage import read_latest_silver_parquet

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger("tess_lakehouse.bedrock")

DEFAULT_MODEL_ID = "anthropic.claude-3-haiku-20240307-v1:0"
DEFAULT_BEDROCK_REGION = "me-central-1"
DEFAULT_BEDROCK_FALLBACK_REGION = "us-east-1"
DEFAULT_ATHENA_DATABASE = "tess_lakehouse_db"
DEFAULT_ATHENA_WORKGROUP = "tess-lakehouse-workgroup"

SYSTEM_PROMPT = """
You are an expert exoplanet astrophysicist assisting the TESS Follow-up Observing Program (TFOP).
Analyze the provided JSON telemetry of unconfirmed TESS Objects of Interest (TOIs) that fall within
the conservative Habitable Zone.

Rules:
1. Ground your analysis strictly in the provided telemetry. Copy numeric values verbatim from each candidate's exact JSON object—never blend or swap fields between different TOIs, and do not invent values or outside claims.
2. Rank the top 3 candidates for follow-up radial velocity or JWST transmission spectroscopy, prioritizing candidates with bls_verified = true.
3. Explain why each candidate stands out (Earth Similarity Index, insolation flux, host star temperature, distance).
4. Evaluate astrophysical false-positive risks using strict quantitative thresholds:
   - Flag deep transits ONLY if pl_trandep > 10,000 ppm (eclipsing binary regime); if pl_trandep <= 10,000 ppm, explicitly state that the transit depth is normal and consistent with a planetary radius.
   - Flag evolved/giant host stars ONLY if st_rad > 1.5 R_Sun (which dilutes transit depth and underestimates planet radius).
   - Report the candidate's pre-computed radius_regime field directly to distinguish rocky terrestrial planets (<= 1.8 R_Earth) from volatile-rich sub-Neptunes (> 1.8 R_Earth) above the Fulton radius valley.
5. Evaluate independent Box Least Squares (BLS) light-curve verification metrics:
   - Report bls_sde, bls_period_days, and whether bls_verified is true (SDE >= 7.0).
   - If period_match_catalog is true and period_harmonic_multiple == 1, note a direct 1:1 orbital period confirmation against pl_orbper.
   - If period_match_catalog is true and period_harmonic_multiple > 1, explain that BLS recovered an exact integer sub-harmonic (1/N multiple) of the catalog duo-transit/long-period baseline.
   - If period_match_catalog is false despite bls_verified being true, note that BLS likely locked onto an inner sibling planet in a multi-planet system or that pl_orbper is an unrefined multi-year gap.
6. Output clean Markdown suitable for a scientific vetting brief.
""".strip()

ATHENA_SCHEMA_PROMPT = """
You are an expert AWS Athena (Trino/Presto SQL) data engineer for the TESS-Lakehouse catalog.
Convert the user's astrophysics question into a single, valid, read-only SQL query against database `tess_lakehouse_db`.

Available tables and columns:
1. `tess_lakehouse_db.tess_candidates` (unconfirmed & dispositioned TESS TOIs):
   - `toi` (VARCHAR), `tic_id` (VARCHAR), `tfopwg_disp` (VARCHAR: 'PC', 'CP', 'KP', 'FP', 'APC', 'FA')
   - `pl_rade` (DOUBLE, Earth radii), `pl_orbper` (DOUBLE, days), `pl_insol` (DOUBLE, Earth flux), `pl_eqt` (DOUBLE, K), `pl_trandep` (DOUBLE, ppm)
   - `st_teff` (DOUBLE, K), `st_rad` (DOUBLE, Solar radii), `sy_dist` (DOUBLE, parsecs)
   - `planet_class` (VARCHAR: 'Earth-size', 'Super-Earth', 'Sub-Neptune', 'Neptune-size', 'Gas Giant')
   - `is_unconfirmed_pc` (BOOLEAN), `is_habitable_zone` (BOOLEAN), `is_rocky_candidate` (BOOLEAN), `is_earth_like_candidate` (BOOLEAN)
   - `stellar_luminosity_solar` (DOUBLE), `earth_similarity_index` (DOUBLE, 0 to 1)
2. `tess_lakehouse_db.confirmed_planets` (NASA Exoplanet Archive confirmed planets):
   - `pl_name` (VARCHAR), `hostname` (VARCHAR), `tic_id` (VARCHAR), `disc_year` (INTEGER), `discoverymethod` (VARCHAR)
   - `pl_rade` (DOUBLE), `pl_bmasse` (DOUBLE), `pl_orbper` (DOUBLE), `pl_insol` (DOUBLE), `pl_eqt` (DOUBLE)
   - `st_teff` (DOUBLE), `st_rad` (DOUBLE), `sy_dist` (DOUBLE), `planet_class` (VARCHAR)
   - `is_habitable_zone` (BOOLEAN), `is_rocky_candidate` (BOOLEAN), `is_earth_like_candidate` (BOOLEAN), `earth_similarity_index` (DOUBLE)
3. `tess_lakehouse_db.tess_hz_vetted` (Habitable Zone TOIs enriched with Box Least Squares light-curve metrics):
   - All columns from `tess_candidates` plus: `sectors_analyzed` (INTEGER), `bls_period_days` (DOUBLE), `bls_duration_hours` (DOUBLE), `bls_depth_ppm` (DOUBLE), `bls_sde` (DOUBLE), `period_match_catalog` (BOOLEAN), `period_harmonic_multiple` (INTEGER), `bls_verified` (BOOLEAN)

Strict Rules:
- Return ONLY raw SQL (no markdown fences, no commentary, no trailing semicolon).
- Only generate read-only `SELECT` or `WITH` queries.
- Always qualify tables with `tess_lakehouse_db.` (e.g., `FROM tess_lakehouse_db.tess_candidates`).
- Always include a `LIMIT` clause (<= 50) to stay well within the 100 MB Athena workgroup scan guardrail.
- Unconfirmed status: When the user asks for "not confirmed", "unconfirmed", or "candidate" planets, ALWAYS include `is_unconfirmed_pc = TRUE` in the `WHERE` clause.
- Unit conversion: `sy_dist` is stored in **parsecs** (1 parsec = 3.26156 light-years). If the user asks "within N light-years (`ly`)", ALWAYS use `sy_dist <= N / 3.26156` (e.g., `within 100ly` -> `sy_dist <= 30.66`).
- "Earth-like" mapping: When the user asks for "Earth-like" planets, filter on `is_earth_like_candidate = TRUE` (which covers both Earth-size and small rocky Super-Earths up to 1.6 R_Earth in the Habitable Zone), NOT `planet_class = 'Earth-size'`.

""".strip()

_FORBIDDEN_SQL_KEYWORDS = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|TRUNCATE|MERGE|REPLACE|GRANT|REVOKE|MSCK|CALL|EXEC|EXECUTE|VACUUM|PRAGMA|ATTACH|DETACH)\b",
    re.IGNORECASE,
)
_ALLOWED_TABLES = {"tess_candidates", "confirmed_planets", "tess_hz_vetted"}


class SQLValidationError(ValueError):
    """Raised when generated SQL fails read-only or schema safety guardrails."""


def validate_athena_sql(raw_sql: str, default_limit: int = 25) -> str:
    """Validate that generated SQL is a single read-only query targeting allowed lakehouse tables."""
    cleaned = raw_sql.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:sql)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    cleaned = cleaned.strip().rstrip(";").strip()

    if not cleaned:
        raise SQLValidationError("Generated SQL query is empty.")
    if ";" in cleaned:
        raise SQLValidationError("Multiple SQL statements are not allowed.")
    if not re.match(r"^(SELECT|WITH)\b", cleaned, flags=re.IGNORECASE):
        raise SQLValidationError("Only read-only SELECT or WITH queries are permitted.")
    if _FORBIDDEN_SQL_KEYWORDS.search(cleaned):
        raise SQLValidationError("Query contains forbidden write or administrative SQL keywords.")

    referenced = re.findall(
        r"\b(?:FROM|JOIN)\s+(?:tess_lakehouse_db\.)?([a-zA-Z_][a-zA-Z0-9_]*)",
        cleaned,
        flags=re.IGNORECASE,
    )
    cte_names = set(
        re.findall(r"\bWITH\s+([a-zA-Z_][a-zA-Z0-9_]*)\s+AS\s*\(", cleaned, flags=re.IGNORECASE)
        + re.findall(r",\s*([a-zA-Z_][a-zA-Z0-9_]*)\s+AS\s*\(", cleaned, flags=re.IGNORECASE)
    )
    unknown_tables = [
        t for t in referenced if t.lower() not in _ALLOWED_TABLES and t not in cte_names
    ]
    if unknown_tables:
        raise SQLValidationError(f"Query references unauthorized table(s): {unknown_tables}")

    if not re.search(r"\bLIMIT\s+\d+\b", cleaned, flags=re.IGNORECASE):
        cleaned = f"{cleaned}\nLIMIT {default_limit}"

    return cleaned

def _generate_fallback_sql(question: str) -> str:
    """Deterministic keyword-based SQL generator when Bedrock and Ollama are disabled."""
    q = question.lower()
    if re.search(r"\bconfirmed\b", q):
        where_clauses = ["is_habitable_zone = 1"] if "habitable" in q else ["1 = 1"]
        if "rocky" in q:
            where_clauses.append("is_rocky_candidate = 1")
        return (
            "SELECT pl_name, hostname, tic_id, planet_class, ROUND(pl_rade, 2) AS radius_earth, "
            "ROUND(pl_insol, 3) AS insolation_flux, ROUND(sy_dist, 1) AS distance_pc, "
            "ROUND(earth_similarity_index, 3) AS esi_score\n"
            "FROM tess_lakehouse_db.confirmed_planets\n"
            f"WHERE {' AND '.join(where_clauses)}\n"
            "ORDER BY earth_similarity_index DESC, sy_dist ASC\n"
            "LIMIT 20"
        )

    table = (
        "tess_lakehouse_db.tess_hz_vetted"
        if ("bls" in q or "vetted" in q or "sde" in q)
        else "tess_lakehouse_db.tess_candidates"
    )
    where_clauses = ["is_unconfirmed_pc = 1", "is_habitable_zone = 1"]
    if "rocky" in q or "earth" in q:
        where_clauses.append("is_rocky_candidate = 1")
    dist_pc_match = re.search(r"(?:within|<|<=|under)\s*(\d+(?:\.\d+)?)\s*(?:pc|parsec)", q)
    dist_ly_match = re.search(r"(?:within|<|<=|under)\s*(\d+(?:\.\d+)?)\s*(?:ly|light[- ]?year)", q)
    if dist_pc_match:
        where_clauses.append(f"sy_dist <= {float(dist_pc_match.group(1))}")
    elif dist_ly_match:
        where_clauses.append(f"sy_dist <= {round(float(dist_ly_match.group(1)) / 3.26156, 2)}")


    return (
        "SELECT toi, tic_id, planet_class, ROUND(pl_rade, 2) AS radius_earth, "
        "ROUND(pl_orbper, 2) AS period_days, ROUND(pl_insol, 3) AS insolation_flux, "
        "ROUND(sy_dist, 1) AS distance_pc, ROUND(earth_similarity_index, 3) AS esi_score\n"
        f"FROM {table}\n"
        f"WHERE {' AND '.join(where_clauses)}\n"
        "ORDER BY earth_similarity_index DESC, sy_dist ASC\n"
        "LIMIT 20"
    )


def _invoke_llm_text(
    system_prompt: str,
    user_message: str,
    model_id: str = DEFAULT_MODEL_ID,
    region_name: str | None = None,
    fallback_region: str | None = None,
    max_tokens: int = 1200,
) -> str | None:
    """Shared 2-tier AI text helper: Amazon Bedrock (with region failover) -> Local Ollama."""
    use_bedrock = os.getenv("ENABLE_BEDROCK", "false").lower() == "true"
    use_ollama = os.getenv("USE_LOCAL_OLLAMA", "false").lower() == "true"

    if use_bedrock:
        primary_region = (
            region_name
            or os.getenv("BEDROCK_REGION")
            or os.getenv("AWS_REGION")
            or DEFAULT_BEDROCK_REGION
        ).strip()
        secondary_region = (
            fallback_region
            if fallback_region is not None
            else os.getenv("BEDROCK_FALLBACK_REGION", DEFAULT_BEDROCK_FALLBACK_REGION)
        ).strip()

        regions_to_try = [primary_region]
        if secondary_region and secondary_region != primary_region:
            regions_to_try.append(secondary_region)

        for region in regions_to_try:
            try:
                logger.info("Invoking Amazon Bedrock model '%s' in region '%s'...", model_id, region)
                client = boto3.client("bedrock-runtime", region_name=region)
                response = client.converse(
                    modelId=model_id,
                    system=[{"text": system_prompt}],
                    messages=[{"role": "user", "content": [{"text": user_message}]}],
                    inferenceConfig={
                        "maxTokens": max_tokens,
                        "temperature": 0.1,
                        "topP": 0.9,
                    },
                )
                return response["output"]["message"]["content"][0]["text"]
            except (ClientError, BotoCoreError) as exc:
                logger.warning("Bedrock invocation failed in region '%s' (%s).", region, exc)

    if use_ollama:
        return invoke_local_ollama_analyst(user_message, system_prompt=system_prompt)

    return None


def generate_athena_sql(
    question: str,
    model_id: str = DEFAULT_MODEL_ID,
    region_name: str | None = None,
    fallback_region: str | None = None,
) -> str:
    """Translate a natural-language astrophysics question into validated Athena SQL."""
    if not question or not question.strip():
        raise ValueError("Question must be a non-empty string.")

    raw_sql = _invoke_llm_text(
        system_prompt=ATHENA_SCHEMA_PROMPT,
        user_message=f"Question: {question.strip()}",
        model_id=model_id,
        region_name=region_name,
        fallback_region=fallback_region,
        max_tokens=600,
    )
    if not raw_sql:
        logger.info("Bedrock/Ollama disabled or unavailable; using deterministic SQL generator.")
        raw_sql = _generate_fallback_sql(question)

    return validate_athena_sql(raw_sql)


def _execute_sql_locally(sql: str, silver_bucket: str | None = None) -> pd.DataFrame:
    """Execute validated read-only SQL against local Silver Parquet tables via in-memory SQLite."""
    sqlite_sql = re.sub(r"\btess_lakehouse_db\.", "", sql, flags=re.IGNORECASE)
    sqlite_sql = re.sub(r"\bTRUE\b", "1", sqlite_sql, flags=re.IGNORECASE)
    sqlite_sql = re.sub(r"\bFALSE\b", "0", sqlite_sql, flags=re.IGNORECASE)

    with sqlite3.connect(":memory:") as conn:
        for table_name in _ALLOWED_TABLES:
            try:
                df = read_latest_silver_parquet(table_name, silver_bucket=silver_bucket)
                df.to_sql(table_name, conn, index=False, if_exists="replace")
            except FileNotFoundError:
                continue
        return pd.read_sql_query(sqlite_sql, conn)


def execute_athena_sql(
    sql: str,
    database: str = DEFAULT_ATHENA_DATABASE,
    workgroup: str | None = None,
    gold_bucket: str | None = None,
    silver_bucket: str | None = None,
    poll_interval: float = 1.0,
    timeout_sec: float = 60.0,
) -> pd.DataFrame:
    """Run validated SQL on Amazon Athena when enabled, or locally on Silver Parquet otherwise."""
    validated_sql = validate_athena_sql(sql)
    use_athena = os.getenv("EXECUTE_ATHENA", "false").lower() == "true"
    target_gold = (gold_bucket or os.getenv("GOLD_BUCKET_NAME", "")).strip()
    target_wg = (workgroup or os.getenv("ATHENA_WORKGROUP", DEFAULT_ATHENA_WORKGROUP)).strip()

    if not use_athena or not target_gold:
        logger.info("Executing validated SQL locally against Silver Parquet tables.")
        return _execute_sql_locally(validated_sql, silver_bucket=silver_bucket)

    region = (
        os.getenv("BEDROCK_REGION")
        or os.getenv("AWS_REGION")
        or DEFAULT_BEDROCK_REGION
    ).strip()
    athena = boto3.client("athena", region_name=region)
    s3 = boto3.client("s3", region_name=region)

    resp = athena.start_query_execution(
        QueryString=validated_sql,
        QueryExecutionContext={"Database": database},
        WorkGroup=target_wg,
        ResultConfiguration={"OutputLocation": f"s3://{target_gold}/athena-results/"},
    )
    exec_id = resp["QueryExecutionId"]
    deadline = time.monotonic() + timeout_sec

    while time.monotonic() < deadline:
        status_resp = athena.get_query_execution(QueryExecutionId=exec_id)
        state = status_resp["QueryExecution"]["Status"]["State"]
        if state == "SUCCEEDED":
            out_uri = status_resp["QueryExecution"]["ResultConfiguration"]["OutputLocation"]
            _, _, bucket_and_key = out_uri.partition("s3://")
            out_bucket, _, out_key = bucket_and_key.partition("/")
            obj = s3.get_object(Bucket=out_bucket, Key=out_key)
            return pd.read_csv(io.BytesIO(obj["Body"].read()))
        if state in ("FAILED", "CANCELLED"):
            reason = status_resp["QueryExecution"]["Status"].get("StateChangeReason", state)
            raise RuntimeError(f"Athena query {state}: {reason}")
        time.sleep(poll_interval)

    raise TimeoutError(f"Athena query {exec_id} exceeded {timeout_sec}s timeout.")

SQL_SUMMARY_PROMPT = """
You are an expert exoplanet data analyst for TESS-Lakehouse.
Given the user's astrophysics question, the executed SQL query, and the returned rows (in JSON),
provide a concise, accurate, plain-English answer (3-5 sentences or crisp bullet points).
Note: `sy_dist` is in **parsecs** (1 parsec = 3.26156 light-years; multiply `sy_dist` by 3.26156 when stating light-years), `pl_rade` is in Earth radii, and `pl_orbper` is in days.
Ground every number strictly in the returned rows—never invent or extrapolate missing values.
""".strip()


def summarize_sql_results(
    question: str,
    sql: str,
    df: pd.DataFrame,
    model_id: str = DEFAULT_MODEL_ID,
    region_name: str | None = None,
    fallback_region: str | None = None,
) -> str:
    """Generate a concise natural-language summary of the SQL query results."""
    if df.empty:
        return f"No records in `tess_lakehouse_db` matched your question: \"{question.strip()}\"."

    preview_json = df.head(25).to_json(orient="records", indent=2)
    user_message = (
        f"Question: {question.strip()}\n\n"
        f"Executed SQL:\n```sql\n{sql}\n```\n\n"
        f"Returned Rows ({len(df)} total):\n```json\n{preview_json}\n```"
    )

    summary = _invoke_llm_text(
        system_prompt=SQL_SUMMARY_PROMPT,
        user_message=user_message,
        model_id=model_id,
        region_name=region_name,
        fallback_region=fallback_region,
        max_tokens=600,
    )
    if summary:
        return summary.strip()

    # Deterministic offline fallback when Bedrock and Ollama are disabled
    first_row = df.iloc[0].to_dict()
    highlights = ", ".join(f"{k}={v}" for k, v in list(first_row.items())[:5])
    return f"Found **{len(df)}** matching row(s) in `tess_lakehouse_db`. Top result: {highlights}."


def ask_lakehouse(
    question: str,
    silver_bucket: str | None = None,
    gold_bucket: str | None = None,
) -> tuple[str, pd.DataFrame, str]:
    """End-to-end Natural-Language-to-SQL assistant: Question -> SQL -> DataFrame -> Summary."""
    sql = generate_athena_sql(question)
    results_df = execute_athena_sql(
        sql,
        gold_bucket=gold_bucket,
        silver_bucket=silver_bucket,
    )
    summary = summarize_sql_results(question, sql, results_df)
    return sql, results_df, summary


def load_top_candidates(
    limit: int = 10,
    silver_bucket: str | None = None,
) -> list[dict[str, Any]]:
    """Retrieve top unconfirmed Habitable Zone TESS candidates (with BLS metrics if available)."""
    try:
        df = read_latest_silver_parquet("tess_hz_vetted", silver_bucket=silver_bucket)
    except FileNotFoundError:
        df = read_latest_silver_parquet("tess_candidates", silver_bucket=silver_bucket)

    if "is_unconfirmed_pc" in df.columns:
        candidates = df[df["is_unconfirmed_pc"] & df["is_habitable_zone"]].copy()
    else:
        candidates = df[df["is_habitable_zone"]].copy()

    if "bls_verified" in candidates.columns:
        candidates = candidates.sort_values(
            by=["bls_verified", "earth_similarity_index", "sy_dist"],
            ascending=[False, False, True],
            na_position="last",
        ).head(limit)
    else:
        candidates = candidates.sort_values(
            by=["earth_similarity_index", "sy_dist"],
            ascending=[False, True],
            na_position="last",
        ).head(limit)

    candidates["radius_regime"] = candidates["pl_rade"].apply(
        lambda r: (
            "Sub-Neptune volatile envelope (> 1.8 R_Earth)"
            if r is not None and r > 1.8
            else "Rocky terrestrial (<= 1.8 R_Earth)"
        )
    )

    cols = [
        "toi",
        "tic_id",
        "planet_class",
        "radius_regime",
        "pl_rade",
        "pl_orbper",
        "pl_insol",
        "pl_eqt",
        "pl_trandep",
        "st_teff",
        "st_rad",
        "sy_dist",
        "earth_similarity_index",
        "sectors_analyzed",
        "bls_period_days",
        "bls_duration_hours",
        "bls_depth_ppm",
        "bls_sde",
        "period_match_catalog",
        "period_harmonic_multiple",
        "bls_verified",
    ]

    available_cols = [c for c in cols if c in candidates.columns]
    return json.loads(candidates[available_cols].to_json(orient="records"))


def generate_local_fallback_report(candidates: list[dict[str, Any]]) -> str:
    """Deterministic offline report when AWS credentials or Bedrock access are disabled."""
    lines = [
        "# TESS Habitable Zone Candidate Vetting Brief (Local Offline Mode)",
        "",
        f"Evaluated **{len(candidates)}** unconfirmed TESS Planet Candidates (`PC`) in the Habitable Zone:",
        "",
    ]
    for idx, c in enumerate(candidates[:3], start=1):
        lines.append(
            f"### {idx}. TOI-{c.get('toi')} (TIC {c.get('tic_id')}) -- {c.get('planet_class', 'Unknown')}"
        )
        lines.append(
            f"- **Earth Similarity Index (ESI):** {round(c.get('earth_similarity_index') or 0, 3)}"
        )
        lines.append(
            f"- **Radius & Insolation:** {c.get('pl_rade')} R_Earth | {c.get('pl_insol')} S_Earth"
        )
        lines.append(
            f"- **Host Star & Distance:** T_eff = {c.get('st_teff')} K | Distance = {c.get('sy_dist')} pc"
        )
        lines.append("")
    return "\n".join(lines)


def invoke_local_ollama_analyst(
    user_message: str,
    model_name: str | None = None,
    ollama_url: str | None = None,
    system_prompt: str = SYSTEM_PROMPT,
) -> str | None:
    """Call local Ollama OpenAI-compatible endpoint for $0 AI vetting on local GPU."""
    target_model = (model_name or os.getenv("OLLAMA_MODEL", "qwen2.5-coder:14b")).strip()
    base_url = (
        ollama_url
        or os.getenv("OLLAMA_URL", "http://localhost:11434/v1/chat/completions")
    ).strip()

    payload = json.dumps({
        "model": target_model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ],
        "temperature": 0.1,
        "max_tokens": 4096,
    }).encode("utf-8")

    req = urllib.request.Request(
        base_url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        logger.info("Invoking local Ollama model '%s' at %s...", target_model, base_url)
        with urllib.request.urlopen(req, timeout=600) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            content = data["choices"][0]["message"].get("content", "")
            return content.strip() or None
    except (URLError, TimeoutError, KeyError, json.JSONDecodeError) as exc:
        logger.warning("Local Ollama invocation failed (%s).", exc)
        return None


def invoke_bedrock_analyst(
    candidates: list[dict[str, Any]],
    model_id: str = DEFAULT_MODEL_ID,
    region_name: str | None = None,
    fallback_region: str | None = None,
) -> str:
    """Call Amazon Bedrock Converse API with optional local Ollama & deterministic fallback."""
    if not candidates:
        return "No unconfirmed Habitable Zone TESS candidates matched the filter criteria."

    user_message = (
        "Here are the top unconfirmed Habitable Zone TESS candidates from our Silver Parquet layer:\n\n"
        f"```json\n{json.dumps(candidates, indent=2)}\n```"
    )

    report = _invoke_llm_text(
        system_prompt=SYSTEM_PROMPT,
        user_message=user_message,
        model_id=model_id,
        region_name=region_name,
        fallback_region=fallback_region,
        max_tokens=1200,
    )
    if report:
        return report

    logger.info("Bedrock/Ollama disabled or unavailable; generating deterministic offline brief.")
    return generate_local_fallback_report(candidates)


def run_vetting_analysis(
    silver_bucket: str | None = None,
    gold_bucket: str | None = None,
) -> str:
    """End-to-end RAG vetting pipeline: retrieve top Silver candidates -> generate Gold report."""
    snapshot_date = datetime.now(UTC).strftime("%Y-%m-%d")
    candidates = load_top_candidates(limit=5, silver_bucket=silver_bucket)
    report_md = invoke_bedrock_analyst(candidates)

    target_bucket = (gold_bucket or os.getenv("GOLD_BUCKET_NAME", "")).strip()
    if target_bucket:
        s3_key = f"vetting_reports/ingest_date={snapshot_date}/habitable_zone_brief.md"
        boto3.client("s3").put_object(
            Bucket=target_bucket,
            Key=s3_key,
            Body=report_md.encode("utf-8"),
            ContentType="text/markdown",
        )
        uri = f"s3://{target_bucket}/{s3_key}"
        logger.info("Uploaded Gold vetting report to %s", uri)
        return uri

    out_dir = Path("data/gold") / f"ingest_date={snapshot_date}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "habitable_zone_brief.md"
    out_path.write_text(report_md, encoding="utf-8")
    logger.info("Saved local Gold vetting report: %s", out_path)
    return str(out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="TESS-Lakehouse AI Vetting & NL-to-Athena-SQL Analyst")
    parser.add_argument(
        "--ask",
        type=str,
        default=None,
        help="Ask a natural-language astrophysics question to generate and run validated Athena SQL",
    )
    args = parser.parse_args()

    if args.ask:
        sql, df, summary = ask_lakehouse(args.ask)
        print("=== Validated Athena SQL ===")
        print(sql)
        print("\n=== Query Results ===")
        if df.empty:
            print("(0 rows returned)")
        else:
            print(df.to_string(index=False))
        print("\n=== Analyst Summary ===")
        print(summary)
    else:
        run_vetting_analysis()



if __name__ == "__main__":
    main()
