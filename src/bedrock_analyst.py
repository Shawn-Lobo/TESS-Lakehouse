import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import boto3
import pandas as pd
from botocore.exceptions import BotoCoreError, ClientError

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger("tess_lakehouse.bedrock")

# FinOps choice: Claude 3 Haiku balances low latency, low token cost, and strong scientific reasoning
DEFAULT_MODEL_ID = "anthropic.claude-3-haiku-20240307-v1:0"

SYSTEM_PROMPT = """
You are an expert exoplanet astrophysicist assisting the TESS Follow-up Observing Program (TFOP).
Analyze the provided JSON telemetry of unconfirmed TESS Objects of Interest (TOIs) that fall within
the conservative Habitable Zone.

Rules:
1. Ground your analysis strictly in the provided telemetry. Do not invent values or outside claims.
2. Rank the top 3 candidates for follow-up radial velocity or JWST transmission spectroscopy.
3. Explain why each candidate stands out (Earth Similarity Index, insolation flux, host star temperature, distance).
4. Flag potential astrophysical false-positive risks (e.g., giant host star radius, deep transit depth > 10,000 ppm).
5. Output clean Markdown suitable for a scientific vetting brief.
""".strip()


def load_top_candidates(limit: int = 10) -> List[Dict[str, Any]]:
    """Retrieve top unconfirmed Habitable Zone TESS candidates from local Silver Parquet."""
    matches = sorted(Path("data/silver").glob("tess_candidates/ingest_date=*/tess_candidates.parquet"))
    if not matches:
        raise FileNotFoundError("No Silver Parquet found for 'tess_candidates'. Run transform_parquet.py first.")

    df = pd.read_parquet(matches[-1])

    # Filter for unconfirmed Planet Candidates (PC) inside the Habitable Zone
    if "is_unconfirmed_pc" in df.columns:
        candidates = df[df["is_unconfirmed_pc"] & df["is_habitable_zone"]].copy()
    else:
        candidates = df[df["is_habitable_zone"]].copy()

    candidates = candidates.sort_values(
        by=["earth_similarity_index", "sy_dist"],
        ascending=[False, True],
        na_position="last",
    ).head(limit)

    cols = [
        "toi",
        "tic_id",
        "planet_class",
        "pl_rade",
        "pl_orbper",
        "pl_insol",
        "pl_eqt",
        "pl_trandep",
        "st_teff",
        "st_rad",
        "sy_dist",
        "earth_similarity_index",
    ]
    available_cols = [c for c in cols if c in candidates.columns]
    return json.loads(candidates[available_cols].to_json(orient="records"))


def generate_local_fallback_report(candidates: List[Dict[str, Any]]) -> str:
    """Deterministic offline report when AWS credentials or Bedrock access are disabled."""
    lines = [
        "# TESS Habitable Zone Candidate Vetting Brief (Local Offline Mode)",
        "",
        f"Evaluated **{len(candidates)}** unconfirmed TESS Planet Candidates (`PC`) in the Habitable Zone:",
        "",
    ]
    for idx, c in enumerate(candidates[:3], start=1):
        lines.append(
            f"### {idx}. TOI-{c.get('toi')} (TIC {c.get('tic_id')}) — {c.get('planet_class', 'Unknown')}"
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


def invoke_bedrock_analyst(
    candidates: List[Dict[str, Any]],
    model_id: str = DEFAULT_MODEL_ID,
    region_name: Optional[str] = None,
) -> str:
    """Call Amazon Bedrock Converse API with low-temperature scientific grounding."""
    if not candidates:
        return "No unconfirmed Habitable Zone TESS candidates matched the filter criteria."

    use_bedrock = os.getenv("ENABLE_BEDROCK", "false").lower() == "true"
    if not use_bedrock:
        logger.info("ENABLE_BEDROCK is not 'true'; generating local offline vetting brief.")
        return generate_local_fallback_report(candidates)

    region = region_name or os.getenv("AWS_REGION", "us-east-1")
    client = boto3.client("bedrock-runtime", region_name=region)

    user_message = (
        "Here are the top unconfirmed Habitable Zone TESS candidates from our Silver Parquet layer:\n\n"
        f"```json\n{json.dumps(candidates, indent=2)}\n```"
    )

    try:
        logger.info("Invoking Amazon Bedrock model '%s' in region '%s'...", model_id, region)
        response = client.converse(
            modelId=model_id,
            system=[{"text": SYSTEM_PROMPT}],
            messages=[{"role": "user", "content": [{"text": user_message}]}],
            inferenceConfig={
                "maxTokens": 1200,
                "temperature": 0.1,  # Low temperature minimizes hallucination for scientific tasks
                "topP": 0.9,
            },
        )
        return response["output"]["message"]["content"]["text"]
    except (ClientError, BotoCoreError) as exc:
        logger.warning("Bedrock invocation failed (%s); falling back to local brief.", exc)
        return generate_local_fallback_report(candidates)


def run_vetting_analysis(gold_bucket: Optional[str] = None) -> str:
    """End-to-end RAG vetting pipeline: retrieve top Silver candidates -> generate Gold report."""
    snapshot_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    candidates = load_top_candidates(limit=10)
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


if __name__ == "__main__":
    run_vetting_analysis()
