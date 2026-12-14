import json
import logging
import os
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.error import URLError

import boto3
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
            {"role": "system", "content": SYSTEM_PROMPT},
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

    use_bedrock = os.getenv("ENABLE_BEDROCK", "false").lower() == "true"
    use_ollama = os.getenv("USE_LOCAL_OLLAMA", "false").lower() == "true"

    if not use_bedrock:
        if use_ollama:
            local_ai_report = invoke_local_ollama_analyst(user_message)
            if local_ai_report:
                return local_ai_report
        logger.info("Bedrock/Ollama disabled or unavailable; generating deterministic offline brief.")
        return generate_local_fallback_report(candidates)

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
                system=[{"text": SYSTEM_PROMPT}],
                messages=[{"role": "user", "content": [{"text": user_message}]}],
                inferenceConfig={
                    "maxTokens": 1200,
                    "temperature": 0.1,
                    "topP": 0.9,
                },
            )
            return response["output"]["message"]["content"][0]["text"]
        except (ClientError, BotoCoreError) as exc:
            logger.warning("Bedrock invocation failed in region '%s' (%s).", region, exc)

    logger.warning("All Bedrock regions failed; falling back to local offline brief.")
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


if __name__ == "__main__":
    run_vetting_analysis()