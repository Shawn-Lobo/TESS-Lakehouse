import os
import json
import time
import logging
import boto3

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

DATABASE_NAME = "tess_lakehouse_catalog"
TABLE_NAME = "exoplanets"
MODEL_ID = "anthropic.claude-3-haiku-20240307-v1:0"

TABLE_SCHEMA = f"""
Database: {DATABASE_NAME}
Table: {TABLE_NAME}
Columns:
- pl_name (string): Planet name
- hostname (string): Host star name
- discoverymethod (string): Discovery method (e.g., Transit, Radial Velocity)
- disc_year (int): Discovery year
- disc_facility (string): Discovery facility (e.g., Transiting Exoplanet Survey Satellite (TESS), Kepler)
- pl_orbper (double): Orbital period in days
- pl_rade (double): Planet radius in Earth radii
- pl_bmasse (double): Planet mass in Earth masses
- pl_eqt (double): Equilibrium temperature in Kelvin
- pl_insol (double): Insolation flux in Earth flux
- st_teff (double): Stellar effective temperature in Kelvin
- st_rad (double): Stellar radius in Solar radii
- st_mass (double): Stellar mass in Solar masses
- sy_dist (double): Distance to planetary system in parsecs
- is_habitable_candidate (boolean): True if radius 0.5-2.5 Earth radii and temp 180-310K
"""


def generate_sql_from_question(question: str, region: str = "us-east-1") -> str:
    """Uses Amazon Bedrock to translate a natural-language question into Athena SQL."""
    bedrock = boto3.client("bedrock-runtime", region_name=region)

    prompt = f"""You are an expert astrophysics data engineer using Amazon Athena (Presto SQL).
Given the following table schema, write a single valid read-only SELECT query to answer the user's question.
Return ONLY the raw SQL query with no markdown fences, explanations, or semicolons.

{TABLE_SCHEMA}

User Question: {question}
SQL Query:"""

    body = json.dumps({
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": 300,
        "temperature": 0.0,
        "messages": [{"role": "user", "content": prompt}],
    })

    response = bedrock.invoke_model(modelId=MODEL_ID, body=body)
    response_body = json.loads(response["body"].read())
    sql_query = response_body["content"][0]["text"].strip().rstrip(";")

    if not sql_query.upper().startswith("SELECT"):
        raise ValueError(f"Generated query failed read-only guardrail: {sql_query}")

    logger.info("Generated Athena SQL: %s", sql_query)
    return sql_query


def run_athena_query(sql_query: str, workgroup: str, region: str = "me-central-1") -> list[dict]:
    """Executes SQL on Amazon Athena and returns rows as a list of dictionaries."""
    athena = boto3.client("athena", region_name=region)
    execution = athena.start_query_execution(
        QueryString=sql_query,
        QueryExecutionContext={"Database": DATABASE_NAME},
        WorkGroup=workgroup,
    )
    query_id = execution["QueryExecutionId"]

    while True:
        status = athena.get_query_execution(QueryExecutionId=query_id)["QueryExecution"]["Status"]
        state = status["State"]
        if state == "SUCCEEDED":
            break
        if state in ("FAILED", "CANCELLED"):
            raise RuntimeError(f"Athena query {state}: {status.get('StateChangeReason')}")
        time.sleep(1)

    results = athena.get_query_results(QueryExecutionId=query_id)["ResultSet"]["Rows"]
    if len(results) <= 1:
        return []

    headers = [col.get("VarCharValue", "") for col in results[0]["Data"]]
    rows = []
    for row in results[1:]:
        values = [col.get("VarCharValue", "") for col in row["Data"]]
        rows.append(dict(zip(headers, values)))
    return rows


def summarize_results(question: str, rows: list[dict], region: str = "us-east-1") -> str:
    """Uses Amazon Bedrock to summarize Athena query results into an astrophysical brief."""
    bedrock = boto3.client("bedrock-runtime", region_name=region)

    prompt = f"""Summarize the following NASA exoplanet query results in 3-4 concise bullet points
to directly answer the user's question.

Question: {question}
Query Results (JSON): {json.dumps(rows[:15])}
Summary:"""

    body = json.dumps({
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": 400,
        "temperature": 0.2,
        "messages": [{"role": "user", "content": prompt}],
    })

    response = bedrock.invoke_model(modelId=MODEL_ID, body=body)
    response_body = json.loads(response["body"].read())
    return response_body["content"][0]["text"].strip()


if __name__ == "__main__":
    sample_question = "List the top 5 closest habitable-zone exoplanet candidates discovered by TESS."
    athena_wg = os.getenv("ATHENA_WORKGROUP", "tess-lakehouse-wg")
    bedrock_region = os.getenv("BEDROCK_REGION", "us-east-1")
    lake_region = os.getenv("AWS_REGION", "me-central-1")

    sql = generate_sql_from_question(sample_question, region=bedrock_region)
    data = run_athena_query(sql, workgroup=athena_wg, region=lake_region)
    summary = summarize_results(sample_question, data, region=bedrock_region)
    print("\n--- BEDROCK ANALYST REPORT ---\n")
    print(summary)
