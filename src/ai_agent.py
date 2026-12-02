
import json
from pathlib import Path

from google.genai import errors, types

from ai_investigation import create_gemini_client, MODEL_NAME
from incident_tools import (
    list_incidents,
    get_server_metrics,
    get_incident_telemetry,
    compare_servers,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent

FALLBACK_MODEL = "gemini-3.5-flash-lite"

REPORT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ai_agent_report.md"
)


# --------------------------------------------------
# Agent tools
# --------------------------------------------------

def find_incidents(
    server_id: str = "",
    incident_type: str = "",
    limit: int = 20,
) -> str:
    """Search incident summaries.

    Args:
        server_id: Optional server ID, such as DC-102.
        incident_type: Optional type, such as HIGH_CPU.
        limit: Maximum number of incidents to return.
    """
    result = list_incidents(
        server_id=server_id or None,
        incident_type=incident_type or None,
        limit=limit,
    )

    return json.dumps(result, default=str)


def inspect_server_metrics(server_id: str) -> str:
    """Retrieve daily performance metrics for a server.

    Args:
        server_id: Server identifier, such as DC-102.
    """
    result = get_server_metrics(server_id)

    return json.dumps(result, default=str)


def inspect_incident_telemetry(
    server_id: str,
    start_time: str,
    end_time: str,
    limit: int = 50,
) -> str:
    """Retrieve detailed telemetry within a time window.

    Args:
        server_id: Server identifier, such as DC-102.
        start_time: Start timestamp in YYYY-MM-DD HH:MM:SS format.
        end_time: End timestamp in YYYY-MM-DD HH:MM:SS format.
        limit: Maximum number of telemetry records to return.
    """
    result = get_incident_telemetry(
        server_id=server_id,
        start_time=start_time,
        end_time=end_time,
        limit=limit,
    )

    return json.dumps(result, default=str)


def compare_server_metrics(
    metric: str = "cpu_utilization",
) -> str:
    """Compare a metric across all servers.

    Args:
        metric: Metric name, such as cpu_utilization,
            memory_utilization, or temperature_c.
    """
    result = compare_servers(metric)

    return json.dumps(result, default=str)


# --------------------------------------------------
# Agent instructions
# --------------------------------------------------

SYSTEM_INSTRUCTION = """
You are an AI Data Center Operations Incident Assistant.

You analyze synthetic server telemetry and incident summaries.

You have access to Python tools that retrieve:
- Incident summaries
- Daily server performance metrics
- Detailed telemetry within a time window
- Comparisons across servers

Use tools whenever the user asks about specific incidents,
servers, metrics, or telemetry.

Investigation workflow:
1. Identify the relevant server and incident.
2. Retrieve the incident summary.
3. If appropriate, inspect telemetry during the incident.
4. Compare relevant metrics or servers when useful.
5. Explain the evidence and provide a concise conclusion.

Important rules:
- Base conclusions on tool results.
- Do not invent telemetry values.
- Distinguish observed facts from possible causes.
- Correlation does not prove causation.
- Do not claim to access real servers or external logs.
- Do not claim to fix or resolve an incident.
- The dataset is synthetic.

If the user asks a general question that does not require
telemetry, answer directly without calling tools.
"""


# --------------------------------------------------
# Agent execution
# --------------------------------------------------

def generate_agent_response(client, question, model_name):
    """Run Gemini with the incident tools enabled."""

    response = client.models.generate_content(
        model=model_name,
        contents=question,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            tools=[
                find_incidents,
                inspect_server_metrics,
                inspect_incident_telemetry,
                compare_server_metrics,
            ],
            automatic_function_calling=(
                types.AutomaticFunctionCallingConfig(
                    maximum_remote_calls=8
                )
            ),
            temperature=0.2,
        ),
    )

    if not response.text:
        raise RuntimeError("Gemini returned an empty response.")

    return response.text


def run_agent(question):
    """Run the agent with primary-model fallback."""

    client = create_gemini_client()

    try:
        print(f"Using Gemini model: {MODEL_NAME}")

        try:
            return generate_agent_response(
                client,
                question,
                MODEL_NAME,
            )

        except errors.ServerError as error:
            if error.code != 503:
                raise

            print("Primary model unavailable.")
            print(f"Trying fallback model: {FALLBACK_MODEL}")

            return generate_agent_response(
                client,
                question,
                FALLBACK_MODEL,
            )

    finally:
        client.close()


# --------------------------------------------------
# Save report
# --------------------------------------------------

def save_agent_report(question, answer):
    """Save the agent's answer to a Markdown file."""

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(REPORT_PATH, "w", encoding="utf-8") as file:
        file.write("# AI Data Center Incident Assistant\n\n")
        file.write("**Dataset:** Synthetic telemetry\n\n")
        file.write("## User Question\n\n")
        file.write(question + "\n\n")
        file.write("## Agent Investigation\n\n")
        file.write(answer + "\n")

    print(f"\nAgent report saved to: {REPORT_PATH}")


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():
    print("AI Data Center Operations Incident Assistant")
    print("Type your question below.\n")

    question = input("Your question: ").strip()

    if not question:
        print("No question entered.")
        return

    answer = run_agent(question)

    print("\n========== AGENT RESPONSE ==========\n")
    print(answer)

    save_agent_report(question, answer)


if __name__ == "__main__":
    main()
