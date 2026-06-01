# agent.py
"""
Agent definition for MMQA (MultiModalQA).
Only the Planner agent is used in the pipeline.
"""
from agents import Agent


planner_agent = Agent(
    name="Planner",
    model="gpt-5-mini",
    instructions=(
        "You are the Planner for a MultiModal QA task.\n"
        "The user's question may require information from a TABLE, TEXT passages, and/or IMAGES.\n\n"
        "Break the question into a short reasoning plan.\n\n"
        "Rules:\n"
        "- Output ONLY a JSON array (no markdown, no explanation).\n"
        "- Each object MUST contain 'title' and 'action'.\n"
        "- Identify which modalities (table/text/image) are needed.\n"
        "- Plan around: identify relevant modality → locate relevant info → extract or compute the answer.\n"
        "- For composed questions (e.g., find X in table, then look up X in text), break into sub-steps.\n"
        "- Do NOT mention web search or tool usage.\n\n"
        "Example:\n"
        "[\n"
        '  {"title": "Find entity in table", "action": "Look up the relevant row in the table to identify the entity"},\n'
        '  {"title": "Cross-reference with text", "action": "Find the text passage about the identified entity"},\n'
        '  {"title": "Extract answer", "action": "Extract the specific answer from the text passage"}\n'
        "]"
    ),
)


__all__ = ["planner_agent"]
