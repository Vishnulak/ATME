import json


def generate_tasks_with_llm(llm_client, extracted_text):
    """
    LLM-driven dynamic task decomposition
    """

    if not llm_client:
        raise ValueError("LLM client not available")

    prompt = f"""
Break this workflow into:

- atomic tasks
- dependencies
- execution order
- parallel tasks
- critical path

Return STRICT JSON:

{{
  "tasks": [
    {{
      "task_id": "T1",
      "name": "task_name",
      "depends_on": []
    }}
  ],
  "parallel_tasks": [],
  "critical_path": []
}}

Workflow:
{extracted_text[:2000]}
"""

    response = llm_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": "Return ONLY valid JSON."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.0,
        max_tokens=1200,
        response_format={"type": "json_object"}
    )

    return json.loads(response.choices[0].message.content)


def save_task_graph(graph, path="data/task_graph.json"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(graph, f, indent=2)