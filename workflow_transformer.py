def normalize_workflow(pipeline_output):

    workflow_json = pipeline_output["phase4"]["workflow_json"]
    agent_data    = pipeline_output["phase3_agent_mapping"]["agent_mapping"]

    # Extract only critical agent properties
    agents = {
        agent["agent_name"]: {
            "autonomy": agent.get("autonomy_level"),
            "confidence": agent.get("confidence_threshold"),
            "escalation": agent.get("escalation_target"),
        }
        for agent in agent_data
    }

    steps = []

    for step in workflow_json.get("workflow_steps", []):

        steps.append({
            "from": step["from_agent"],
            "to": step["to_agent"],
            "action": step.get("action", ""),
            "decision": step.get("decision_branch"),
        })

    return {
        "agents": agents,
        "steps": steps
    }