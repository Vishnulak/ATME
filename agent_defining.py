def assign_agents(task_graph):

    AGENT_RULES = {

        "PlannerAgent": ["assess", "risk", "decision", "plan"],
        "CriticAgent": ["verify", "check", "validate"],
        "HumanAgent": ["approve", "authorization"],
        "ExecutorAgent": []
    }

    assignments = []

    for task in task_graph["tasks"]:

        name = task["name"].lower()
        assigned_agent = "ExecutorAgent"

        for agent, keywords in AGENT_RULES.items():
            if any(k in name for k in keywords):
                assigned_agent = agent
                break

        assignments.append({
            "task_id": task["task_id"],
            "task_name": task["name"],
            "agent": assigned_agent
        })

    return {"assignments": assignments}