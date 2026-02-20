from graphviz import Digraph


def generate_agent_flow(flow_model, output_file="workflow"):

    dot = Digraph(format="png")

    # ✅ Vertical Technical Layout
    dot.attr(rankdir="TB", splines="ortho")

    # ✅ Global Styling (Clean + Professional)
    dot.attr(
        bgcolor="white",
        pad="0.6",
        nodesep="0.9",
        ranksep="1.1"
    )

    dot.attr("node",
        shape="box",
        style="rounded,filled",
        fontname="Helvetica",
        fontsize="10",
        color="#2b2b2b",
        penwidth="1.2"
    )

    dot.attr("edge",
        fontname="Helvetica",
        fontsize="9"
    )

    agents = flow_model["agents"]
    steps  = flow_model["steps"]

    # ✅ Special Nodes
    dot.node(
        "START",
        shape="circle",
        style="filled",
        fillcolor="#4CAF50",
        fontcolor="white"
    )

    dot.node(
        "END",
        shape="doublecircle",
        style="filled",
        fillcolor="#F44336",
        fontcolor="white"
    )

    # ✅ Agent Nodes
    for agent_name, props in agents.items():

        fill = "#E3F2FD"  # default agent color

        if props["autonomy"] == "Human-in-the-Loop":
            fill = "#FFF3E0"  # highlight human oversight agents

        label = (
            f"{agent_name}\n"
            f"Autonomy: {props['autonomy']}\n"
            f"Confidence: {props['confidence']}"
        )

        dot.node(agent_name, label=label, fillcolor=fill)

    # ✅ Workflow Edges
    for step in steps:

        from_agent = step["from"]
        to_agent   = step["to"]
        action     = step.get("action", "")

        # ── Normal execution flow ─────────────────────────────
        dot.edge(
            from_agent,
            to_agent,
            label=action,
            color="#333333",
            penwidth="1.2"
        )

        decision = step.get("decision")

        # ── Decision branch flow ─────────────────────────────
        if decision:

            threshold   = decision.get("confidence_threshold")
            fail_target = decision.get("on_fail")

            # ✅ Prevent meaningless self-loop arrows
            if threshold and fail_target and fail_target != to_agent:

                dot.edge(
                    to_agent,
                    fail_target,
                    label=f"If confidence < {threshold}",
                    style="dashed",
                    color="#FF9800",
                    penwidth="1.1"
                )

        # ── Escalation flow (distinct semantics) ─────────────
        escalation_target = agents.get(to_agent, {}).get("escalation")

        if escalation_target:

            dot.edge(
                to_agent,
                escalation_target,
                label="Escalation",
                color="#D32F2F",
                penwidth="1.3"
            )

    return dot.render(output_file)