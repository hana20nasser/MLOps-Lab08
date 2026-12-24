import argparse
import json
import urllib.request
from pathlib import Path
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite import SqliteSaver

class State(TypedDict, total=False):
    topics: list[tuple[str, int]]
    minutes: int
    plan: list[dict]
    feedback: str
    approved: bool
    attempts: int
    next_step: str
    model: str
    advice: str

def ask_model(model, prompt):
    data = json.dumps({
        "model": model,
        "prompt": prompt,
        "stream": False
    }).encode()
    request = urllib.request.Request(
        "http://localhost:11434/api/generate",
        data=data,
        headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=180) as response:
        return json.load(response)["response"].strip()

def supervisor(state):
    if state.get("approved"):
        step = "FINISH"
    elif not state.get("plan") or state.get("feedback"):
        step = "Planner"
    else:
        step = "Reviewer"
    return {"next_step": step}

def planner(state):
    topics = state["topics"]
    minutes = state["minutes"]
    total_weight = sum(weight for _, weight in topics)
    plan = [
        {"topic": topic, "minutes": (minutes * weight // total_weight // 5) * 5}
        for topic, weight in topics
    ]
    if state.get("feedback"):
        remaining = minutes - sum(item["minutes"] for item in plan)
        for i in range(remaining):
            plan[i % len(plan)]["minutes"] += 1
    if state.get("model"):
        for item in plan:
            item["activity"] = ask_model(
                state["model"],
                f"Suggest one short practical revision activity for {item['topic']} "
                f"in {item['minutes']} minutes. Answer with one sentence only."
            )
    else:
        for item in plan:
            item["activity"] = f"Review {item['topic']} and solve practice questions."
    return {
        "plan": plan,
        "attempts": state.get("attempts", 0) + 1,
        "feedback": "",
        "approved": False
    }

def reviewer(state):
    plan = state["plan"]
    total = sum(item["minutes"] for item in plan)
    remaining = state["minutes"] - total
    if remaining:
        return {"approved": False, "feedback": f"Allocate the remaining {remaining} minutes."}
    if {item["topic"] for item in plan} != {topic for topic, _ in state["topics"]}:
        return {"approved": False, "feedback": "Include all requested topics."}
    advice = "All subjects are included and the time budget is fully allocated."
    if state.get("model"):
        advice += " " + ask_model(
            state["model"],
            f"Review this study plan and offer one concise improvement tip: {plan}"
        )
    return {"approved": True, "feedback": "", "advice": advice}

def build_graph(memory):
    builder = StateGraph(State)
    builder.add_node("Supervisor", supervisor)
    builder.add_node("Planner", planner)
    builder.add_node("Reviewer", reviewer)
    builder.add_edge(START, "Supervisor")
    builder.add_conditional_edges(
        "Supervisor",
        lambda state: state["next_step"],
        {"Planner": "Planner", "Reviewer": "Reviewer", "FINISH": END}
    )
    builder.add_edge("Planner", "Supervisor")
    builder.add_edge("Reviewer", "Supervisor")
    return builder.compile(checkpointer=memory)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="")
    parser.add_argument("--minutes", type=int, default=105)
    parser.add_argument("--thread", default="study-231000620")
    args = parser.parse_args()
    if args.minutes < 30:
        parser.error("Use at least 30 minutes.")
    config = {"configurable": {"thread_id": args.thread}}
    initial = {
        "topics": [("Deep Learning", 3), ("NLP", 2), ("Big Data", 1)],
        "minutes": args.minutes,
        "plan": [],
        "feedback": "",
        "approved": False,
        "attempts": 0,
        "model": args.model
    }
    db = str(Path(__file__).with_name("study_memory.db"))
    print("Study Planner Multi-Agent System")
    print("Mode:", args.model if args.model else "Rule-based (offline)")
    print("Time budget:", args.minutes, "minutes")
    with SqliteSaver.from_conn_string(db) as memory:
        graph = build_graph(memory)
        for event in graph.stream(initial, config=config, stream_mode="updates"):
            for node, update in event.items():
                if node == "Supervisor":
                    print("[Supervisor] Next:", update["next_step"])
                elif node == "Planner":
                    print("[Planner] Attempt", update["attempts"])
                    for item in update["plan"]:
                        print(f"  {item['topic']}: {item['minutes']} minutes")
                        print(f"  Activity: {item['activity']}")
                elif node == "Reviewer":
                    print("[Reviewer]", "APPROVED" if update["approved"] else update["feedback"])
                    if update.get("advice"):
                        print(" ", update["advice"])
        final = graph.get_state(config).values
        assert final["approved"] and sum(item["minutes"] for item in final["plan"]) == args.minutes
        print("Successful run. Total:", sum(item["minutes"] for item in final["plan"]), "minutes")
    with SqliteSaver.from_conn_string(db) as memory:
        saved = build_graph(memory).get_state(config).values
        assert saved["approved"] and saved["plan"] == final["plan"]
        print("Checkpoint restored successfully from SQLite.")

if __name__ == "__main__":
    main()
