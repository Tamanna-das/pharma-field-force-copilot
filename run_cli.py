# Copyright (c) 2026 Tamanna Das. All rights reserved. See LICENSE.
"""Quick terminal demo:  python run_cli.py "Prepare a call plan for HCP007 on semaglutide, mention weight loss" """
import sys
import json
import uuid
from langgraph.types import Command
from app.graph import graph

q = " ".join(sys.argv[1:]) or "Prepare a call plan for HCP007 on semaglutide, mention weight loss"
cfg = {"configurable": {"thread_id": str(uuid.uuid4())}}   # thread_id = one conversation's saved state

result = graph.invoke({"question": q}, cfg)
print("\n".join(result["trace"]))

if "__interrupt__" in result:                                # graph paused at human_node
    payload = result["__interrupt__"][0].value
    print("\n=== DRAFT FOR HUMAN REVIEW ===")
    print(json.dumps(payload["draft"], indent=2))
    print(f"\nShowing best draft: v{payload.get('version', 1)}")
    print("\n=== REVIEWER VERDICTS ===")
    for v in payload["review"]["verdicts"]:
        mark = "OK " if v["verdict"] == "supported" else "XX "
        print(f"{mark}[{v['verdict']}] ({v.get('field', '')}) {v['claim'][:80]}")
        if v["verdict"] != "supported":
            print(f"      reason: {v['reason']}")
    if payload.get("omitted"):
        print("\n=== LEFT OUT OF THIS PLAN (tell the rep) ===")
        for o in payload["omitted"]:
            print(f"- '{o['request']}': {o['reason']}" + (f" [{o['citation']}]" if o.get("citation") else ""))
    print("\nReviewer approved:", payload["review"]["approved"])
    if not payload["review"]["approved"]:
        print("WARNING: you are overriding the reviewer. Only approve if you checked the flagged claims.")
    ok = input("\nApprove? [y/n]: ").strip().lower() == "y"
    result = graph.invoke(Command(resume={"approved": ok, "comment": "via CLI"}), cfg)
    print("Final status:", result["status"])
else:
    print("\n" + result["answer"])
