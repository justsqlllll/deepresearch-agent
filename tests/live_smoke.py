"""Send one real HTTP research request and preserve the response for acceptance testing."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import requests

SOURCE_ID = re.compile(r"\[(T\d+-S\d+)\]")


def verify_report(report: str, tasks: list[dict]) -> None:
    """Check task completion and citation membership in the actual response."""
    if not tasks or any(t.get("status") != "completed" for t in tasks):
        raise ValueError("存在未完成的任务，检查任务 status 和 notices")
    sources = {s["id"] for t in tasks for s in t.get("sources", []) if s.get("url") and s.get("excerpt")}
    body, heading, references = report.rpartition("\n## 参考来源")
    cited = set(SOURCE_ID.findall(body))
    listed = set(re.findall(r"^- \[(T\d+-S\d+)\] ", references, re.MULTILINE))
    if not heading or not cited or cited != listed or not cited.issubset(sources):
        raise ValueError("正文、参考来源和任务证据的编号未能对应")


def verify_events(events: list[dict]) -> None:
    """Require a complete event sequence and a terminal status for each planned task."""
    types = [event["type"] for event in events]
    if "error" in types or types[-2:] != ["final_report", "done"] or types.count("done") != 1:
        raise ValueError("SSE 缺少正常终止事件或出现 error")
    plan = next(event for event in events if event["type"] == "todo_list")
    task_ids = {t["id"] for t in plan["tasks"]}
    terminal = [e for e in events if e["type"] == "task_status" and e["status"] in {"completed", "failed", "skipped"}]
    if {t["task_id"] for t in terminal} != task_ids or len(terminal) != len(task_ids):
        raise ValueError("SSE 任务终态与规划清单不一致")
    if plan.get("planning_fallback") or events[-2].get("report_fallback"):
        raise ValueError("运行发生降级，查看 todo_list 和 final_report")
    verify_report(events[-2]["report"], terminal)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--topic", default="城市污水回用的主要处理工艺与监测指标")
    parser.add_argument("--mode", choices=["sync", "stream"], required=True)
    parser.add_argument("--research-mode", choices=["standard", "brief"])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("输出已存在，请指定新的文件名")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    is_stream = args.mode == "stream"
    endpoint = args.base_url.rstrip("/") + ("/research/stream" if is_stream else "/research")
    payload = {"topic": args.topic}
    if args.research_mode:
        payload["research_mode"] = args.research_mode
    with requests.post(endpoint, json=payload, stream=is_stream, timeout=(10, 1800)) as response:
        if not response.ok:
            try:
                error_body = response.json()
            except ValueError:
                error_body = {"detail": response.text[:2000]}
            with args.out.open("x", encoding="utf-8") as output:
                output.write(json.dumps({"http_status": response.status_code, "body": error_body}, ensure_ascii=False) + "\n")
            response.raise_for_status()
        if is_stream:
            events = []
            with args.out.open("x", encoding="utf-8") as output:
                for line in response.iter_lines(chunk_size=1):
                    if line.startswith(b"data: "):
                        data = line[6:].decode("utf-8")
                        output.write(data + "\n")
                        output.flush()
                        events.append(json.loads(data))
            verify_events(events)
        else:
            result = response.json()
            with args.out.open("x", encoding="utf-8") as output:
                json.dump(result, output, ensure_ascii=False, indent=2)
            if result.get("planning_fallback") or result.get("report_fallback"):
                raise ValueError("运行发生降级，检查保存的响应")
            verify_report(result["report_markdown"], result["todo_items"])
    print(f"验收通过，响应已保存到 {args.out}")


if __name__ == "__main__":
    main()
