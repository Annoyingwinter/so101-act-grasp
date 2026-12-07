"""E:\\arm\\memory 的读写工具（文件式记忆）

对齐 Anthropic 的做法：记忆是一组可读写的文件，启动只加载"常驻"部分，
其余按需检索（just-in-time），离线再用 memory_dream.py 整理。

用法：
    python agent_memory.py context --budget 1500    # 开机加载的上下文
    python agent_memory.py search 平面               # 关键词检索
    python agent_memory.py note --name environment --text "..." --mode append
    python agent_memory.py progress --task find_cup --status active --note "已找到杯子"
    python agent_memory.py reported --text "已汇报平面拟合结果"
    python agent_memory.py list
"""

from __future__ import annotations

import argparse
import datetime
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "memory"
NOTES = ROOT / "notes"
PROGRESS = ROOT / "progress"
DREAMS = ROOT / "dreams"


def now_str() -> str:
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M")


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8") if path.exists() else ""


def title_of(text: str, fallback: str) -> str:
    for line in text.splitlines():
        if line.startswith("#"):
            return line.lstrip("# ").strip()
    return fallback


def notes_catalog() -> list[tuple[Path, str]]:
    out = []
    for p in sorted(NOTES.glob("*.md")):
        out.append((p, title_of(read(p), p.stem)))
    return out


def load_progress() -> list[tuple[Path, str, str]]:
    """返回 (路径, 状态, 正文)，只保留 active / blocked。"""
    out = []
    for p in sorted(PROGRESS.glob("*.md")):
        if p.name.lower() == "readme.md":
            continue
        text = read(p)
        m = re.search(r"^status:\s*(\w+)", text, re.M)
        if m and m.group(1) in ("active", "blocked"):
            out.append((p, m.group(1), text))
    return out


def build_context(budget: int = 1500) -> str:
    parts = ["# 记忆上下文（启动加载）", ""]

    instr = read(ROOT / "instructions.md")
    parts += ["## 必须遵守", instr.strip(), ""]

    index = read(ROOT / "index.md")
    # 只取 AUTO 索引之前的常驻说明，避免重复
    head = index.split("<!-- AUTO:INDEX:BEGIN -->")[0].strip()
    head = re.sub(r"\n?## 笔记（按需读取）\s*$", "", head)
    parts += ["## 索引", head, ""]

    act = load_progress()
    if act:
        parts += ["## 进行中的任务"]
        for p, status, text in act:
            body = "\n".join(text.splitlines()[1:]).strip()
            parts += [f"### {p.stem}（{status}）", body[:300], ""]
    else:
        parts += ["## 进行中的任务", "（无）", ""]

    parts += ["## 笔记目录（需要细节时读取对应文件）"]
    for p, t in notes_catalog():
        parts.append(f"- {p.relative_to(ROOT).as_posix()} — {t}")
    parts.append("")

    text = "\n".join(parts)
    if len(text) > budget:
        text = text[:budget] + "\n…（已截断，需要细节用 search 或直接读文件）"
    return text


def search(kw: str) -> list[str]:
    hits = []
    for p in sorted(ROOT.rglob("*.md")):
        text = read(p)
        for i, line in enumerate(text.splitlines(), 1):
            if kw.lower() in line.lower():
                hits.append(f"{p.relative_to(ROOT).as_posix()}:{i}: {line.strip()}")
    return hits


def write_note(name: str, text: str, mode: str = "append") -> Path:
    NOTES.mkdir(parents=True, exist_ok=True)
    p = NOTES / (name if name.endswith(".md") else name + ".md")
    if mode == "replace" or not p.exists():
        p.write_text(text.rstrip() + "\n", encoding="utf-8")
    else:
        old = read(p).rstrip()
        p.write_text(old + f"\n\n<!-- {now_str()} -->\n" + text.rstrip() + "\n", encoding="utf-8")
    return p


def update_progress(task: str, status: str, note: str) -> Path:
    PROGRESS.mkdir(parents=True, exist_ok=True)
    p = PROGRESS / (task if task.endswith(".md") else task + ".md")
    if not p.exists():
        p.write_text(
            f"# {task}\nstatus: {status}\nupdated: {now_str()}\n\n## 下一步\n\n- {note}\n\n## 历史\n- {now_str()}: {note}\n",
            encoding="utf-8",
        )
        return p
    text = read(p)
    text = re.sub(r"^status:.*$", f"status: {status}", text, count=1, flags=re.M)
    text = re.sub(r"^updated:.*$", f"updated: {now_str()}", text, count=1, flags=re.M)
    text = text.rstrip() + f"\n- {now_str()}: {note}\n"
    p.write_text(text + "\n", encoding="utf-8")
    return p


def append_reported(text: str) -> Path:
    p = ROOT / "reported.md"
    old = read(p).rstrip() or "# 已汇报内容"
    p.write_text(old + f"\n- {now_str()} — {text}\n", encoding="utf-8")
    return p


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("context")
    c.add_argument("--budget", type=int, default=1500)

    s = sub.add_parser("search")
    s.add_argument("kw")

    n = sub.add_parser("note")
    n.add_argument("--name", required=True)
    n.add_argument("--text", required=True)
    n.add_argument("--mode", choices=["append", "replace"], default="append")

    g = sub.add_parser("progress")
    g.add_argument("--task", required=True)
    g.add_argument("--status", choices=["active", "blocked", "done"], required=True)
    g.add_argument("--note", default="")

    r = sub.add_parser("reported")
    r.add_argument("--text", required=True)

    sub.add_parser("list")

    args = ap.parse_args()
    if args.cmd == "context":
        print(build_context(args.budget))
    elif args.cmd == "search":
        hits = search(args.kw)
        print("\n".join(hits) if hits else "（没有命中）")
    elif args.cmd == "note":
        print("写入", write_note(args.name, args.text, args.mode))
    elif args.cmd == "progress":
        print("更新", update_progress(args.task, args.status, args.note))
    elif args.cmd == "reported":
        print("追加", append_reported(args.text))
    elif args.cmd == "list":
        for p, t in notes_catalog():
            print(f"{p.relative_to(ROOT).as_posix():28s} {t}")
        for p, st, _ in load_progress():
            print(f"progress/{p.name:24s} {st}")


if __name__ == "__main__":
    main()
