"""记忆整理（dreaming）

读 memory/notes、memory/progress 和最近的日志，做一次离线复盘：
  - 哪些笔记太久没更新（可能就是过期事实）
  - 哪些笔记标题重复
  - 哪些任务卡住太久
  - 哪些文件过大（该拆）
默认只生成 dreams/YYYYMMDD.md 报告；加 --apply 才重写 index.md 的索引块。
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
INDEX = ROOT / "index.md"

STALE_NOTE_DAYS = 30
STALE_TASK_DAYS = 7
BIG_FILE_BYTES = 10_000


def read(p: Path) -> str:
    return p.read_text(encoding="utf-8") if p.exists() else ""


def title_of(text: str, fallback: str) -> str:
    for line in text.splitlines():
        if line.startswith("#"):
            return line.lstrip("# ").strip()
    return fallback


def days_since(p: Path) -> float:
    ts = p.stat().st_mtime
    return (datetime.datetime.now().timestamp() - ts) / 86400.0


def collect():
    notes = []
    for p in sorted(NOTES.glob("*.md")):
        t = read(p)
        notes.append({
            "path": p,
            "title": title_of(t, p.stem),
            "days": days_since(p),
            "bytes": p.stat().st_size,
            "lines": len(t.splitlines()),
        })
    tasks = []
    for p in sorted(PROGRESS.glob("*.md")):
        if p.name.lower() == "readme.md":
            continue
        t = read(p)
        m = re.search(r"^status:\s*(\w+)", t, re.M)
        tasks.append({
            "path": p,
            "status": m.group(1) if m else "unknown",
            "days": days_since(p),
            "title": title_of(t, p.stem),
        })
    return notes, tasks


def _age(days: float) -> str:
    return "今天" if days < 1 else f"{days:.0f} 天前"


def regenerate_index(notes, tasks) -> None:
    block = ["<!-- AUTO:INDEX:BEGIN -->"]
    for n in notes:
        block.append(f"- `notes/{n['path'].name}` — {n['title']}（{_age(n['days'])}更新）")
    block += ["", "## 任务进度"]
    if tasks:
        for t in tasks:
            block.append(f"- `progress/{t['path'].name}` — {t['status']}（{_age(t['days'])}）")
    else:
        block.append("- （无）")
    block.append("<!-- AUTO:INDEX:END -->")

    text = read(INDEX)
    if "<!-- AUTO:INDEX:BEGIN -->" in text and "<!-- AUTO:INDEX:END -->" in text:
        text = re.sub(
            r"<!-- AUTO:INDEX:BEGIN -->.*?<!-- AUTO:INDEX:END -->",
            "\n".join(block),
            text,
            flags=re.S,
        )
    else:
        text = text.rstrip() + "\n\n" + "\n".join(block) + "\n"
    INDEX.write_text(text, encoding="utf-8")


def dream(apply: bool = False) -> str:
    notes, tasks = collect()
    lines = [f"# 记忆整理 {datetime.datetime.now():%Y-%m-%d %H:%M}", ""]

    lines.append("## 笔记")
    for n in notes:
        flag = []
        if n["days"] > STALE_NOTE_DAYS:
            flag.append(f"过期风险：{n['days']:.0f} 天未更新")
        if n["bytes"] > BIG_FILE_BYTES:
            flag.append(f"文件偏大：{n['bytes']} B")
        lines.append(f"- {n['path'].name}（{n['title']}）" + ("；" + "；".join(flag) if flag else ""))

    dup = {}
    for n in notes:
        dup.setdefault(n["title"], []).append(n["path"].name)
    dup_hits = {k: v for k, v in dup.items() if len(v) > 1}
    lines += ["", "## 重复标题"]
    lines += [f"- {k}: {', '.join(v)}" for k, v in dup_hits.items()] or ["- 无"]

    lines += ["", "## 任务"]
    for t in tasks:
        flag = f"卡住 {t['days']:.0f} 天" if t["status"] in ("active", "blocked") and t["days"] > STALE_TASK_DAYS else ""
        lines.append(f"- {t['path'].name}: {t['status']}" + ("（" + flag + "）" if flag else ""))
    if not tasks:
        lines.append("- 无")

    lines += ["", "## 建议动作"]
    if any(n["days"] > STALE_NOTE_DAYS for n in notes):
        lines.append("- 对过期笔记逐条重新验证（尤其是空间坐标、设备状态），确认后改 mtime 或重写")
    if dup_hits:
        lines.append("- 合并重复标题的笔记")
    if any(t["status"] in ("active", "blocked") and t["days"] > STALE_TASK_DAYS for t in tasks):
        lines.append("- 清理卡住的任务：改为 done，或写清阻塞原因")
    if not any(n["days"] > STALE_NOTE_DAYS for n in notes) and not dup_hits:
        lines.append("- 没有明显问题")

    DREAMS.mkdir(parents=True, exist_ok=True)
    out = DREAMS / f"{datetime.datetime.now():%Y%m%d}.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")

    if apply:
        regenerate_index(notes, tasks)
    return str(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true", help="同时重写 index.md 的索引块")
    args = ap.parse_args()
    print(dream(args.apply))


if __name__ == "__main__":
    main()
