"""`harness ctx`: xem và quản lý context của một phiên đã lưu (dùng cho Harness Hub, in JSON).

    python3 -m harness ctx -C WS [--session ID]                       # xem (mặc định: phiên gần nhất)
    python3 -m harness ctx -C WS --session ID --action compact        # dọn: chỉ giữ lượt cuối, phần cũ gộp vào tóm tắt
    python3 -m harness ctx -C WS --session ID --action clear          # xoá hội thoại khỏi context (bộ nhớ ngoài vẫn còn)
    python3 -m harness ctx -C WS --session ID --action drop-summary   # bỏ bản tóm tắt + nhật ký hành động
    python3 -m harness ctx -C WS --action forget-memory               # xoá toàn bộ bộ nhớ ngoài của dự án
    python3 -m harness ctx -C WS --action delete-note --id N          # xoá một ghi chú (remember)
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

from .agent import CONTEXT_FILES, Agent

CTX_USABLE = 0.5   # khớp cli.CTX_USABLE: phần context dành cho hội thoại trước khi harness tự dọn


def _sess_path(root: Path, session: str | None) -> Path:
    return root / ".harness" / "sessions" / f"{session or 'last'}.json"


def _msg_len(m: dict) -> int:
    return Agent._msg_len(m)


def info(root: Path, session: str | None) -> dict:
    out: dict = {"workspace": str(root)}
    p = _sess_path(root, session)
    data = Agent._parse_session(p) if p.is_file() else None
    if data is not None:
        msgs = data["messages"]
        body = [m for m in msgs if m.get("role") != "system"]
        sysm = next((m for m in msgs if m.get("role") == "system"), None)
        by_role: dict[str, int] = {}
        for m in body:
            role = "tool" if m.get("role") == "tool" or (m.get("content") or "").startswith("<tool_result>") else m.get("role", "?")
            by_role[role] = by_role.get(role, 0) + _msg_len(m)
        ctx = data.get("ctx") if isinstance(data.get("ctx"), dict) else {}
        cpt = float(ctx.get("cpt") or 3.0)
        chars = sum(by_role.values()) + (_msg_len(sysm) if sysm else 0)
        turn, flt = data["turn"], data["first_live_turn"]
        total = ctx.get("total") or 0
        out["session"] = {
            "id": data.get("id") or p.stem,
            "turn": turn,
            "first_live_turn": flt,
            "live_turns": max(0, turn - flt + 1),
            "evicted_turns": max(0, flt - 1),
            "messages": len(body),
            "chars": chars,
            "system_chars": _msg_len(sysm) if sysm else 0,
            "by_role": by_role,
            "est_tokens": int(chars / cpt),
            "prompt_tokens": int(ctx.get("prompt_tokens") or 0),
            "ctx_total": int(total),
            "budget_tokens": int(total * CTX_USABLE) if total else 0,
            "archived_messages": len(data.get("archive") or []),
            "summary": data.get("summary") or "",
            "ledger": data.get("ledger") or [],
            "todo": data.get("todo") or [],
        }
    else:
        out["session"] = None
    db = root / ".harness" / "memory.db"
    mem = {"stats": {}, "notes": []}
    if db.is_file():
        try:
            con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
            mem["stats"] = dict(con.execute("SELECT kind, COUNT(*) FROM mem GROUP BY kind").fetchall())
            mem["notes"] = [{"id": r, "content": c, "ts": ts} for r, c, ts in con.execute(
                "SELECT rowid, content, ts FROM mem WHERE kind='note' ORDER BY ts DESC LIMIT 100")]
            con.close()
        except sqlite3.Error as e:
            mem["error"] = str(e)
    out["memory"] = mem
    pf = next((root / n for n in CONTEXT_FILES if (root / n).is_file()), None)
    out["project_file"] = {"name": pf.name, "chars": len(pf.read_text(errors="replace"))} if pf else None
    return out


class _Quiet:
    """UI im lặng cho thao tác nền."""
    def __getattr__(self, _):
        return lambda *a, **k: None


def _load_agent(root: Path, session: str | None, host: str | None) -> tuple[Agent, Path, dict]:
    from .client import LMStudioClient
    from .tools import Workspace, build_tools
    p = _sess_path(root, session)
    data = Agent._parse_session(p) if p.is_file() else None
    if data is None:
        raise SystemExit(f"không tìm thấy phiên '{session or 'last'}' trong {p.parent}")
    client = LMStudioClient(None, host or "http://127.0.0.1:8080", 0.2)
    ws = Workspace(str(root))
    db = root / ".harness" / "memory.db"
    memory = None
    if db.is_file():
        from .memory import Memory
        memory = Memory(db)   # để prompt hệ thống dựng lại giống lúc chạy thật (có phần hướng dẫn bộ nhớ)
    agent = Agent(client, build_tools(ws, sandbox=False), ws, ui=_Quiet(), summarize=True, memory=memory)
    agent.load(p)
    return agent, p, data


def _save(agent: Agent, p: Path, data: dict, reset_tokens: bool) -> None:
    """Ghi lại đúng file phiên (và last.json nếu nó cùng phiên), giữ thông tin ctx đã đo."""
    agent.save(p)
    old = data.get("ctx") if isinstance(data.get("ctx"), dict) else {}
    d = json.loads(p.read_text())
    d["ctx"] = {"total": old.get("total", 0), "cpt": old.get("cpt", 3.0),
                # sau khi dọn, số token đo lần trước không còn đúng: để 0 thì Hub dùng ước lượng
                "prompt_tokens": 0 if reset_tokens else old.get("prompt_tokens", 0)}
    p.write_text(json.dumps(d, ensure_ascii=False))
    last = p.parent / "last.json"
    if p.name != "last.json" and last.is_file():
        ld = Agent._parse_session(last)
        if ld and ld.get("id") == agent.session_id:
            last.write_text(p.read_text())


def compact_to_last_turn(agent: Agent, summarize: bool = True) -> int:
    """Đẩy mọi lượt trừ lượt cuối ra khỏi context; ghi vào nhật ký hành động và (nếu được) tóm tắt."""
    starts = [i for i, m in enumerate(agent.messages) if "_turn" in m]
    if len(starts) <= 1:
        return 0
    evicted = agent.messages[starts[0]:starts[-1]]
    agent._archive(evicted)
    del agent.messages[starts[0]:starts[-1]]
    agent.first_live_turn = agent.messages[starts[0]]["_turn"]
    agent._ledger_add(evicted)
    agent._apply_system()
    if summarize:
        agent._update_summary(evicted)   # cần server model; lỗi thì bỏ qua (nội dung vẫn ở bộ nhớ ngoài)
    return len(starts) - 1


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="harness ctx", description="Xem/quản lý context của phiên đã lưu (JSON)")
    ap.add_argument("-C", "--cwd", default=".")
    ap.add_argument("--session", help="id phiên (mặc định: phiên gần nhất)")
    ap.add_argument("--action", default="info",
                    choices=["info", "compact", "clear", "drop-summary", "forget-memory", "delete-note"])
    ap.add_argument("--id", type=int, help="rowid ghi chú cho --action delete-note")
    ap.add_argument("--host", default=None, help="server model (cho compact có tóm tắt)")
    ap.add_argument("--no-summary", action="store_true", help="compact: không gọi model để tóm tắt")
    a = ap.parse_args(argv)
    root = Path(a.cwd).resolve()
    msg = ""
    try:
        if a.action in ("compact", "clear", "drop-summary"):
            agent, p, data = _load_agent(root, a.session, a.host)
            n = 0
            if a.action == "compact":
                n = compact_to_last_turn(agent, summarize=not a.no_summary)
                msg = f"đã đẩy {n} lượt cũ ra khỏi context" if n else "chỉ còn một lượt, không có gì để dọn"
            elif a.action == "clear":
                sid = agent.session_id
                agent.reset()
                agent.session_id = sid
                msg = "đã xoá hội thoại khỏi context (bộ nhớ ngoài vẫn giữ)"
            else:
                agent.summary, agent.ledger = "", []
                agent._apply_system()
                msg = "đã bỏ tóm tắt và nhật ký hành động"
            if a.action != "compact" or n:
                _save(agent, p, data, reset_tokens=a.action != "drop-summary")
            if agent.memory:
                agent.memory.close()
        elif a.action == "forget-memory":
            db = root / ".harness" / "memory.db"
            if db.is_file():
                from .memory import Memory
                m = Memory(db)
                m.clear()
                m.close()
            msg = "đã xoá bộ nhớ ngoài của dự án"
        elif a.action == "delete-note":
            if a.id is None:
                raise SystemExit("--action delete-note cần --id")
            con = sqlite3.connect(root / ".harness" / "memory.db")
            n = con.execute("DELETE FROM mem WHERE rowid=? AND kind='note'", (a.id,)).rowcount
            con.execute("DELETE FROM vec WHERE rid=?", (a.id,))
            con.commit()
            con.close()
            msg = "đã xoá ghi chú" if n else "không thấy ghi chú này"
    except SystemExit as e:
        print(json.dumps({"ok": False, "error": str(e)}, ensure_ascii=False))
        return 1
    except Exception as e:  # trả lỗi dạng JSON cho Hub
        print(json.dumps({"ok": False, "error": f"{type(e).__name__}: {e}"}, ensure_ascii=False))
        return 1
    out = info(root, a.session)
    out["ok"], out["message"] = True, msg
    print(json.dumps(out, ensure_ascii=False))
    return 0
