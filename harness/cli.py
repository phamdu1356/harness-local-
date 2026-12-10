from __future__ import annotations

import argparse
import contextlib
import os
import re
import sys
import uuid

from pathlib import Path

from .agent import Agent, delegate_tool
from .client import LLMError, LMStudioClient
from .embed import EmbedClient
from .mcp import load_mcp_tools
from .memory import Memory, memory_tools
from .serve import EmbedServer, LocalServer, ServeError, find_embed_model, find_model
from .tools import Workspace, build_tools
from .ui import UI

DEFAULT_CTX = 16384
CTX_USABLE = 0.5   # phần context dành cho hội thoại; context nhỏ => mỗi bước nhanh hơn rõ rệt, phần cũ đã có bộ nhớ ngoài


SLASH_COMMANDS = {
    "/help": "xem danh sách lệnh",
    "/clear": "xoá hội thoại hiện tại",
    "/context": "xem mức dùng context và bản tóm tắt",
    "/memory": "thống kê bộ nhớ ngoài",
    "/forget": "xoá toàn bộ bộ nhớ ngoài",
    "/restart": "nạp lại code harness mới, giữ nguyên phiên (alias /reload)",
    "/exit": "thoát (alias /quit)",
}
_ALIASES = {"/reload": "/restart", "/quit": "/exit", "/?": "/help"}
_CMD_RE = re.compile(r"^/[\w?-]*$")


def resolve_command(line: str) -> tuple[str | None, list[str]]:
    """Chuẩn hoá lệnh slash. Trả (lệnh, gợi ý):
    - (lệnh, [])   khớp đúng, alias, hoặc tiền tố duy nhất (vd '/res' -> '/restart')
    - (None, [...]) trông giống lệnh nhưng không rõ: danh sách gợi ý
    - (None, [])   không phải lệnh (gửi cho model)"""
    if not _CMD_RE.match(line):
        return None, []
    line = line.lower()
    if line in SLASH_COMMANDS:
        return line, []
    if line in _ALIASES:
        return _ALIASES[line], []
    names = list(SLASH_COMMANDS) + list(_ALIASES)
    pref = sorted({_ALIASES.get(n, n) for n in names if n.startswith(line)}) if len(line) > 1 else []
    if len(pref) == 1:
        return pref[0], []
    if pref:
        return None, pref
    import difflib
    close = difflib.get_close_matches(line, names, n=3, cutoff=0.7)
    return None, list(dict.fromkeys(_ALIASES.get(n, n) for n in close)) or list(SLASH_COMMANDS)


def command_help(ui, only: list[str] | None = None) -> None:
    for name in only or SLASH_COMMANDS:
        ui.w(f"  {ui.c('accent', name.ljust(10))} {ui.c('muted', SLASH_COMMANDS[name])}")


def setup_completion() -> None:
    """Tab để gợi ý/hoàn thành lệnh slash (readline; bỏ qua nếu không có)."""
    try:
        import readline
    except ImportError:
        return
    names = sorted(set(SLASH_COMMANDS) | set(_ALIASES) - {"/?"})

    def complete(text, state):
        buf = readline.get_line_buffer()
        if not buf.startswith("/") or " " in buf:
            return None
        opts = [n + " " for n in names if n.startswith(text)]
        return opts[state] if state < len(opts) else None

    readline.set_completer(complete)
    readline.set_completer_delims(" \t\n")
    if "libedit" in (readline.__doc__ or ""):
        readline.parse_and_bind("bind ^I rl_complete")
    else:
        readline.parse_and_bind("tab: complete")
        readline.parse_and_bind("set show-all-if-ambiguous on")


class RestartRequested(Exception):
    """/restart: thoát sạch (lưu phiên, tắt MCP/server) rồi main() exec lại tiến trình với code mới."""
    def __init__(self, session_id: str | None):
        super().__init__(session_id)
        self.session_id = session_id


_PKG_DIR = Path(__file__).resolve().parent


def source_stamp() -> dict[str, float]:
    """mtime các file .py của harness, để báo khi code đã đổi từ lúc khởi động."""
    out = {}
    for f in _PKG_DIR.glob("*.py"):
        with contextlib.suppress(OSError):
            out[f.name] = f.stat().st_mtime
    return out


def check_importable() -> str | None:
    """Thử import code harness mới trong tiến trình con; trả lỗi (str) nếu hỏng, None nếu ổn."""
    import subprocess
    env = dict(os.environ)
    root = str(_PKG_DIR.parent)
    env["PYTHONPATH"] = root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    code = ("import importlib, pkgutil, harness\n"
            "for m in pkgutil.iter_modules(harness.__path__):\n"
            "    importlib.import_module('harness.' + m.name)\n")
    try:
        r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired) as e:
        return str(e)
    if r.returncode != 0:
        return (r.stderr or r.stdout).strip()[-2000:] or f"exit {r.returncode}"
    return None


def restart_argv(argv: list[str], session_id: str | None) -> list[str]:
    """argv cho tiến trình mới: bỏ --resume cũ, thêm --resume <phiên hiện tại>."""
    out, i = [], 0
    while i < len(argv):
        tok = argv[i]
        if tok == "--resume":
            i += 2 if i + 1 < len(argv) and not argv[i + 1].startswith("-") else 1
            continue
        if tok.startswith("--resume="):
            i += 1
            continue
        out.append(tok)
        i += 1
    if session_id:
        out += ["--resume", session_id]
    return out


def exec_restart(argv: list[str], session_id: str | None) -> None:
    new = [sys.executable, "-m", "harness", *restart_argv(argv, session_id)]
    env = dict(os.environ)
    root = str(_PKG_DIR.parent)   # để `-m harness` luôn trỏ về đúng mã nguồn này
    if root not in env.get("PYTHONPATH", "").split(os.pathsep):
        env["PYTHONPATH"] = root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    sys.stdout.flush(); sys.stderr.flush()
    os.execve(sys.executable, new, env)


def common_parser() -> argparse.ArgumentParser:
    """Các cờ dùng chung cho REPL và eval."""
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("-m", "--model", default=os.environ.get("HARNESS_MODEL"),
                    help="id model trong LM Studio (mặc định: model đang load)")
    ap.add_argument("--host", default=os.environ.get("LMSTUDIO_HOST", "http://localhost:1234"))
    ap.add_argument("--text-tools", action="store_true",
                    help="model không hỗ trợ tool-calling native: mô tả tool trong prompt")
    ap.add_argument("--local", nargs="?", const="", metavar="MODEL",
                    help="tự chạy llama-server (không cần LM Studio). MODEL: đường dẫn .gguf hoặc một phần tên")
    ap.add_argument("--cpu", action="store_true", help="chạy model hoàn toàn bằng CPU (ngụ ý --local, không dùng GPU)")
    ap.add_argument("--threads", type=int, default=0, help="số luồng CPU khi dùng --cpu (mặc định: 8)")
    ap.add_argument("--ctx", type=int, default=None,
                    help="context (mặc định: tự đọc từ server; --local: 16384). Làm ngân sách dọn context")
    ap.add_argument("--port", type=int, default=8081, help="cổng khi dùng --local")
    ap.add_argument("--effort", choices=["low", "medium", "high"], default="medium",
                    help="mức suy nghĩ: low ngắn gọn · medium (mặc định) · high suy nghĩ kỹ, tự kiểm tra")
    ap.add_argument("--think", choices=["on", "off", "auto"], default="auto",
                    help="bật/tắt chế độ suy nghĩ khi dùng --local")
    ap.add_argument("--embed", metavar="MODEL", help="model embedding .gguf (đường dẫn hoặc một phần tên); mặc định tự tìm")
    ap.add_argument("--no-embed", action="store_true", help="không dùng embedding (chỉ tìm theo từ khoá BM25)")
    ap.add_argument("--no-memory", action="store_true", help="tắt bộ nhớ ngoài")
    ap.add_argument("--no-summary", action="store_true", help="không tóm tắt hội thoại cũ khi đẩy ra khỏi context")
    ap.add_argument("--no-sandbox", action="store_true", help="KHÔNG nhốt bash trong workspace (nguy hiểm)")
    ap.add_argument("--verify", metavar="LỆNH", help="lệnh kiểm tra tự động chạy khi agent báo xong (vd: 'python3 -m unittest'); "
                    "thất bại thì agent phải sửa tiếp, không cho báo xong")
    ap.add_argument("--verify-rounds", type=int, default=3, help="số vòng sửa tối đa sau khi kiểm tra thất bại")
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--max-steps", type=int, default=25)
    return ap


@contextlib.contextmanager
def backends(a):
    """Bật llama-server (nếu --local/--cpu) và server embedding; tự tắt khi thoát. Đặt a.host, a.model, a.embedder."""
    servers = []
    a.embedder = None
    try:
        if a.cpu and a.local is None:
            a.local = ""
        if a.local is not None:
            server = LocalServer(find_model(a.local or None), a.port, a.ctx or DEFAULT_CTX, reasoning=a.think,
                                 effort=a.effort, cpu=a.cpu, threads=a.threads or (8 if a.cpu else 0))
            print(f"Khởi động llama-server ({'CPU' if a.cpu else 'GPU'}) · {server.model.name} · ctx {server.ctx}"
                  " ... (nạp model có thể mất 10–60s)", flush=True)
            servers.append(server)
            server.start()
            a.host, a.model = server.host, a.model or "local"
        if not a.no_memory and not a.no_embed:
            try:
                emb = EmbedServer(find_embed_model(a.embed), a.port + 1)
                print(f"Khởi động embedding (CPU) · {emb.model.name} ...", flush=True)
                servers.append(emb)
                emb.start()
                a.embedder = EmbedClient(emb.host)
            except ServeError as e:
                print(f"⚠ không bật embedding ({str(e).splitlines()[0]}); dùng tìm kiếm từ khoá.", file=sys.stderr)
        yield a
    finally:
        for srv in servers:
            srv.stop()


def make_client(a) -> tuple[LMStudioClient, int]:
    """Client + context thực tế (đọc từ server, hoặc --ctx, hoặc mặc định)."""
    if not a.host.startswith("http"):
        a.host = "http://" + a.host
    client = LMStudioClient(a.model, a.host, a.temperature)
    client.ensure_model()
    return client, a.ctx or client.context_length() or DEFAULT_CTX


def make_agent(a, client, ctx: int, ws: Workspace, ui: UI, memory: Memory | None, extra: str = "",
               mcp: bool = True) -> tuple[Agent, list]:
    tools = build_tools(ws, sandbox=not getattr(a, "no_sandbox", False))
    servers = []
    if mcp:
        mcp_tools, servers = load_mcp_tools(ws.root, warn=lambda m: ui.w(ui.c("warn", m)))
        tools.update(mcp_tools)
    def verify():
        out = tools["bash"].fn(a.verify)
        m = re.search(r"\[exit (\d+)\]\s*$", out)
        return bool(m and m.group(1) == "0"), out

    agent = Agent(client, tools, ws, ui=ui, memory=memory, effort=a.effort, text_tools=a.text_tools,
                  verify=verify if getattr(a, "verify", None) else None, verify_rounds=getattr(a, "verify_rounds", 3),
                  system_extra=extra, max_steps=a.max_steps, summarize=not a.no_summary,
                  max_context_tokens=int(ctx * CTX_USABLE), ctx_total=ctx,
                  auto_approve=not getattr(a, "ask", False))
    if memory:
        tools.update(memory_tools(memory, lambda: agent.turn))
    d = delegate_tool(agent)
    tools[d.name] = d
    agent.reset()  # nạp danh sách tool đầy đủ (cần cho --text-tools)
    return agent, servers


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="harness",
        parents=[common_parser()],
        description="Agent coding CLI cho LLM local (LM Studio / llama-server)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Lệnh con:\n  eval [CỜ]            chạy bộ đánh giá tự động (xem: harness eval --help)",
    )
    ap.add_argument("-C", "--cwd", default=".", help="workspace (mặc định: thư mục hiện tại)")
    ap.add_argument("-p", "--prompt", help="chạy một lần rồi thoát")
    ap.add_argument("--ask", action="store_true", help="hỏi duyệt trước khi ghi/xoá/chạy lệnh (mặc định: toàn quyền)")
    ap.add_argument("-y", "--yes", action="store_true", help=argparse.SUPPRESS)  # giữ cho tương thích
    ap.add_argument("--system", help="prompt bổ sung (văn bản, hoặc @đường/dẫn/file)")
    ap.add_argument("--goal", help="mục tiêu lớn: agent tự lập kế hoạch, harness giao từng việc nhỏ với ngân sách bước riêng")
    ap.add_argument("--step-budget", type=int, default=30, help="số bước tối đa cho MỖI việc trong --goal")
    ap.add_argument("--max-items", type=int, default=10, help="số việc tối đa trong --goal")
    ap.add_argument("--no-require-tests", action="store_true", help="--goal: không đòi test đi kèm khi đổi mã")
    ap.add_argument("--oracle", metavar="SCRIPT", help="script nghiệm thu độc lập (ngoài sandbox) cho --stages")
    ap.add_argument("--stages", action="store_true", help="làm lần lượt từng giai đoạn của --oracle, mỗi giai đoạn kiểm chứng bằng oracle")
    ap.add_argument("--start-stage", type=int, default=1, help="bắt đầu từ giai đoạn này")
    ap.add_argument("--stage-rounds", type=int, default=4, help="số vòng sửa tối đa cho mỗi giai đoạn")
    ap.add_argument("--resume", nargs="?", const="last", metavar="TÊN", help="mở lại phiên đã lưu (mặc định: phiên gần nhất)")
    ap.add_argument("--session", metavar="TÊN", help="lưu phiên này thêm dưới tên TÊN")
    ap.add_argument("--sessions", action="store_true", help="liệt kê các phiên đã lưu trong workspace rồi thoát")
    return ap


def list_sessions(ws_root: Path) -> int:
    """In các phiên đã lưu (mới nhất trước): tên để --resume, thời gian, số lượt, câu hỏi đầu."""
    from datetime import datetime
    sess_dir = ws_root / ".harness" / "sessions"
    files = sorted((p for p in sess_dir.glob("*.json") if p.stem != "last"),
                   key=lambda p: p.stat().st_mtime, reverse=True) if sess_dir.is_dir() else []
    if not files:
        print(f"Chưa có phiên nào trong {sess_dir}")
        return 0
    print(f"Phiên đã lưu trong {sess_dir} (mở lại: --resume TÊN)")
    for p in files:
        data = Agent._parse_session(p)
        if data is None:
            continue
        first = next((m.get("content") for m in data["messages"]
                      if m.get("role") == "user" and isinstance(m.get("content"), str)
                      and not m["content"].startswith("[")), "")
        first = " ".join(first.split())
        when = datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
        print(f"  {p.stem:<22} {when}  {data['turn']:>3} lượt  {first[:70]}")
    return 0


def _extract_eval_argv(ap: argparse.ArgumentParser, argv: list[str]) -> list[str] | None:
    if argv and argv[0] == "eval":
        return argv[1:]
    opt_map = {opt: act for act in ap._actions for opt in act.option_strings}
    no_val = (argparse._StoreTrueAction, argparse._StoreFalseAction, argparse._HelpAction,
              argparse._CountAction, argparse._VersionAction)
    i = 0
    while i < len(argv):
        tok = argv[i]
        if tok == "--":
            return None
        if tok == "eval":
            return argv[:i] + argv[i + 1:]
        if tok.startswith("-") and "=" not in tok:
            act = opt_map.get(tok)
            if act and not isinstance(act, no_val):
                if act.nargs is None:
                    i += 2
                    continue
                if act.nargs == "?" and i + 1 < len(argv) and not argv[i + 1].startswith("-") and argv[i + 1] != "eval":
                    i += 2
                    continue
        i += 1
    return None


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    ap = _build_parser()
    if argv and argv[0] == "ctx":
        from .ctxctl import main as ctx_main
        return ctx_main(argv[1:])
    eval_argv = _extract_eval_argv(ap, argv)
    if eval_argv is not None:
        from .evals import main as eval_main
        return eval_main(eval_argv)
    a = ap.parse_args(argv)
    if a.threads < 0:
        ap.error("--threads phải >= 0")
    if a.threads and not a.cpu and a.local is None:
        print("⚠ --threads chỉ có tác dụng khi dùng --local hoặc --cpu; đang bỏ qua.", file=sys.stderr)
    extra = a.system or ""
    if extra.startswith("@"):
        try:
            extra = Path(extra[1:]).read_text()
        except OSError as e:
            print(f"✗ Không đọc được file --system '{extra[1:]}': {e}", file=sys.stderr)
            return 1
    a._system_text = extra
    if a.oracle and not a.stages:
        print("✗ --oracle chỉ dùng cùng --stages", file=sys.stderr)
        return 1
    if a.stages:
        if not a.oracle:
            print("✗ --stages cần --oracle SCRIPT", file=sys.stderr)
            return 1
        from .stages import Oracle, OracleError
        try:
            a._stages = Oracle(a.oracle, Path(a.cwd).resolve()).list_stages()
        except OracleError as e:
            print(f"✗ {e}", file=sys.stderr)
            return 1
    if a.sessions:
        return list_sessions(Path(a.cwd).resolve())
    if a.resume:
        sess_path = Path(a.cwd).resolve() / ".harness" / "sessions" / f"{a.resume}.json"
        if not sess_path.is_file() or Agent._parse_session(sess_path) is None:
            print(f"✗ Không tìm thấy hoặc hỏng phiên '{a.resume}' trong {sess_path.parent}", file=sys.stderr)
            return 1
    try:
        with backends(a):
            return run(a)
    except (LLMError, ServeError) as e:
        print(f"✗ {e}", file=sys.stderr)
        return 1
    except RestartRequested as r:
        print("↻ khởi động lại harness ...", flush=True)
        exec_restart(argv, r.session_id)
        return 0  # không tới đây (execve thay tiến trình)


def _ensure_harness_gitignore(root: Path) -> None:
    gi = root / ".harness" / ".gitignore"
    if not gi.exists():
        gi.parent.mkdir(parents=True, exist_ok=True)
        gi.write_text("*\n")


def run(a) -> int:
    ws = Workspace(a.cwd)
    ui = UI()
    if hasattr(a, "_system_text"):
        extra = a._system_text
    else:
        extra = a.system or ""
        if extra.startswith("@"):
            try:
                extra = Path(extra[1:]).read_text()
            except OSError as e:
                ui.error(f"không đọc được file --system '{extra[1:]}': {e}")
                return 1
    client, ctx = make_client(a)
    memory = None if a.no_memory else Memory(ws.root / ".harness" / "memory.db", uuid.uuid4().hex[:8], a.embedder)
    mcp_servers: list = []
    sess_dir = ws.root / ".harness" / "sessions"
    save = lambda: None
    save_quietly = lambda: None
    try:
        if memory and memory.embedder:
            n = memory.backfill()
            if n:
                ui.w(ui.c("muted", f"◌ đã nhúng bù {n} mục cũ vào bộ nhớ"))
        agent, mcp_servers = make_agent(a, client, ctx, ws, ui, memory, extra)
        # mỗi phiên một file riêng (không bị phiên sau ghi đè); --resume sẽ lấy lại id cũ trong load()
        from datetime import datetime
        agent.session_id = datetime.now().strftime("%Y%m%d-%H%M%S")

        def save():
            _ensure_harness_gitignore(ws.root)
            for n in ("last", a.session, agent.session_id):
                if n:
                    agent.save(sess_dir / f"{n}.json")

        def save_quietly():
            try:
                save()
            except OSError:
                pass   # không để lỗi ghi đĩa che mất lỗi gốc

        if a.resume:
            new_id = agent.session_id
            if agent.load(sess_dir / f"{a.resume}.json"):
                if agent.session_id == new_id and a.resume != "last":
                    agent.session_id = a.resume   # phiên lưu kiểu cũ (chưa có id): ghi tiếp vào chính file đó
                ui.w(ui.c("muted", f"◌ đã mở lại phiên '{a.resume}' ({agent.turn} lượt)"))
            else:
                ui.error(f"không tìm thấy hoặc hỏng phiên '{a.resume}' trong {sess_dir}")
                return 1
        if a.stages:
            from .stages import Oracle, OracleError, exit_code, report as stage_report, run_stages
            if not a.oracle:
                ui.error("--stages cần --oracle SCRIPT")
                return 1
            unit = None
            if a.verify:
                def unit():
                    out = agent.tools["bash"].fn(a.verify)
                    m = re.search(r"\[exit (\d+)\]\s*$", out)
                    return bool(m and m.group(1) == "0"), out
            oracle = Oracle(a.oracle, ws.root)
            try:
                stages_list = a._stages if hasattr(a, "_stages") else oracle.list_stages()
            except OracleError as e:
                ui.error(str(e))
                return 1
            last_stage = max((s["id"] for s in stages_list), default=0)
            results = run_stages(agent, oracle, a.step_budget, a.stage_rounds, a.start_stage,
                                 unit_verify=unit, on_stage_done=save, stages=stages_list)
            save()
            ui.w("\n" + stage_report(results))
            return exit_code(results, last_stage)
        if a.goal:
            from .goal import report, run_goal
            results = run_goal(agent, a.goal, a.step_budget, a.max_items, require_tests=not a.no_require_tests,
                               on_item_done=save)
            save()
            ui.w("\n" + report(results))
            return 0 if results and all(r.status == "done" for r in results) and getattr(results, "final_ok", True) else 2
        if a.prompt:
            agent.run(a.prompt)
            save()
            if agent.exhausted or (agent.verify and getattr(agent, "last_verify_ok", None) is not True):
                return 2
            return 0
        ui.banner(client.model, str(ws.root))
        setup_completion()
        stamp = source_stamp()
        while True:
            if stamp is not None and source_stamp() != stamp:
                ui.w(ui.c("warn", "◌ code harness đã thay đổi · gõ /restart để nạp bản mới (giữ nguyên phiên)"))
                stamp = None   # chỉ báo một lần
            try:
                line = input(ui.prompt()).strip()
            except (EOFError, KeyboardInterrupt):
                print()
                return 0
            if not line:
                continue
            cmd, hints = resolve_command(line)
            if cmd is None and _CMD_RE.match(line):
                if line == "/" or not hints:
                    ui.w(ui.c("muted", "Các lệnh (Tab để hoàn thành):"))
                    command_help(ui)
                else:
                    ui.w(ui.c("warn", f"Không có lệnh {line}. Ý bạn là:"))
                    command_help(ui, hints)
                continue
            if cmd and cmd != line.lower():
                ui.w(ui.c("dim", f"→ {cmd}"))
            line = cmd or line
            if line == "/help":
                command_help(ui)
                continue
            if line == "/exit":
                return 0
            if line == "/restart":
                ui.w(ui.c("muted", "◌ kiểm tra code harness mới ..."))
                err = check_importable()
                if err:
                    ui.error("code harness mới đang lỗi, chưa khởi động lại (phiên hiện tại vẫn chạy):\n" + err)
                    continue
                save()
                raise RestartRequested(agent.session_id if agent.turn else None)
            if line == "/memory":
                st = memory.stats() if memory else None
                ui.w(ui.c("muted", "Bộ nhớ ngoài: " + (", ".join(f"{k} {v}" for k, v in st.items()) or "trống") if memory else "Bộ nhớ ngoài đang tắt."))
                continue
            if line == "/context":
                ui.w(ui.c("muted", f"context {agent.ctx_info() or 'chưa đo'} · ngân sách hội thoại ~{agent._budget()} ký tự "
                                   f"(~{agent._cpt:.1f} ký tự/token) · tóm tắt {'có' if agent.summary else 'chưa'}"))
                if agent.summary:
                    ui.w(ui.c("dim", agent.summary))
                continue
            if line == "/forget":
                if memory:
                    memory.clear()
                ui.w(ui.c("muted", "Đã xoá bộ nhớ ngoài."))
                continue
            if line == "/clear":
                agent.reset()
                save_quietly()
                ui.w(ui.c("muted", "Đã xoá hội thoại."))
                continue
            try:
                agent.run(line)
                save()
            except KeyboardInterrupt:
                agent.cleanup_interrupted()
                save_quietly()
                ui.w(ui.c("muted", "\n[đã ngắt]"))
            except LLMError as e:   # server lỗi giữa chừng: báo rồi cho gõ tiếp, đừng đóng cả phiên
                ui.error(str(e))
                if agent.drop_dangling_turn():
                    ui.w(ui.c("muted", "(lượt này chưa được xử lý, hãy gõ lại)"))
                else:
                    agent.cleanup_interrupted()
                save_quietly()
    except LLMError as e:
        agent.cleanup_interrupted()
        ui.error(str(e))
        save_quietly()   # giữ lại những gì đã làm để --resume
        return 1
    finally:
        for s in mcp_servers:
            s.stop()
        if memory:
            memory.close()


if __name__ == "__main__":
    sys.exit(main())
