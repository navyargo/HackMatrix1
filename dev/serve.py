"""Local test UI for the reconciliation solution (dev only; not part of the ZIP).

Usage: python dev/serve.py [--port 8765] [--solution PATH/solution.py]

Plays labelled worlds through decide() exactly like dev/evaluate.py, shows the
query trace, every payment's final posterior and outcome, and runs the official
packet/local_check.py on the same world(s) as a subprocess. Upload any JSON in
the packet format (list of {observation, matches}) to test new data.
Binds to 127.0.0.1 only. Restart the server to pick up code/params changes.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import ModuleType
from typing import Any
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[1]
PACKET = ROOT / "packet"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import run_world, summary

PACKET_SETS = ("smoke", "training", "practice")
MAX_UPLOAD = 64 * 2**20


class Lab:
    """Holds the loaded solution and datasets; runs are serialised (module globals)."""

    def __init__(self, solution_path: Path) -> None:
        self.solution_path = solution_path
        self.lock = threading.Lock()
        spec = importlib.util.spec_from_file_location("participant_solution", solution_path)
        if spec is None or spec.loader is None:
            raise SystemExit(f"cannot load {solution_path}")
        self.mod: ModuleType = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.mod)
        # Resolved via the solution's own sys.path entry, so these match the code under test.
        from recon_joint import marginals
        from recon_parse import parse
        self._marginals, self._parse = marginals, parse
        self.data: dict[str, list[dict[str, Any]]] = {}
        self.files: dict[str, Path] = {}
        for name in PACKET_SETS:
            path = PACKET / f"{name}.json"
            if path.exists():
                self.data[name] = json.loads(path.read_text())
                self.files[name] = path

    def add_upload(self, name: str, items: Any) -> str:
        if isinstance(items, dict):
            items = [items]
        if not isinstance(items, list) or not items:
            raise ValueError("expected a non-empty list of {observation, matches}")
        for k, it in enumerate(items):
            if not isinstance(it, dict) or "observation" not in it or "matches" not in it:
                raise ValueError(f"item {k}: needs 'observation' and 'matches' (labels drive query answers)")
        key = "upload:" + (Path(name).stem or "data")
        tmp = Path(tempfile.mkdtemp(prefix="recon_upload_")) / "data.json"
        tmp.write_text(json.dumps(items))
        self.data[key], self.files[key] = items, tmp
        return key

    def local_check(self, key: str, index: int | None = None) -> dict[str, Any]:
        """Run the official checker on one world (index) or the whole set."""
        path = self.files[key]
        if index is not None:
            tmpdir = Path(tempfile.mkdtemp(prefix="recon_lc_"))
            path = tmpdir / "one.json"
            path.write_text(json.dumps([self.data[key][index]]))
        proc = subprocess.run(
            [sys.executable, "-I", str(PACKET / "local_check.py"), str(self.solution_path), str(path)],
            cwd=PACKET, capture_output=True, text=True, timeout=600, check=False,
        )
        tail = (proc.stdout + proc.stderr).strip().splitlines()[-6:]
        return {"ok": proc.returncode == 0, "exit": proc.returncode, "tail": tail}

    def world(self, key: str, index: int) -> dict[str, Any]:
        item = self.data[key][index]
        with self.lock:
            res = run_world(self.mod, item)
            world = self._parse(res["obs"])
            m = self._marginals(self.mod._probs(world))
        return {**_score_fields(res), "rows": _payment_rows(item, res, world, m),
                "steps": res["steps"], "n": len(self.data[key]), "local_check": self.local_check(key, index)}

    def all(self, key: str) -> dict[str, Any]:
        with self.lock:
            res = [run_world(self.mod, it) for it in self.data[key]]
        return {"summary": summary(res), "worlds": [_score_fields(r) for r in res],
                "local_check": self.local_check(key)}


def _score_fields(r: dict[str, Any]) -> dict[str, Any]:
    return {k: r[k] for k in ("score", "U", "W", "R", "V", "q", "nwrong", "nlinks", "tmax")}


def _payment_rows(item: dict[str, Any], res: dict[str, Any], world: Any, m: dict) -> list[dict]:
    obs, truth = res["obs"], item["matches"]
    linked = {x["payment_id"]: x["invoice_id"] for x in res["action"]["matches"]}
    queried = {s["payment_id"] for s in res["steps"] if s["op"] == "query"}
    uniq = {t["transaction_id"]: t for t in obs["transactions"]}
    rows = []
    for p in world.payments:
        pid = p.payment_id
        gross = sum(max(0, t["gross"]) for t in uniq.values() if t["payment_id"] == pid)
        dist = m.get(pid, {})
        best = max(dist.items(), key=lambda kv: kv[1], default=(None, 0.0))
        t, got = truth.get(pid), linked.get(pid)
        if got is not None:
            outcome = "correct" if got == t else "wrong"
        else:
            outcome = "suspense_ok" if t is None else "missed"
        rows.append({
            "payment_id": pid, "channel": p.channel, "sender": p.sender,
            "gross": gross, "truth": t, "linked": got, "best": best[0], "p_best": round(best[1], 4),
            "p_null": round(dist.get(None, 0.0), 4), "n_cand": sum(1 for k in dist if k is not None),
            "queried": pid in queried, "outcome": outcome,
        })
    order = {"wrong": 0, "missed": 1, "correct": 2, "suspense_ok": 3}
    return sorted(rows, key=lambda r: (order[r["outcome"]], -r["gross"]))


def make_handler(lab: Lab) -> type[BaseHTTPRequestHandler]:
    page = (Path(__file__).with_name("serve_ui.html")).read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: bytes, ctype: str = "application/json") -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, obj: Any) -> None:
            self._send(code, json.dumps(obj, default=str).encode())

        def do_GET(self) -> None:
            url = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(url.query).items()}
            try:
                if url.path == "/":
                    self._send(200, page, "text/html; charset=utf-8")
                elif url.path == "/api/datasets":
                    self._json(200, {"solution": str(lab.solution_path),
                                     "datasets": [{"name": k, "n": len(v)} for k, v in lab.data.items()]})
                elif url.path == "/api/world":
                    key, idx = q["data"], int(q["i"])
                    if key not in lab.data or not 0 <= idx < len(lab.data[key]):
                        self._json(404, {"error": "unknown dataset or index"})
                        return
                    self._json(200, lab.world(key, idx))
                elif url.path == "/api/all":
                    if q.get("data") not in lab.data:
                        self._json(404, {"error": "unknown dataset"})
                        return
                    self._json(200, lab.all(q["data"]))
                else:
                    self._json(404, {"error": "not found"})
            except Exception as exc:  # noqa: BLE001 - surface solution errors in the UI
                self._json(500, {"error": f"{type(exc).__name__}: {exc}"})

        def do_POST(self) -> None:
            if urlparse(self.path).path != "/api/upload":
                self._json(404, {"error": "not found"})
                return
            size = int(self.headers.get("Content-Length", 0))
            if size > MAX_UPLOAD:
                self._json(413, {"error": "file too large"})
                return
            try:
                name = self.headers.get("X-Filename", "upload.json")
                key = lab.add_upload(name, json.loads(self.rfile.read(size)))
                self._json(200, {"name": key, "n": len(lab.data[key])})
            except (ValueError, json.JSONDecodeError) as exc:
                self._json(400, {"error": str(exc)})

        def log_message(self, fmt: str, *args: Any) -> None:
            sys.stderr.write(f"[serve] {fmt % args}\n")

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--solution", default=str(ROOT / "solution.py"))
    a = ap.parse_args()
    lab = Lab(Path(a.solution).resolve())
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(lab))
    print(f"Testing {lab.solution_path}\nOpen http://127.0.0.1:{a.port}/  (Ctrl+C to stop)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
