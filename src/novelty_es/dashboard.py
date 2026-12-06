"""Read-only localhost dashboard with an explicit asset/API allowlist.

HTTP primitives: https://docs.python.org/3.12/library/http.server.html .
No arbitrary file serving, command execution, credentials, or remote mutation API.
"""

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit


def read_json(path: Path, fallback):
    """Read files replaced atomically by this project; malformed files still raise."""
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else fallback


def _build_narrative(summary: dict) -> dict:
    """Generate narrative strings for live and static dashboard views from one source of truth."""
    if not summary or not summary.get("methods"):
        return {}
    from .reporting import NEURIPS_REVIEW_URL, dynamics_description, replay_description, template_description

    return {
        "dynamics": dynamics_description(summary),
        "templates": template_description(summary),
        "replay": replay_description(),
        "review": NEURIPS_REVIEW_URL,
    }


def _dashboard_html_path() -> Path:
    """Locate web/index.html relative to the package root, with a CWD fallback."""
    candidate = Path(__file__).resolve().parents[2] / "web" / "index.html"
    return candidate if candidate.is_file() else Path("web/index.html")


def dashboard_state(directory: Path) -> dict:
    """Expose compact experiment state and curves, not large logs/checkpoints or .env."""
    experiment = read_json(directory / "experiment.json", {"phase": "not_started"})
    evaluation_progress = {}
    config, manifest = experiment.get("config", {}), experiment.get("dataset_manifest", {})
    expected = {name: row["count"] for name, row in manifest.get("splits", {}).items()}
    expected["probes"] = config.get("probe_count")
    expected["sampled"] = config.get("sampled_problem_count", 0) * config.get("samples_per_problem", 0)
    conditions = ["original", "main", "reward_only"]
    if "continuation" in experiment:
        conditions.extend(["parent_main", "parent_reward_only"])
    for condition in conditions:
        evaluation = read_json(directory / condition / "evaluation.json", {})
        evaluation_progress[condition] = {
            name: {
                "completed": len(rows),
                "expected": expected.get(name),
                "accuracy": sum(row["correct"] for row in rows) / len(rows) if rows else None,
                "validity": sum(row["valid"] for row in rows) / len(rows) if rows else None,
            }
            for name, rows in evaluation.get("sets", {}).items()
        }
    summary = read_json(directory / "summary.json", {})
    return {
        "experiment": experiment,
        "summary": summary,
        "narrative": _build_narrative(summary),
        "evaluation_progress": evaluation_progress,
        "progress": {name: read_json(directory / name / "progress.json", {}) for name in ("main", "reward_only")},
        "curves": {name: read_json(directory / name / "metrics.json", []) for name in ("main", "reward_only")},
    }


def serve(directory: Path, port: int, audit: dict | None = None) -> None:
    """Bind only localhost; static Pages output uses the same presentation template."""
    completed_summary = None
    if audit:
        from .reporting import summarize

        completed_summary = summarize(directory, include_historical_assertions=False)
        completed_summary["scientific_audit"] = audit

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            route = urlsplit(self.path).path
            if route == "/api/status":
                state = dashboard_state(directory)
                if completed_summary is not None:
                    state["summary"] = completed_summary
                    state["narrative"] = _build_narrative(completed_summary)
                body = json.dumps(state, allow_nan=False).encode()
                content_type = "application/json; charset=utf-8"
            elif route in ("/", "/index.html"):
                body = _dashboard_html_path().read_bytes()
                content_type = "text/html; charset=utf-8"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    print(f"Live metrics: http://127.0.0.1:{port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
