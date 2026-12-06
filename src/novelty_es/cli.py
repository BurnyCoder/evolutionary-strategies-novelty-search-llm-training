"""Small user-facing phase wrapper; implementation lives in focused modules.

CLI parsing: https://docs.python.org/3.12/library/argparse.html .
Pinned Hub downloads: https://huggingface.co/docs/huggingface_hub/guides/download .
"""

import argparse
import json
import os
from pathlib import Path

from dotenv import load_dotenv


def main() -> None:
    """Dispatch explicit phases; run/recover create their registered clocks."""
    load_dotenv()
    parser = argparse.ArgumentParser(description="Reproducible full-weight novelty ES pilot")
    parser.add_argument("command", choices=["prepare", "download", "run", "recover", "report", "report-all", "verify", "dashboard", "publish"])
    parser.add_argument("--config", type=Path, default=Path("configs/pilot.json"))
    parser.add_argument("--run-dir", type=Path, default=Path(os.environ.get("NOVELTY_RUN_DIR", "artifacts/pilot")))
    parser.add_argument("--pilot-dir", type=Path)
    parser.add_argument("--continuation-dir", type=Path)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--fresh-dir", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--audit-evidence", type=Path, help="Bind a dated scientific reanalysis to both report releases.")
    args = parser.parse_args()
    if args.command in ("verify", "report-all"):
        required = ["pilot_dir", "continuation_dir", "output_root"]
        if args.command == "verify":
            required += ["data_dir", "fresh_dir"]
        if any(getattr(args, name) is None for name in required):
            parser.error("Explicit paths required: " + ", ".join("--" + name.replace("_", "-") for name in required))
        from .verification import separate_output

        separate_output(args.output_root, [args.pilot_dir, args.continuation_dir])
        if args.command == "verify":
            from .verification import verify_all

            verify_all(args.pilot_dir, args.continuation_dir, args.data_dir, args.fresh_dir, args.output_root)
        else:
            import shutil

            from .audit_reporting import EVIDENCE, summary_for, write_review
            from .reporting import report

            args.output_root.mkdir(parents=True, exist_ok=True)
            shutil.copyfile("README.md", args.output_root / "README.md")
            source = args.audit_evidence or EVIDENCE
            evidence = json.loads(source.read_text(encoding="utf-8")) if source.is_file() else None
            if args.audit_evidence and not evidence:
                parser.error("--audit-evidence must identify a readable scientific audit")
            for name, directory in (("pilot", args.pilot_dir), ("continuation", args.continuation_dir)):
                audit = summary_for(evidence, directory, name) if evidence else None
                report(directory, args.output_root, staged=True, audit=audit)
            from .overview import write_overview

            # The README overview, X card, poster and GIFs need both studies' summaries and metric records.
            write_overview(args.output_root, {"pilot": args.pilot_dir, "continuation-seed0-gen100": args.continuation_dir})
            if evidence:
                write_review(source, args.output_root)
            from .neurips_review import write_neurips_review

            if not write_neurips_review(args.output_root):
                print("The 2026-12-05 review needs its dated replay, recomputation and reward records; skipped.")
        return
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if args.command == "prepare":
        from .data import load_data, prepare_data

        if Path("data/manifest.json").exists():
            load_data(Path("data"))
            if Path("data/continuation/manifest.json").exists():
                load_data(Path("data/continuation"))
            print("Registered dataset hashes verified; existing data preserved.")
        else:
            print(json.dumps(prepare_data(Path("data"), config["data_seed"]), indent=2))
    elif args.command == "download":
        from huggingface_hub import snapshot_download

        for prefix in ("model", "embedding"):
            path = snapshot_download(
                config[f"{prefix}_id"],
                revision=config[f"{prefix}_revision"],
                allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "LICENSE*", "NOTICE*"],
            )
            print(f"Pinned {prefix} downloaded to {path}")
    elif args.command in ("run", "recover"):
        from filelock import FileLock

        from .pilot import run_pilot
        from .reporting import report

        args.run_dir.mkdir(parents=True, exist_ok=True)
        with FileLock(str(args.run_dir / "writer.lock"), timeout=0):
            if args.command == "recover":
                from .pilot import _git
                from .restart import initialize_recovery

                if not (args.run_dir / "experiment.json").exists() and _git("status", "--porcelain"):
                    raise RuntimeError("Publish and commit recovery changes before model execution")
                initialize_recovery(config, args.run_dir, _git("rev-parse", "HEAD"))
            run_pilot(config, args.run_dir)
            report(args.run_dir)
    elif args.command == "report":
        from .audit_reporting import applicable_summary
        from .reporting import report

        report(args.run_dir, args.output_root or Path("."), staged=args.output_root is not None,
               audit=applicable_summary(args.run_dir, args.audit_evidence))
    elif args.command == "dashboard":
        from .audit_reporting import applicable_summary
        from .dashboard import serve

        serve(args.run_dir, int(os.environ.get("NOVELTY_DASHBOARD_PORT", "8765")),
              applicable_summary(args.run_dir, args.audit_evidence))
    elif args.command == "publish":
        from .publishing import publish

        publish(args.run_dir)


if __name__ == "__main__":
    main()
