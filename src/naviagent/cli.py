"""CLI entrypoint for NaviAgent."""

from __future__ import annotations

import argparse
from rich.console import Console

from naviagent.agent import BrowserAgent
from naviagent.config import Settings
from naviagent.eval.compare_browser_use import run_comparison
from naviagent.eval.runner import run_evaluation, start_practice_server
from naviagent.web import serve_studio


def main() -> None:
    parser = argparse.ArgumentParser(prog="naviagent", description="LLM-powered Playwright browser agent.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_p = subparsers.add_parser("run", help="Run a single plain-English browser task.")
    run_p.add_argument("instruction", help="Plain-English instruction for the agent.")
    run_p.add_argument("--url", default=None, help="Starting URL.")
    run_p.add_argument("--serve-practice", action="store_true", help="Serve the local practice site automatically.")
    run_p.add_argument("--headed", action="store_true", help="Run browser with a visible window.")

    eval_p = subparsers.add_parser("eval", help="Run the 20-task evaluation suite.")
    eval_p.add_argument("--limit", type=int, default=None, help="Run only the first N tasks.")
    eval_p.add_argument("--headed", action="store_true", help="Run browser with a visible window.")
    eval_p.add_argument("--public", action="store_true", help="Run the read-only public-web benchmark tasks.")

    cmp_p = subparsers.add_parser("compare", help="Compare NaviAgent against browser-use.")
    cmp_p.add_argument("--limit", type=int, default=None, help="Run only the first N tasks.")

    srv_p = subparsers.add_parser("serve-practice", help="Serve the local practice site for manual inspection.")
    srv_p.add_argument("--port", type=int, default=8765, help="Port to bind.")

    ui_p = subparsers.add_parser("ui", help="Launch NaviAgent Studio web dashboard.")
    ui_p.add_argument("--port", type=int, default=8501, help="Port to bind.")

    args = parser.parse_args()
    console = Console()
    settings = Settings()

    if args.command == "serve-practice":
        server, port = start_practice_server(settings.practice_site_dir, port=args.port)
        console.print(f"[green]Serving practice site at http://127.0.0.1:{port}/index.html (Ctrl+C to stop)[/green]")
        try:
            import time
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            server.shutdown()
            server.server_close()
        return

    if args.command == "run":
        if args.headed:
            settings.headless = False
        server = None
        start_url = args.url
        if args.serve_practice:
            server, port = start_practice_server(settings.practice_site_dir)
            if not start_url:
                start_url = f"http://127.0.0.1:{port}/index.html"
        try:
            agent = BrowserAgent(settings=settings)
            log = agent.run(task=args.instruction, start_url=start_url)
            console.print(f"\n[bold]Success:[/bold] {log.success} | [bold]Steps:[/bold] {log.steps_taken} | [bold]Time:[/bold] {log.duration_sec}s")
            console.print(f"[bold]Answer:[/bold]\n{log.answer}")
        finally:
            if server is not None:
                server.shutdown()
                server.server_close()
        return

    if args.command == "eval":
        if args.headed:
            settings.headless = False
        run_evaluation(settings=settings, limit=args.limit, public_only=args.public)
        return

    if args.command == "compare":
        run_comparison(settings=settings, limit=args.limit)
        return

    if args.command == "ui":
        serve_studio(port=args.port)
        return


if __name__ == "__main__":
    main()
