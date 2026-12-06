"""Start the persistent HTML Workbench."""

import argparse
from pathlib import Path

from experiment_controller import ExperimentController
from web_app import create_web_server


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Run the Toto2 browser Workbench")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address; use 0.0.0.0 for LAN access")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    database_path = project_root / "experiments" / "toto2.sqlite3"
    controller = ExperimentController(project_root, database_path)
    controller.prepare_experiment()
    server = create_web_server(controller, args.host, args.port)
    print(f"Toto2 HTML Workbench: http://{args.host}:{args.port}/")
    print(f"Persistent database: {database_path}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping Toto2 HTML Workbench")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
