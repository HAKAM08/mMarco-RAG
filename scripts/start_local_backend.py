"""Run the DocuMind backend with an explicit loopback-only local profile."""
import argparse
import os
from pathlib import Path

import uvicorn


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--frontend-port", type=int, default=5173)
    parser.add_argument("--data-directory", type=Path)
    args = parser.parse_args()
    if not all(1 <= port <= 65535 for port in (args.port, args.frontend_port)):
        parser.error("ports must be between 1 and 65535")
    if args.data_directory is not None:
        os.environ["AGENT_LOCAL_DATA_DIR"] = str(args.data_directory.resolve())
    os.chdir(Path(__file__).resolve().parents[1])
    os.environ.update(AGENT_BACKEND="local", AGENT_AUTH_LOCAL_HTTP="1",
                      AGENT_PUBLIC_ORIGIN=f"http://localhost:{args.frontend_port}")
    uvicorn.run("src.document_agent.api_indra:app", host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
