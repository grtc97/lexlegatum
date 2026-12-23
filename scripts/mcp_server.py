"""Start the MCP server, so other AI agents can call the legal checks. An MCP client starts this file; no API key is needed.

python scripts/mcp_server.py
"""
import io
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend import config  # noqa: E402
from backend.corpus import CorpusError, load_corpus  # noqa: E402
from backend.mcp_server import McpServer  # noqa: E402

logger = logging.getLogger("mcp_server")


def main() -> int:
    """Serve until the client closes the input."""
    source = io.TextIOWrapper(sys.stdin.buffer, encoding="utf-8", errors="replace")
    target = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", newline="\n")
    sys.stdout = sys.stderr  # only protocol messages may reach the client
    config.setup_logging()  # to stderr and logs/, never to stdout
    try:
        McpServer(load_corpus()).serve(source, target)
    except CorpusError:
        logger.error("The legal sources could not be loaded")
        return 1
    except (BrokenPipeError, KeyboardInterrupt):  # the client went away
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
