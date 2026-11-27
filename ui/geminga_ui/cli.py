"""`geminga-ui` — start the interface and print the link that signs a browser in."""
from __future__ import annotations

import argparse
import os
import sys
import threading
import webbrowser


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="geminga-ui",
        description="A local web interface over GEMINGA: open datasets under a memory budget, "
                    "explore Stereo-seq maps, search the journal, review what you flagged.")
    ap.add_argument("--host", default=os.environ.get("GEMINGA_UI_HOST", "127.0.0.1"),
                    help="address to bind (default 127.0.0.1; 0.0.0.0 serves the network — the "
                         "link's token is then the lock)")
    ap.add_argument("--port", type=int, default=int(os.environ.get("GEMINGA_UI_PORT", "8765")),
                    help="port (default 8765; 0 picks a free one)")
    ap.add_argument("--root", action="append", default=[], metavar="FOLDER",
                    help="a folder the interface may read and write under (repeatable; your home "
                         "folder is the default)")
    ap.add_argument("--ram", help="the workspace RAM ceiling for this run, e.g. 8GB")
    ap.add_argument("--journal", help="journal file to record into (default: GEMINGA_JOURNAL or "
                                      "~/.geminga/journal.jsonl)")
    ap.add_argument("--token", default=os.environ.get("GEMINGA_UI_TOKEN"),
                    help="use this token instead of a random one (for scripts)")
    ap.add_argument("--allow-host", action="append", default=[], metavar="NAME",
                    help="another Host name to answer to (a reverse proxy's name)")
    ap.add_argument("--no-browser", action="store_true", help="do not open a browser")
    ap.add_argument("--no-index", action="store_true",
                    help="do not walk the folders for datasets on the first run (Datasets can "
                         "still index them on request)")
    ap.add_argument("--flight-port", type=int, default=None, metavar="PORT",
                    help="also serve GEMINGA's tools and tables over Apache Arrow Flight on this port "
                         "(8815 is customary; same address and token as the page)")
    ap.add_argument("--mcp", action="store_true",
                    help="speak the Model Context Protocol on standard input and output, for agent apps "
                         "(Claude Desktop, Cursor …), instead of serving the page")
    ap.add_argument("--connect", default=os.environ.get("GEMINGA_UI_URL"), metavar="URL",
                    help="with --mcp: call the interface already running at URL (with its --token), so what an "
                         "agent keeps shows in the page at once")
    ap.add_argument("--check-model", action="store_true",
                    help="talk to the model the Console is set to — list, stream, tool call, tool result — "
                         "report each, and exit")
    ap.add_argument("--verbose", action="store_true", help="log every request")
    ap.add_argument("--version", action="store_true", help="print versions and exit")
    return ap


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    from . import __version__
    if a.version:
        import geminga as g
        print(f"geminga-ui {__version__} (geminga {g.__version__})")
        return 0
    from .server import make_server
    from .session import Session
    from .settings import Settings

    if a.check_model:
        from .console import check_model
        return check_model(Settings.load())
    if a.mcp:                                              # standard output belongs to the protocol from here on
        from .mcp import main as mcp_main
        settings = Settings.load()
        return mcp_main(connect=a.connect, token=a.token, settings=settings,
                        roots=[os.path.abspath(os.path.expanduser(r)) for r in a.root])

    for r in a.root:
        if not os.path.isdir(os.path.expanduser(r)):
            print(f"geminga-ui: --root {r}: not a folder", file=sys.stderr)
            return 2
    settings = Settings.load()
    if a.ram:
        import geminga as g
        try:
            g.parse_size(a.ram)
        except Exception:
            print(f"geminga-ui: --ram {a.ram}: not a size (try 8GB)", file=sys.stderr)
            return 2
        settings.ram = a.ram
    if a.no_index:
        settings.index_on_start = False
    session = Session(settings, roots=[os.path.abspath(os.path.expanduser(r)) for r in a.root],
                      journal=a.journal)
    try:
        srv = make_server(session, a.host, a.port, token=a.token, allow_hosts=a.allow_host,
                          quiet=not a.verbose)
    except OSError as e:
        session.shutdown()
        print(f"geminga-ui: cannot listen on {a.host}:{a.port}: {e.strerror or e}. Try --port 0.",
              file=sys.stderr)
        return 1
    flight_port = a.flight_port if a.flight_port is not None else int(os.environ.get("GEMINGA_UI_FLIGHT_PORT")
                                                                       or settings.flight_port or 0)
    flight = None
    if flight_port:
        from .flight import available, serve_flight
        if not available():
            print("geminga-ui: this pyarrow has no Arrow Flight; --flight-port is ignored", file=sys.stderr)
        else:
            try:
                flight = serve_flight(session, a.host, flight_port, token=srv.token)
                session.flight = flight
            except Exception as e:
                print(f"geminga-ui: Arrow Flight cannot listen on {a.host}:{flight_port}: {e}", file=sys.stderr)
    snap = session.budget_snapshot()
    import geminga as g
    print(f"GEMINGA {g.__version__} · UI {__version__}")
    print(f"  RAM ceiling {g.human(snap['tiers']['ram']['capacity'])}; folders: "
          f"{', '.join(session.roots.roots)}")
    print(f"  journal: {session.journal_path()}")
    print(f"\n  Open:  {srv.login_url}\n")
    print(f"  Agents: {srv.url}api/tools  ·  {srv.url}api/openapi.json"
          + (f"  ·  Arrow Flight {flight.location_uri}" if flight else "")
          + "  (Bearer token as in the link)\n")
    if a.host not in ("127.0.0.1", "localhost", "::1"):
        print("  Bound beyond this machine: the link above is the key. Share it like a password, "
              "or use an SSH tunnel.\n")
    sys.stdout.flush()
    if not a.no_browser:
        threading.Timer(0.5, lambda: webbrowser.open(srv.login_url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\ngeminga-ui: stopping")
    finally:
        srv.server_close()
        if flight is not None:
            try:
                flight.shutdown()
            except Exception:
                pass
        session.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
