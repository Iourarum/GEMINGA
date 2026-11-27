"""GEMINGA UI — a local web interface over the GEMINGA library.

    pip install geminga-ui          # beside geminga >= 0.18
    geminga-ui                      # prints a link; open it

Everything the interface does goes through the library — the workspace budget, the bin pyramid,
the journal, the selection book, the catalog — so a frame on screen costs what `cost()` said it
would, and every piece you look at is in the same journal your notebooks write to. The page
draws with WebGPU, compiling the library's own WGSL (the Stage's point pipeline and the bitpack
decoder), and falls back to WebGL2.

From Python::

    import geminga_ui
    srv = geminga_ui.serve(open_browser=False, block=False)
    print(srv.login_url)
"""
from __future__ import annotations

__version__ = "0.9.0"
__all__ = ["serve", "Session", "__version__"]


def __getattr__(name):
    if name == "Session":
        from .session import Session
        return Session
    raise AttributeError(name)


def serve(host: str = "127.0.0.1", port: int = 8765, *, roots=None, ram: str = None,
          token: str = None, open_browser: bool = True, block: bool = True, quiet: bool = True,
          journal: str = None, allow_hosts=()):
    """Start the interface. With `block=False` the server runs on a thread and is returned
    (call `.shutdown()` and `.session.shutdown()` to stop it)."""
    import threading
    import webbrowser

    from .server import make_server
    from .session import Session
    from .settings import Settings

    settings = Settings.load()
    if ram:
        settings.ram = ram
    session = Session(settings, roots=roots, journal=journal)
    srv = make_server(session, host, port, token=token, allow_hosts=allow_hosts, quiet=quiet)
    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(srv.login_url)).start()
    if not block:
        t = threading.Thread(target=srv.serve_forever, name="geminga-ui-http", daemon=True)
        t.start()
        return srv
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        session.shutdown()
    return srv
