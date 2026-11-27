"""What the interface remembers between runs, in `~/.geminga/ui/settings.json`.

Everything here can also be given on the command line; the command line wins for that run and
is not written back unless the page saves settings. `GEMINGA_UI_HOME` moves the directory.
"""
from __future__ import annotations

import json
import os
import socket
from dataclasses import asdict, dataclass, field, fields
from typing import Optional

__all__ = ["Settings", "ui_home", "physical_memory", "default_ram"]


def ui_home() -> str:
    return os.path.abspath(os.path.expanduser(os.environ.get("GEMINGA_UI_HOME", "~/.geminga/ui")))


def physical_memory() -> Optional[int]:
    """Bytes of RAM in this machine, or None when the platform will not say."""
    try:
        return int(os.sysconf("SC_PAGE_SIZE")) * int(os.sysconf("SC_PHYS_PAGES"))
    except (ValueError, OSError, AttributeError):
        pass
    try:                                                       # Windows
        import ctypes

        class _MS(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        st = _MS()
        st.dwLength = ctypes.sizeof(_MS)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):   # type: ignore[attr-defined]
            return int(st.ullTotalPhys)
    except Exception:
        pass
    return None


def default_ram() -> str:
    """A quarter of the machine, at most 4 GB, at least 512 MB — a budget that leaves the rest of
    the laptop usable. The analyst raises it on purpose, not by accident."""
    total = physical_memory()
    if not total:
        return "2GB"
    mb = max(512, min(4096, total // 4 // (1 << 20)))
    mb = int(mb // 256 * 256) or 512
    return f"{mb // 1024}GB" if mb % 1024 == 0 else f"{mb}MB"


@dataclass
class Settings:
    ram: str = field(default_factory=default_ram)
    vram: str = "0"
    spill: str = "0"
    timeout_s: float = 10.0               # how long a read waits for budget before it says so
    point_cap: int = 600_000              # points the map may hold on the page at once
    policy: str = "balanced"              # the explorer's margin policy
    transport: str = "auto"               # raw | bitpack | auto (bitpack when not on localhost)
    renderer: str = "auto"                # webgpu | webgl2 | auto
    theme: str = "auto"                   # light | dark | auto
    colormap: str = "ink"                 # ink | magma | viridis | gray
    journal: Optional[str] = None         # None: the library's active journal
    journal_enabled: bool = True
    catalog: str = "~/.geminga/catalog.jsonl"
    library: str = "~/.geminga/library.jsonl"
    selections: str = "~/.geminga/selections.jsonl"
    roots: list = field(default_factory=lambda: [os.path.expanduser("~")])
    reserve_url: str = ""
    index_on_start: bool = True           # walk the roots for datasets on the first run
    user: str = field(default_factory=lambda: os.environ.get("USER") or os.environ.get("USERNAME")
                      or socket.gethostname())
    # the Console's model (its key is kept apart, in console/keys.json, or read from key_env)
    console_preset: str = ""              # anthropic | openai | gemini | openrouter | ollama | lmstudio | custom
    console_protocol: str = "openai"      # openai (OpenAI-compatible /chat/completions) | anthropic (/messages)
    console_base_url: str = ""
    console_model: str = ""
    console_key_env: str = ""             # an environment variable holding the key, read first
    console_temperature: float = 0.2
    console_max_steps: int = 6            # rounds of tool calls in one answer
    console_tools: bool = True            # offer GEMINGA's tools to the model
    # many datasets at once
    project: str = ""                     # the project every read is filed under ("" for none)
    auto_park: bool = True                # with no room for a dataset, park the one used longest ago
    auto_trim: bool = True                # before parking: take back what an idle dataset never used
    slice_policy: str = "adaptive"        # adaptive: smaller slices as more are open | half: half the ceiling
    min_slice: str = "64MB"               # the smallest slice a dataset is opened with
    restore_session: bool = True          # remember what was open, and offer it back after a restart
    flight_port: int = 0                  # Arrow Flight for agents: 0 is off (--flight-port turns it on)

    @classmethod
    def path(cls) -> str:
        return os.path.join(ui_home(), "settings.json")

    @classmethod
    def load(cls) -> "Settings":
        s = cls()
        p = cls.path()
        if os.path.exists(p):
            try:
                with open(p, encoding="utf-8") as fh:
                    data = json.load(fh)
                s.update(data)
            except (OSError, ValueError):
                pass
        return s

    def update(self, data: dict) -> list:
        """Apply known keys; returns the names that changed."""
        changed = []
        names = {f.name for f in fields(self)}
        for k, v in (data or {}).items():
            if k in names and getattr(self, k) != v:
                setattr(self, k, v)
                changed.append(k)
        return changed

    def save(self) -> str:
        p = self.path()
        os.makedirs(os.path.dirname(p), exist_ok=True)
        tmp = p + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(asdict(self), fh, indent=2)
        os.replace(tmp, p)
        return p

    def to_dict(self) -> dict:
        return asdict(self)
