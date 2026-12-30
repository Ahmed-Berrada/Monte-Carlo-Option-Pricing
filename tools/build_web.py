"""Compiles the C++ core to WebAssembly for the live demo.

    python tools/build_web.py          # writes mcpricer/webui/engine/engine.{js,wasm}

Needs Emscripten: em++ on PATH, or $EMSDK pointing at an activated emsdk. The output is not committed: the Pages
workflow builds it. No threads and no special headers, so it runs on any static host.
"""

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from mcpricer.engine.compile import WEB_ENTRIES, source

OUT = Path(__file__).resolve().parent.parent / "mcpricer" / "webui" / "engine"
EXPORTS = "_web_start,_web_advance,_web_result,_web_paths"


def compiler() -> str:
    found = shutil.which("em++")
    if not found and os.environ.get("EMSDK"):
        found = shutil.which("em++", path=str(Path(os.environ["EMSDK"]) / "upstream" / "emscripten"))
    if not found:
        sys.exit("em++ not found: install Emscripten (https://emscripten.org) and activate it, or set EMSDK")
    return found


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as folder:
        code = Path(folder) / "engine.cpp"
        code.write_text(source(*WEB_ENTRIES), encoding="utf-8")
        subprocess.run(
            [compiler(), str(code), "-O3", "-std=c++17", "-fno-exceptions", "-fno-rtti", "--no-entry",
             "-sMODULARIZE=1", "-sEXPORT_ES6=1", "-sENVIRONMENT=worker,node", "-sFILESYSTEM=0",
             "-sALLOW_MEMORY_GROWTH=1", "-sMAXIMUM_MEMORY=1GB", f"-sEXPORTED_FUNCTIONS={EXPORTS}",
             "-sEXPORTED_RUNTIME_METHODS=ccall", "-o", str(OUT / "engine.js")],
            check=True,
        )  # fmt: skip
    for file in sorted(OUT.iterdir()):
        print(f"{file.name}: {file.stat().st_size / 1024:.0f} KB")
