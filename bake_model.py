"""Pre-download + cache the IndicXlit gu+hi weights into the image at BUILD time
so the running container needs no network on first request. Mirrors the engine
init in app/main.py. Kept as a real file (not an inline `python -c`) so the
Dockerfile has no fragile multi-line RUN for a build pre-processor to mis-parse."""

import os

os.makedirs(os.environ["XLIT_HOME"], exist_ok=True)

from ai4bharat.transliteration import XlitEngine

XlitEngine(["gu", "hi"], beam_width=10, src_script_type="en")
print("IndicXlit gu+hi model cached at", os.environ["XLIT_HOME"])
