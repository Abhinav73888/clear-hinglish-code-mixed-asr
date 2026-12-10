# Entry point for Docker / Hugging Face Spaces / `python app.py`. Works without `pip install` of the package.
# Starts the web app (clear_asr/server.py). The older Gradio demo is `python -m clear_asr.app`.
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from clear_asr.server import main  # noqa: E402

if __name__ == "__main__":
    main()
