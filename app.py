# Entry point for Hugging Face Spaces / `python app.py`. Works without `pip install` of the package.
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from clear_asr.app import main  # noqa: E402

if __name__ == "__main__":
    main()
