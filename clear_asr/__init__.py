"""CLEAR: Hindi-English code-switched ASR with Whisper, descriptive prompting and LLM rescoring."""
__version__ = "0.1.0"

from .config import PROMPT_1, SR, ModelConfig  # noqa: F401
from .metrics import CodeMixWER  # noqa: F401
from .pipeline import Segment, Transcriber, Transcript  # noqa: F401
