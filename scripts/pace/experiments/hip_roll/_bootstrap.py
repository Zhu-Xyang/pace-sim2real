"""Make scripts/pace importable when running an archived script by file path."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
