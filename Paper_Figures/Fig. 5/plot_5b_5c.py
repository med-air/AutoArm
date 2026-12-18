"""Regenerate both Figure 5 quantitative panels."""
from pathlib import Path
import subprocess
import sys

if __name__ == "__main__":
    for panel in ("5b", "5c"):
        script = Path(__file__).resolve().parent / panel / "reproduce.py"
        subprocess.run([sys.executable, str(script)], check=True)
