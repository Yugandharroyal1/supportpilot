"""Ask SupportPilot one question from the terminal.

Usage: python3 -m supportpilot.ask "My dishwasher shows E4" [--no-llm]
"""
import json
import sys
from pathlib import Path

from supportpilot.agent import SupportAgent

if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not args:
        print('Usage: python3 -m supportpilot.ask "your question"')
        sys.exit(1)
    agent = SupportAgent(Path("data/docs"), mode="hybrid", use_llm="--no-llm" not in sys.argv)
    print(json.dumps(agent.handle({"id": "cli", "question": " ".join(args)}), indent=2))
