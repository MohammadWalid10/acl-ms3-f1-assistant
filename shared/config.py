"""config.py - reads the settings in config.txt (Neo4j connection and the Groq API key).

config.txt sits in the repo root, is written by hand by each member and is never committed
(.gitignore). Its format is KEY=VALUE, one per line, as in config.example.txt. An environment
variable with the same name wins over the file. Nothing here ever prints a value.
"""
import os

# The repo root is the folder above shared/.
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_PATH = os.path.join(REPO_ROOT, "config.txt")

# The settings the app uses; only these can be overridden by environment variables.
KEYS = ["NEO4J_URI", "NEO4J_USERNAME", "NEO4J_PASSWORD", "NEO4J_DATABASE", "GROQ_API_KEY"]

# The value config.example.txt ships with: it is not a real key.
GROQ_KEY_PLACEHOLDER = "your_groq_api_key"


def read_config_file(path):
    """Read KEY=VALUE lines into a dict (same rules as Milestone 2's read_config)."""
    config = {}
    with open(path, encoding="utf-8-sig") as f:  # utf-8-sig drops a byte-order mark
        for line in f:
            line = line.strip()
            if line == "" or line.startswith("#") or "=" not in line:
                continue  # blank line, comment, or a line that is not a setting
            key, value = line.split("=", 1)  # split at the first '=' only: passwords may contain '='
            config[key.strip().upper()] = value.strip()
    return config


def load_config(path=CONFIG_PATH):
    """The settings from config.txt (if it exists), then any environment variable in KEYS on top."""
    config = read_config_file(path) if os.path.exists(path) else {}
    for key in KEYS:
        value = os.environ.get(key, "").strip()
        if value != "":
            config[key] = value
    return config


def has_groq_key(config):
    """True when a real Groq key is configured (not missing, not the example placeholder)."""
    key = config.get("GROQ_API_KEY", "")
    return key != "" and key != GROQ_KEY_PLACEHOLDER
