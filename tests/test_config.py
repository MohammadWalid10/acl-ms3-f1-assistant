"""Tests for shared/config.py: reading config.txt written by hand, and environment overrides.

Every test writes its own small config file in a temporary folder; the real config.txt is never read.
"""
from shared.config import KEYS, has_groq_key, load_config, read_config_file


def write(tmp_path, text, encoding="utf-8"):
    path = tmp_path / "config.txt"
    path.write_text(text, encoding=encoding)
    return str(path)


def clear_environment(monkeypatch):
    for key in KEYS:
        monkeypatch.delenv(key, raising=False)


def test_skips_comments_and_blank_lines(tmp_path):
    path = write(tmp_path, "# a comment\n\nNEO4J_URI=neo4j://localhost:7687\n# NEO4J_DATABASE=neo4j\n")
    assert read_config_file(path) == {"NEO4J_URI": "neo4j://localhost:7687"}


def test_value_may_contain_equals(tmp_path):
    path = write(tmp_path, "NEO4J_PASSWORD = a=b \n")
    assert read_config_file(path)["NEO4J_PASSWORD"] == "a=b"


def test_byte_order_mark_is_ignored(tmp_path):
    path = write(tmp_path, "NEO4J_USERNAME=neo4j\n", encoding="utf-8-sig")
    assert read_config_file(path) == {"NEO4J_USERNAME": "neo4j"}


def test_keys_are_upper_cased(tmp_path):
    path = write(tmp_path, "groq_api_key=abc\n")
    assert read_config_file(path) == {"GROQ_API_KEY": "abc"}


def test_environment_overrides_file(tmp_path, monkeypatch):
    clear_environment(monkeypatch)
    path = write(tmp_path, "GROQ_API_KEY=from-file\nNEO4J_URI=neo4j://localhost:7687\n")
    monkeypatch.setenv("GROQ_API_KEY", "from-environment")
    config = load_config(path)
    assert config["GROQ_API_KEY"] == "from-environment"
    assert config["NEO4J_URI"] == "neo4j://localhost:7687"


def test_missing_file_gives_environment_only(tmp_path, monkeypatch):
    clear_environment(monkeypatch)
    monkeypatch.setenv("NEO4J_PASSWORD", "secret")
    assert load_config(str(tmp_path / "no-such-file.txt")) == {"NEO4J_PASSWORD": "secret"}


def test_placeholder_is_not_a_key():
    assert has_groq_key({"GROQ_API_KEY": "your_groq_api_key"}) is False
    assert has_groq_key({}) is False
    assert has_groq_key({"GROQ_API_KEY": "abc123"}) is True
