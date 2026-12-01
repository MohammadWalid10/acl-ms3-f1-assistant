"""guard.py - a safety check that Claude Code runs before every file edit and shell command.

It blocks three things:
  1. editing a file that holds secrets (config.txt, .env, .streamlit/secrets.toml);
  2. editing anything inside the frozen Milestone 1 or Milestone 2 folders;
  3. a `git commit` whose changes contain a Groq API key (keys start with "gsk_")
     or that would commit a secrets file.

Claude Code sends the planned tool call as JSON on standard input. To block it, this
script prints a JSON "deny" decision; to allow it, the script prints nothing.
Only the Python standard library is used, so any Python 3 can run it.
"""
import json
import os
import re
import subprocess
import sys

SECRET_FILE_NAMES = {"config.txt", ".env"}
FROZEN_FOLDER_NAMES = {"ms1", "ms2", "acl-ms1-f1-podium-prediction", "acl-ms2-f1-knowledge-graph"}
GROQ_KEY = re.compile(r"gsk_[A-Za-z0-9]{20,}")
EDIT_TOOLS = {"Edit", "Write", "MultiEdit", "NotebookEdit"}
SHELL_TOOLS = {"Bash", "PowerShell"}  # Claude Code on Windows has both shells


def deny(reason):
    """Tell Claude Code to block the tool call, with the reason shown to Claude."""
    print(json.dumps({
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "deny",
            "permissionDecisionReason": reason,
        }
    }))
    sys.exit(0)


def path_parts(path):
    """Split a path into lower-case folder and file names, whatever the slash style."""
    return [p for p in path.replace("\\", "/").lower().split("/") if p]


def check_edit(tool_input):
    path = tool_input.get("file_path") or tool_input.get("notebook_path") or ""
    parts = path_parts(path)
    if not parts:
        return
    if parts[-1] in SECRET_FILE_NAMES or parts[-2:] == [".streamlit", "secrets.toml"]:
        deny(f"{parts[-1]} holds secrets. Members edit it by hand; Claude never writes it.")
    if any(part in FROZEN_FOLDER_NAMES for part in parts[:-1]):
        deny("Milestone 1 and Milestone 2 are frozen: nothing inside their folders may be changed.")


def git_output(args, folder):
    """Run a read-only git command and return its text output ('' if git fails)."""
    result = subprocess.run(["git"] + args, cwd=folder, capture_output=True, text=True,
                            encoding="utf-8", errors="replace")
    return result.stdout if result.returncode == 0 else ""


def is_secret_name(name):
    return path_parts(name)[-1] in SECRET_FILE_NAMES or name.lower().endswith("secrets.toml")


def untracked_text(folder):
    """The text of files git does not track yet (ignored files excluded), which a `git add` may stage."""
    text = ""
    for name in git_output(["ls-files", "--others", "--exclude-standard"], folder).splitlines():
        path = os.path.join(folder, name)
        if os.path.isfile(path) and os.path.getsize(path) < 1_000_000:
            with open(path, encoding="utf-8", errors="replace") as f:
                text += f.read() + "\n"
    return text


def add_parts(command):
    """Each `git add ...` part of a command (parts are split at &&, ||, ; and new lines)."""
    return [part for part in re.split(r"&&|\|\||;|\n", command) if re.match(r"\s*git\s+add\b", part)]


def check_commit(command, folder):
    if not re.search(r"\bgit\b.*\bcommit\b", command):
        return
    # A `git add` that names a secrets file (e.g. `git add -f config.txt`) is refused outright.
    # Only the `git add` parts are checked, so a commit message may mention these names.
    if any(re.search(r"config\.txt|\.env\b|secrets\.toml", part) for part in add_parts(command)):
        deny("The command adds a file that holds secrets (config.txt, .env or secrets.toml). Never commit it.")
    names = git_output(["diff", "--cached", "--name-only"], folder).splitlines()
    changes = git_output(["diff", "--cached"], folder)
    # The hook runs BEFORE the command, so files that a `git add` or `git commit -a` in the same
    # command will stage are not staged yet: scan changed tracked files and untracked files too.
    if add_parts(command) or re.search(r"\s(-a|-am|--all)\b", command):
        names += git_output(["diff", "--name-only"], folder).splitlines()
        changes += git_output(["diff"], folder) + "\n" + "\n".join("+" + line for line in untracked_text(folder).splitlines())
    for name in names:
        if is_secret_name(name):
            deny(f"The commit would include {name}, which holds secrets. Unstage it with: git restore --staged {name}")
    added_lines = [line for line in changes.splitlines() if line.startswith("+")]
    if any(GROQ_KEY.search(line) for line in added_lines):
        deny("The commit contains what looks like a Groq API key (gsk_...). Remove it before committing.")


def main():
    # Read raw bytes and decode as UTF-8, dropping a byte-order mark if one was added
    # (Windows PowerShell 5.1 adds one when piping text into a program).
    event = json.loads(sys.stdin.buffer.read().decode("utf-8-sig"))
    tool = event.get("tool_name", "")
    tool_input = event.get("tool_input", {}) or {}
    if tool in EDIT_TOOLS:
        check_edit(tool_input)
    elif tool in SHELL_TOOLS:
        # The folder the command runs in (a worktree may differ from the project folder).
        folder = event.get("cwd") or os.environ.get("CLAUDE_PROJECT_DIR") or os.getcwd()
        check_commit(tool_input.get("command", ""), folder)


if __name__ == "__main__":
    main()
