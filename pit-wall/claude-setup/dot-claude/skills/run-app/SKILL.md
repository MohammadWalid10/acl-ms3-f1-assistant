---
name: run-app
description: Start the MS3 Streamlit assistant locally and drive it in a browser with Playwright to see a change working end to end. Use when asked to run, start, open, demo or screenshot the app, or to check a change in the real app rather than only in tests.
---

# Run the MS3 app

The app is `app/streamlit_app.py` (owned by Member 4). Until that file exists, say so and stop.

## 1. Check the prerequisites (never print secrets)
Run these from the repo root, one at a time, and stop at the first failure with a plain explanation:
- The virtual environment exists: `.venv/Scripts/python --version` (Windows) or `.venv/bin/python --version`.
- `config.txt` exists: `test -f config.txt && echo ok`. Never `cat` it, and never print a value from it.
- Neo4j is reachable. This prints only "reachable" or "not reachable":
  `.venv/Scripts/python -c "from shared.config import load_config; import socket, urllib.parse as u; c = load_config(); h = u.urlparse(c['NEO4J_URI']); s = socket.socket(); s.settimeout(2); print('reachable' if s.connect_ex((h.hostname, h.port or 7687)) == 0 else 'not reachable')"`
  If not reachable, ask the user to start the database in Neo4j Desktop.

## 2. Start the app in the background
`.venv/Scripts/python -m streamlit run app/streamlit_app.py --server.headless true --server.port 8501`
Run it with `run_in_background`. Then wait until `curl -s http://localhost:8501/_stcore/health` prints `ok`.

## 3. Drive it with Playwright (the Playwright MCP tools)
1. Navigate to `http://localhost:8501` and take a snapshot.
2. Do what the task needs. For a quick smoke test:
   - ask "Who won the 2019 German Grand Prix?";
   - check that the answer shows two model columns and a retrieval trace (intent, entities, Cypher, parameters, rows);
   - ask "And in 2020?" and check that the entity cache shows the replaced season;
   - ask an out-of-scope question and check there is a refusal and no trace.
3. Take a screenshot as evidence and say where it was saved.

## 4. Stop
Stop the background Streamlit process when done, unless the user wants it left running.
