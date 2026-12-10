# 05 · Tool-using agent harness (permissions, guards, budgets, traces, evals)

A bounded agent loop. It plans with the model, validates every action against typed tool schemas, enforces per-profile permissions, quarantines instruction-like text in tool output, and records a trace for each step.

- **Budgets**: `max_steps` (1 to 8) stops runaway loops.
- **Permissions**: `readonly` cannot call side-effecting tools. Denials are observations, so the agent reports them.
- **Injection guard**: tool output containing "ignore previous instructions" or similar is replaced before the model sees it. The hit is counted.
- **Validated actions**: wrong or missing args become observations, not crashes.
- **Planner fallback**: unparseable model output falls back to deterministic rules.
- **Tracing**: spans for `agent.run`, `plan` and `tool`, served at `/traces/recent`.
- **Skills**: `skills/*/SKILL.md` describe each tool's contract and are listed at `/skills`.
- **Evals**: `python -m evals.run`, 10 scenario tasks covering tool use, math, policy lookup, permissions and injection. Gate: 90%.

## Run

```powershell
pip install -e ../packages/aisys_core -r requirements.txt
uvicorn app.main:app --reload --port 8005
python -m evals.run
pytest -q
```

Set `ANTHROPIC_API_KEY` to plan with the model. Without it, the rules planner runs.

## API

| Method | Path | Purpose |
|---|---|---|
| POST | `/agent/run` | `{task, profile: readonly|admin, max_steps}` → `{answer, stopped, steps, quarantined, blocked, planner_fallbacks}` |
| GET | `/tools` | Tool names, params, side-effect flag |
| GET | `/skills` | Loaded skills |
| GET | `/traces/recent` | Recent spans |
