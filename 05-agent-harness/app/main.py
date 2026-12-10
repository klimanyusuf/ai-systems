from pathlib import Path
from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel, Field

from aisys_core import SkillRegistry, Tracer, build_router

from .agent import Agent
from .planner import offline_model
from .tools import ToolRegistry, build_tools

tracer = Tracer()
tools = ToolRegistry(build_tools())
agent = Agent(tools, build_router(offline_model), tracer)
skills = SkillRegistry(Path(__file__).resolve().parent.parent / "skills")

app = FastAPI(title="Tool-using agent harness", version="0.1.0")


class RunIn(BaseModel):
    task: str = Field(min_length=3, max_length=1000)
    profile: Literal["readonly", "admin"] = "readonly"
    max_steps: int = Field(default=4, ge=1, le=8)


@app.post("/agent/run")
def run(body: RunIn) -> dict:
    return agent.run(body.task, body.profile, body.max_steps)


@app.get("/tools")
def list_tools() -> list[dict]:
    return [{"name": t.name, "description": t.description, "side_effect": t.side_effect,
             "params": {k: v.__name__ for k, v in t.params.items()}} for t in tools.tools.values()]


@app.get("/skills")
def list_skills() -> list[dict]:
    return [{"name": n, "description": skills.get(n).description} for n in skills.names()]


@app.get("/traces/recent")
def recent_traces() -> list[dict]:
    return tracer.spans[-50:]
