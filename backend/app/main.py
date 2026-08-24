from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

from .agents import agent_status, get_agent
from .layers import l1_ingestion
from .pipeline import run_pipeline
from . import store

app = FastAPI(title="Project Athena", version="0.1.0",
              description="6-layer behavioral analytics pipeline")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

DASHBOARD_DIR = Path(__file__).resolve().parents[2] / "dashboard"


@app.get("/")
def index():
    return FileResponse(DASHBOARD_DIR / "index.html")


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "service": "project-athena",
        "agents": agent_status(),
    }


@app.post("/api/upload")
async def upload(file: UploadFile = File(...)):
    content = await file.read()
    if not content:
        raise HTTPException(400, "empty file")
    try:
        return l1_ingestion.ingest(file.filename or "upload", file.filename, content)
    except Exception as exc:
        raise HTTPException(400, str(exc)) from exc


@app.get("/api/datasets")
def datasets():
    return store.list_datasets()


@app.get("/api/datasets/{ds_id}")
def dataset_detail(ds_id: str):
    try:
        record = store.get_dataset(ds_id)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    df = record["df"]
    preview = df.head(10).to_dict(orient="records")
    from .utils import to_jsonable
    return {**store.public_view(record), "preview": to_jsonable(preview)}


@app.delete("/api/datasets/{ds_id}")
def dataset_delete(ds_id: str):
    try:
        store.delete_dataset(ds_id)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    return {"deleted": ds_id}


class PipelineOptions(BaseModel):
    target: str | None = None
    predictors: list[str] | None = None
    group_col: str | None = None
    value_col: str | None = None
    k: int | None = None
    successes_a: int | None = None
    n_a: int | None = None
    successes_b: int | None = None
    n_b: int | None = None
    labels: list[str] | None = None
    review: bool = False


@app.post("/api/datasets/{ds_id}/pipeline")
def pipeline(ds_id: str, options: PipelineOptions | None = None):
    try:
        opts = options.model_dump(exclude_none=True) if options else {}
        return run_pipeline(ds_id, opts)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(500, f"pipeline failed: {exc}") from exc


class AskBody(BaseModel):
    prompt: str
    system: str | None = None
    dataset_id: str | None = None


@app.post("/api/agent/{role}")
def ask_agent(role: str, body: AskBody):
    try:
        agent = get_agent(role)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    system = body.system or "You are Project Athena's assistant."
    prompt = body.prompt
    if body.dataset_id:
        try:
            record = store.get_dataset(body.dataset_id)
        except KeyError as exc:
            raise HTTPException(404, f"dataset not found: {body.dataset_id}") from exc
        from .dataset_context import dataset_summary
        context = dataset_summary(record["df"])
        system += (
            " You are analyzing the user's uploaded behavioral dataset. "
            "Ground every claim in the provided context. If the context is "
            "insufficient for a question, say so plainly."
        )
        prompt = (
            f"DATASET: {record['name']}\n"
            f"SUMMARY:\n{context}\n\nQUESTION: {prompt}"
        )
    try:
        answer = agent.complete(system, prompt)
        return {"role": role, "agent": agent.display_name, "live": agent.available(),
                "answer": answer}
    except Exception as exc:
        raise HTTPException(502, str(exc)) from exc
