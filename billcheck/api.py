"""Optional FastAPI service. The Streamlit app does not depend on this module."""

from __future__ import annotations

import time

from fastapi import FastAPI, Header, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from .agents import pending_review, resume_with_decision, run_review
from .logging_config import configure, new_request_id, request_id_var
from .schemas import HumanDecision

app = FastAPI(title="BillCheck", version="1.0.0", description="Educational medical-bill review API.")
log = configure()


class AnalyzeRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Itemized bill as plain text")
    use_llm: bool | None = None
    thread_id: str | None = Field(default=None, max_length=64, pattern=r"^[A-Za-z0-9._-]+$", description="Optional checkpoint thread (Neon memory or HITL)")
    hitl: bool = Field(default=False, description="Pause for human approval of high-priority flags / an escalated letter")


@app.middleware("http")
async def add_request_id(request: Request, call_next):
    rid = new_request_id(request.headers.get("x-request-id"))
    token = request_id_var.set(rid)
    started = time.perf_counter()
    try:
        response = await call_next(request)
    finally:
        request_id_var.reset(token)
    latency = int((time.perf_counter() - started) * 1000)
    response.headers["X-Request-ID"] = rid
    log.info(
        "request",
        extra={"event": "request", "request_id": rid, "method": request.method, "route": request.url.path, "status": response.status_code, "latency_ms": latency},
    )
    return response


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/analyze")
def analyze(body: AnalyzeRequest, x_request_id: str | None = Header(default=None)):
    result = run_review(text=body.text, use_llm=body.use_llm, source="api", thread_id=body.thread_id, hitl=body.hitl)
    return JSONResponse(result)


@app.get("/reviews")
def reviews(limit: int = 20):
    """Recent review history (metadata only; no bill text). Neon when DATABASE_URL is set, else local SQLite."""
    from . import memory, store

    return {"configured": memory.configured(), "backend": store.backend(), "reviews": store.list_reviews(limit)}


@app.get("/reviews/{thread_id}/pending")
def review_pending(thread_id: str):
    """What a paused human-in-the-loop review is waiting on (404 if it is not paused)."""
    pending = pending_review(thread_id)
    if pending is None:
        return JSONResponse({"detail": "not awaiting a human decision"}, status_code=404)
    return {"thread_id": thread_id, "pending_human": pending}


@app.post("/reviews/{thread_id}/decision")
def review_decision(thread_id: str, decision: HumanDecision):
    """Resume a paused review: approve / reject, dismiss false-positive lines, or edit the letter."""
    result = resume_with_decision(thread_id, decision, source="api")
    if result is None:
        return JSONResponse({"detail": "unknown thread"}, status_code=404)
    return JSONResponse(result)


@app.get("/reviews/{review_id}")
def review_detail(review_id: str):
    from . import store

    row = store.get_review(review_id)
    if row is None:
        return JSONResponse({"detail": "not found"}, status_code=404)
    return row


def serve(host: str = "127.0.0.1", port: int = 8000) -> None:
    import uvicorn

    uvicorn.run("billcheck.api:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    serve()
