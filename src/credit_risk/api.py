"""Scoring API. Start with `uvicorn credit_risk.api:app`; interactive docs are at /docs."""

from __future__ import annotations

import json
import logging
import uuid
from functools import lru_cache
from importlib.resources import files
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, ConfigDict, Field, create_model, model_validator

from credit_risk.model import FEATURES, RiskModel

logger = logging.getLogger("uvicorn.error")
MIN_RATIOS = 32  # about half of the 63: with fewer, the score would mostly reflect missing data


class ApplicantBase(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)  # a misspelt ratio is an error, not ignored

    @model_validator(mode="after")
    def enough_ratios(self):
        given = sum(value is not None for value in self.model_dump().values())
        if given < MIN_RATIOS:
            raise ValueError(f"only {given} of {len(FEATURES)} ratios given; at least {MIN_RATIOS} are needed")
        return self


Applicant = create_model(
    "Applicant",
    __base__=ApplicantBase,
    **{name: (float | None, Field(default=None, description=text)) for name, text in FEATURES.items()},
)


class Reason(BaseModel):
    feature: str
    description: str
    value: float | None
    contribution: float = Field(description="How much this ratio raised the risk score, in log-odds")


class Decision(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    request_id: str
    probability: float = Field(description="Calibrated probability of bankruptcy within 3 years")
    decision: Literal["approve", "decline"]
    threshold: float
    reasons: list[Reason] = Field(description="Ratios that raised the risk the most")
    model_version: str


@lru_cache
def get_model() -> RiskModel:
    return RiskModel.load()


app = FastAPI(title="Corporate Credit Risk API", version="1.0.0")


@app.get("/", include_in_schema=False)
def demo() -> HTMLResponse:
    return HTMLResponse(files("credit_risk").joinpath("demo.html").read_text(encoding="utf-8"))


@app.get("/examples/{name}")
def example(name: Literal["risky", "healthy"]) -> dict[str, float | None]:
    """A real, anonymous company from the public dataset, ready to send to /score."""
    return json.loads(Path(f"examples/{name}_company.json").read_text())


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "model_version": get_model().metadata["version"]}


@app.post("/score")
def score(applicant: Applicant) -> Decision:
    model = get_model()
    row = pd.DataFrame([applicant.model_dump()], dtype=float)
    probability = float(model.predict_proba(row)[0])
    result = Decision(
        request_id=str(uuid.uuid4()),
        probability=probability,
        decision="decline" if probability >= model.threshold else "approve",
        threshold=model.threshold,
        reasons=model.reasons(row)[0],
        model_version=model.metadata["version"],
    )
    # The applicant's financials are deliberately not logged.
    logger.info("scored id=%s model=%s probability=%.4f decision=%s missing=%d", result.request_id,
                result.model_version, probability, result.decision, int(row.isna().sum().sum()))
    return result
