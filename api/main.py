"""FastAPI entry point for the local DataChef workspace."""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

from api import legacy, v1
from api.session import shutdown_workspaces


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        yield
    finally:
        shutdown_workspaces()


app = FastAPI(title="DataChef API", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST", "PUT", "OPTIONS", "DELETE"],
    allow_headers=["Content-Type", "Last-Event-ID", "X-DataChef-Browser", "X-DataChef-Tab"],
)


@app.exception_handler(HTTPException)
async def http_error(request: Request, exc: HTTPException):
    return JSONResponse(
        {"code": f"http_{exc.status_code}", "detail": exc.detail},
        status_code=exc.status_code,
        headers=exc.headers,
    )


@app.exception_handler(RequestValidationError)
async def invalid(request: Request, exc: RequestValidationError):
    first = exc.errors()[0]
    location = ".".join(map(str, first["loc"][:2]))
    return JSONResponse(
        {"code": "invalid_request", "detail": f"Invalid {location}: {first['msg']}"},
        status_code=422,
    )


@app.exception_handler(Exception)
async def unexpected(request: Request, exc: Exception):
    logging.getLogger(__name__).exception("API request failed")
    return JSONResponse(
        {"code": "internal_error", "detail": "Unable to complete request."}, status_code=500
    )


app.include_router(v1.router)
app.include_router(legacy.app, include_in_schema=False)
