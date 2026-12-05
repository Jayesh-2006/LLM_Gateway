"""Loopback upstream for the Locust benchmark matrix."""

import argparse
import asyncio

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response


def create_mock(delay_ms: int, failure_every: int) -> FastAPI:
    app = FastAPI(
        docs_url=None, redoc_url=None, openapi_url=None,
        telemetry={"tracing": False, "metrics": False, "logs": False},
    )
    counts = {"primary_requests": 0, "primary_failures": 0, "backup_requests": 0}
    peers: set[tuple[str, int]] = set()

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.get("/stats")
    async def stats():
        return {**counts, "tcp_connections": len(peers)}

    @app.post("/stats/reset", status_code=204)
    async def reset_stats():
        for counter in counts:
            counts[counter] = 0
        peers.clear()
        return Response(status_code=204)

    async def reply(payload: dict, *, fail: bool = False):
        if delay_ms:
            await asyncio.sleep(delay_ms / 1000)
        if fail:
            return JSONResponse({"error": {"message": "Mock unavailable", "code": "unavailable"}}, status_code=503)
        return {
            "id": "chatcmpl-benchmark",
            "object": "chat.completion",
            "created": 1,
            "model": payload["model"],
            "choices": [
                {"index": 0, "message": {"role": "assistant", "content": "Benchmark reply."}, "finish_reason": "stop"}
            ],
            "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
        }

    @app.post("/v1/chat/completions")
    async def primary(payload: dict, request: Request):
        peers.add(request.client)
        counts["primary_requests"] += 1
        fail = failure_every > 0 and counts["primary_requests"] % failure_every == 0
        counts["primary_failures"] += int(fail)
        return await reply(payload, fail=fail)

    @app.post("/backup/v1/chat/completions")
    async def backup(payload: dict, request: Request):
        peers.add(request.client)
        counts["backup_requests"] += 1
        return await reply(payload)

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=9001)
    parser.add_argument("--delay-ms", type=int, default=0)
    parser.add_argument("--failure-every", type=int, default=0, help="Return 503 for every Nth primary request. 0 disables failures.")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or args.delay_ms < 0 or args.failure_every < 0:
        parser.error("Use a valid TCP port and nonnegative delay and failure interval.")
    uvicorn.run(create_mock(args.delay_ms, args.failure_every), host="127.0.0.1", port=args.port, access_log=False)


if __name__ == "__main__":
    main()
