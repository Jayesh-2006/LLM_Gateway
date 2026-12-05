"""Time the HTTPX transport constructor locally without sending requests."""

import asyncio
import ssl
from statistics import median
from time import perf_counter

import certifi
import httpx


async def sample_options(verify):
    samples = []
    for _ in range(6):
        started = perf_counter()
        transport = httpx.AsyncHTTPTransport(verify=verify, retries=0, trust_env=False)
        samples.append((perf_counter() - started) * 1000)
        await transport.aclose()
    return samples[1:]


async def main():
    context = ssl.create_default_context(cafile=certifi.where())
    for label, verify in (("default TLS context", True), ("prebuilt same TLS context", context)):
        samples = await sample_options(verify)
        print(label, "median ms", round(median(samples), 3), "samples", [round(value, 3) for value in samples])


if __name__ == "__main__":
    asyncio.run(main())
