# Codex kickoff — LLM Gateway, Part 1 / Phase 1.0

We are starting a new LLM Gateway project for my 2028 full-time SDE / AI infrastructure placements. This is a BTech-level portfolio and learning project, not a startup, research paper, or competitor to LiteLLM. I intend to study the implemented code thoroughly later.

Read `AGENTS.md`, `README.md`, and all Markdown files in `docs/` first. The provided documentation is our initial source of truth. `docs/RESEARCH.md` is archived research for later; its proposed advanced scope does not override `docs/PLAN.md`.

## Scope and settled direction

Part 1 is the original base idea: a centralized asynchronous LLM proxy with a non-streaming OpenAI-compatible chat completions endpoint, multiple providers, static fallback, gateway-issued API keys, client/team budgets, Redis token-bucket rate limiting, usage accounting, OpenTelemetry, Prometheus and Grafana. No custom frontend. We will build this sequentially, then consider intelligent routing (Part 2) and advanced features (Part 3).

Use Python/FastAPI, Pydantic, asyncio, LiteLLM SDK ONLY (not Router or Proxy), PostgreSQL/SQLAlchemy/Alembic, Redis, OpenTelemetry/Prometheus/Grafana, pytest, Locust, uv and Docker Compose as each phase calls for them. Windows/PowerShell is my development environment. I have Gemini and Groq API keys only; do not ask for OpenAI or Anthropic keys. Use mock upstreams by default, no paid calls or real keys in automated tests. Ollama is optional. No live requests without my approval.

## Your task now — Phase 1.0 only

1. Inspect the working directory and supplied Markdown files. Do not overwrite unrelated work. Identify inconsistencies or material gaps in the proposed design; avoid another broad feasibility study. Validate only dependencies and concrete questions needed for Phase 1.0/1.1 using official docs/source and local tests where possible.
2. Select a compatible stable Python version and pin the initial dependencies with uv. Verify the intended LiteLLM async SDK interface and whether a call can be constrained to one actual upstream attempt, with usable timeout/error/usage information. Prefer a small local loopback verification rather than paid calls. Report any limitation or unverified behavior; do not silently replace the SDK or implement a second provider layer.
3. Refine the proposed defaults in `docs/DECISIONS.md` and the Phase 1.0 plan if necessary. If a material architecture or scope change is necessary, explain and stop before making it. Otherwise proceed with the foundation.
4. Initialize a clean minimal Python project, uv lockfile, source/test structure, FastAPI application skeleton, basic health endpoint, validated settings, `.env.example`, `.gitignore`, and pytest setup. Add only the dependencies necessary now. Do not build chat completion routes, fallback, Redis, DB, auth, budgets, dashboards, or adaptive routing yet.
5. Run local checks and tests, record exact commands and real results, and update README, STATUS, ARCHITECTURE, DECISIONS, and LEARNING where relevant. Keep docs concise and aligned with actual code. If the environment does not permit an operation, document the blocker rather than inventing success.

## Engineering rules

- Simple modular monolith, one worker initially, readable code and library-first choices. No speculative abstractions, microservices, Kubernetes, custom frontend, or unnecessary dependencies.
- Gateway owns routing/retries; SDK handles provider communication. Never silently duplicate attempts, fabricate usage, or expose secrets. Mock verification is not live-provider verification.
- Implement and test one phase at a time. Do not start the next phase on your own. Use at most two subagents only if independent verification benefits from parallel work; integrate findings yourself.
- Do not commit/push/provision cloud resources, or run live provider calls without my approval.

## End-of-phase report

Return: (1) decisions and any changes from starter docs; (2) files added/modified; (3) SDK verification findings and limitations; (4) exact tests/commands/results; (5) local run instructions; (6) remaining blockers and proposed Phase 1.1 scope; (7) concise learning notes explaining the foundation.

**Stop after Phase 1.0. Do not start Phase 1.1 until I explicitly approve it.**
