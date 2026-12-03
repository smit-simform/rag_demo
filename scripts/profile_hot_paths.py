"""Hot-path profiling of the /ask pipeline with cProfile (CPU) and pyinstrument (wall-clock).

Runs the same stages as api.ask() sequentially on ONE thread, because cProfile
only traces the thread that enabled it and a middleware would only see the
event loop (the endpoints do their work in worker threads).

Not copied into the image; stream it into the running container:

    docker compose exec -T app python - "your question" --runs 3 < scripts/profile_hot_paths.py

Results land in /app/data/profiles (the ./data bind mount) on the host.
"""

import argparse
import asyncio
import cProfile
import io
import pstats
import time
from pathlib import Path

from app import config
from app.guardrails import check_scope, check_text
from app.services.rag import answer_question
from app.services.retrieval import make_plan, retrieve_for_question


def pipeline(question: str, groups: list[str]) -> None:
    check_text(question, label="question")
    plan = make_plan(question)
    if (
        config.GUARDRAILS_ENABLED
        and config.SCOPE_CHECK_ENABLED
        and plan.scope is None
    ):
        check_scope(question)
    retrieved = retrieve_for_question(
        question, authorized_groups=groups, queries=plan.queries
    )
    asyncio.run(
        answer_question(question, groups, groups=retrieved, scope_verified=True)
    )


def run_cprofile(question: str, groups: list[str], runs: int, out: Path, top: int):
    prof = cProfile.Profile()
    prof.enable()
    for _ in range(runs):
        pipeline(question, groups)
    prof.disable()
    prof.dump_stats(out / "cprofile.pstats")

    for sort in ("tottime", "cumulative"):
        buf = io.StringIO()
        pstats.Stats(prof, stream=buf).strip_dirs().sort_stats(sort).print_stats(top)
        print(f"\n===== cProfile top {top} by {sort} =====\n{buf.getvalue()}")
    # Own code only: filters out the stdlib/site-packages noise.
    buf = io.StringIO()
    pstats.Stats(prof, stream=buf).sort_stats("cumulative").print_stats(
        r"/app/[a-z_]+\.py", top
    )
    print(f"\n===== cProfile, project files only (cumulative) =====\n{buf.getvalue()}")


def run_pyinstrument(question: str, groups: list[str], runs: int, out: Path):
    from pyinstrument import Profiler

    # interval is small so the short CPU bursts between network waits are caught.
    profiler = Profiler(interval=0.001)
    profiler.start()
    for _ in range(runs):
        pipeline(question, groups)
    profiler.stop()
    (out / "pyinstrument.html").write_text(profiler.output_html())
    print("\n===== pyinstrument (wall-clock) =====")
    print(profiler.output_text(unicode=True, color=False, show_all=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="?", default="What is the leave policy?")
    ap.add_argument("--groups", default="", help="comma-separated ACL groups")
    ap.add_argument("--runs", type=int, default=3, help="profiled iterations")
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--out", default="/app/data/profiles")
    ap.add_argument("--only", choices=["cprofile", "pyinstrument"])
    args = ap.parse_args()

    groups = [g.strip() for g in args.groups.split(",") if g.strip()] or list(
        config.DEFAULT_ACL_GROUPS
    )
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # Warm-up: model loads, client/connection setup and lazy imports would
    # otherwise dominate the profile and hide steady-state hot paths.
    t0 = time.perf_counter()
    pipeline(args.question, groups)
    print(f"warm-up run: {time.perf_counter() - t0:.2f}s")

    if args.only != "pyinstrument":
        run_cprofile(args.question, groups, args.runs, out, args.top)
    if args.only != "cprofile":
        run_pyinstrument(args.question, groups, args.runs, out)
    print(f"\nartifacts in {out}")


if __name__ == "__main__":
    main()
