#!/usr/bin/env python3
"""Estimate what a repository's GitHub Actions CI would cost on each runner option.

Reads completed workflow runs and their jobs through `gh api` for the last N days,
sums each job's wall-clock minutes (plus a per-job boot allowance), finds the peak
number of concurrent jobs, and prices the same minutes on each option. Prices are
list prices per minute for an 8 vCPU Linux machine; pass --price to override any of
them after checking the live pricing pages.

Usage:
    python3 estimate_ci_savings.py --repo owner/name --days 7
    python3 estimate_ci_savings.py --repo owner/name --days 7 --label-prefix codebuild-
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Iterator
from typing import Literal, TypedDict, overload

# GitHub caps workflow-run searches filtered by creation date or status at 1,000.
RUN_SEARCH_LIMIT = 1000

# Per-minute list prices for 8 vCPU Linux (USD). Verify before quoting.
PRICES = {
    "codebuild_large": 0.020,
    "github_8core": 0.022,
    "vendor_typical": 0.016,
    "ubicloud": 0.005,
    "ec2_on_demand": 0.006,
    "ec2_spot": 0.0023,
}


class WorkflowRun(TypedDict):
    """Fields used to look up and group a workflow run's jobs."""

    id: int
    name: str


class WorkflowJob(TypedDict):
    """Runner labels and timestamps used to measure a job's runtime."""

    labels: list[str]
    started_at: str | None
    completed_at: str | None


class IncompleteRunWindow(Exception):
    """The requested window contains more runs than the estimate can include."""


@overload
def pages(path: str, key: Literal["workflow_runs"], *, limit: int) -> Iterator[WorkflowRun]: ...


@overload
def pages(path: str, key: Literal["jobs"]) -> Iterator[WorkflowJob]: ...


def pages(path: str, key: str, *, limit: int | None = None) -> Iterator[WorkflowRun | WorkflowJob]:
    """Yield records across the pages of a GitHub Actions list endpoint.

    Args:
        path: API path with its query string and per-page size.
        key: Array field in each JSON response.
        limit: Maximum number of matching workflow runs for a complete estimate.

    Yields:
        Individual workflow runs or jobs in API order.
    """
    page = 1
    while True:
        result = subprocess.run(
            ["gh", "api", f"{path}&page={page}"], stdout=subprocess.PIPE, text=True, check=True
        )
        response = json.loads(result.stdout)
        total = response["total_count"]
        if limit is not None and total > limit:
            raise IncompleteRunWindow(
                f"{total:,} completed runs match the window, exceeding the {limit:,}-run limit."
            )
        records = response[key]
        yield from records
        if len(records) < 100 or page * 100 >= total:
            return
        page += 1


def parse_time(value: str) -> dt.datetime:
    """Parse a GitHub timestamp.

    Args:
        value: ISO 8601 timestamp from a workflow job.

    Returns:
        The timestamp with its UTC offset.
    """
    return dt.datetime.fromisoformat(value.replace("Z", "+00:00"))


def main() -> int:
    """Report minutes, peak concurrency and estimated cost per option.

    Returns:
        Zero for a complete window containing matching jobs, otherwise one.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, help="owner/name")
    parser.add_argument("--days", type=int, default=7)
    parser.add_argument(
        "--label-prefix", default="", help="only count jobs with a runs-on label starting with this"
    )
    parser.add_argument(
        "--boot-minutes", type=float, default=1.0, help="added per job for a fresh machine's boot"
    )
    parser.add_argument("--max-runs", type=int, default=RUN_SEARCH_LIMIT)
    parser.add_argument(
        "--price", action="append", default=[], help="override, for example ec2_spot=0.0025"
    )
    args = parser.parse_args()
    if args.days < 1 or args.max_runs < 1:
        parser.error("--days and --max-runs must be positive")
    for item in args.price:
        key, _, value = item.partition("=")
        PRICES[key] = float(value)

    window_seconds = dt.timedelta(days=args.days).total_seconds()
    since = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - window_seconds))
    runs_url = f"repos/{args.repo}/actions/runs?status=completed&created=>={since}&per_page=100"
    try:
        runs = list(pages(runs_url, "workflow_runs", limit=min(args.max_runs, RUN_SEARCH_LIMIT)))
    except IncompleteRunWindow as error:
        sys.stderr.write(
            f"{error} Use a shorter --days window or increase --max-runs up to "
            f"{RUN_SEARCH_LIMIT:,}. No estimate was calculated.\n"
        )
        return 1

    minutes = 0.0
    jobs = 0
    per_workflow: Counter[str] = Counter()
    events: list[tuple[dt.datetime, int]] = []
    for run in runs:
        jobs_url = f"repos/{args.repo}/actions/runs/{run['id']}/jobs?filter=all&per_page=100"
        for job in pages(jobs_url, "jobs"):
            labels = job.get("labels") or []
            if args.label_prefix and not any(
                label.startswith(args.label_prefix) for label in labels
            ):
                continue
            started_at, completed_at = job.get("started_at"), job.get("completed_at")
            if not started_at or not completed_at:
                continue
            start, end = parse_time(started_at), parse_time(completed_at)
            length = (end - start).total_seconds() / 60
            if length <= 0:
                continue
            jobs += 1
            minutes += length + args.boot_minutes
            per_workflow[run["name"]] += length
            events += [(start, 1), (end, -1)]

    if not jobs:
        sys.stdout.write("No completed jobs matched.\n")
        return 1
    events.sort()
    current = peak = 0
    for _, delta in events:
        current += delta
        peak = max(peak, current)

    scale = 30 / args.days
    report = [
        f"{len(runs)} runs, {jobs} jobs over {args.days} days",
        f"minutes: {minutes:,.0f} in the window, about {minutes * scale:,.0f} a month",
        f"peak concurrent jobs: {peak} (size each vCPU quota to about {peak * 8} vCPU)",
        "top workflows by minutes:",
    ]
    report.extend(f"  {name}: {value:,.0f}" for name, value in per_workflow.most_common(8))
    report.append("cost per month at list price, same minutes:")
    for key, price in sorted(PRICES.items(), key=lambda item: -item[1]):
        report.append(f"  {key:16s} ${minutes * scale * price:>10,.0f}   (${price}/min)")
    report.append("Credits and free minutes can reduce the amount actually billed.")
    sys.stdout.write("\n".join(report) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
