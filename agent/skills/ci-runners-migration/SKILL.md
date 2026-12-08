---
name: ci-runners-migration
description: Estimate GitHub Actions costs from completed jobs and plan a migration to ephemeral self-hosted EC2 runners. Use when someone wants to cut CI spend, compare runner options, or move off a hosted runner pool.
license: MIT
compatibility: Estimation requires Python 3 and GitHub CLI access to the target repository. Infrastructure work additionally uses AWS, Terraform and Packer.
metadata:
  author: Silen Naihin
  category: coding
---

# CI runner migration

Start with the repository in the current chat. Identify the GitHub remote and the Linux workflows to compare. If the chat has no repository, ask for its `owner/name`. A click starts the assessment. Report the estimate and migration plan before making changes that incur AWS charges or switch live CI traffic. Confirm the target account, repository and scope with the operator before executing that part of the plan.

## Estimate the cost

Use the estimator next to this file. Resolve the skill directory from the path supplied by exp-code and run the script with the operator's existing read access:

```sh
python3 "<skill directory>/estimate_ci_savings.py" --repo <owner/name> --days 7
```

If the requested window exceeds `--max-runs` or GitHub’s 1,000-run search limit, choose a shorter window before estimating monthly costs. Use `--label-prefix` to isolate the pool being replaced. Check prices for the actual region, runner size, current plan and date. Pass current rates with `--price name=value`. Include billed minutes, peak concurrency, the most expensive workflows, and both spot and on-demand estimates. Call out sampling, cold starts, storage, networking, credits, and any free hosted minutes that apply. If the new pool costs more or nobody can operate it, say so. Identify savings available on the existing pool first, such as redundant jobs or expensive checks running for unrelated paths.

## Design the runner pool

- Size on-demand and spot vCPU quotas independently from measured peak jobs and cores per job. Check shared quota use and the scale-up Lambda's concurrency limit.
- Use a dedicated CI account, an encrypted private Terraform state backend, a GitHub App limited to the target repository, and an organization runner group restricted to that repository. Keep the App key and webhook secret in the operator's secret store.
- Use one ephemeral EC2 instance per job, a prebuilt image, multiple comparable instance families, spot capacity first, and on-demand fallback. Start with one size. If measurement justifies small and large pools, give each its own distinct label so a heavy job cannot land on a small runner.
- Reserve the self-hosted pool for trusted workflows and code. Keep forks and workflows executing untrusted pull request code on hosted infrastructure. Review pushes, scheduled jobs and privileged event types individually. Leave deployment and release workflows on their existing pools.

## Prepare the templates

Copy the files beside this skill into a working directory in the target repository before modifying them. Use `main.tf` and `variables.tf` for the runner stack and `runner-image.pkr.hcl` for the image. Review their pinned versions, region, permissions, instance sizes and resource caps against the operator's needs. Choose the least-privileged runner user compatible with the jobs.

From the working copy, run `bash fetch_upstream.sh` to fetch the module release's Lambda archives and image scripts. The script verifies the archive attestations. Build the image with the tools the real jobs invoke. Keep the per-boot registration script intact. Review the Terraform plan before creating the stack.

## Benchmark, switch and roll back

1. Compare representative jobs on the old and new pools. Measure median runtime, queue and boot time, concurrent capacity, spot interruptions and cache hits. Include bursts and the longest jobs. Check that every machine terminates after one job.
2. Keep hosted routing as the default. Prepare a repository variable such as `PR_RUNNER_LABEL` that opts only eligible trusted jobs into the new pool. Test with it unset first. The optional `ci-runner-reclaim-retry.yml` template retries a failed run once when it contains a runner-loss annotation. Set the workflow names before copying it into the repository.
3. For an approved cutover, set the variable and record the time. Watch queue depth, high-percentile wait, failures, spot interruptions and instances against quota. Remove the routing variable to send newly queued jobs back to the previous pool. Already queued jobs may still need the new pool.
4. Report measured savings, benchmark results, rollback instructions and who will own image updates and quota monitoring.

Adapted from [Silen Naihin’s CI runner migration guide and templates](https://gist.github.com/SilenNaihin/133402b6a4cf794cda9a748d311547f5/27dc816516b15c0eb83f34bbbbb4509aad10bb11).
