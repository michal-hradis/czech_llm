"""Reusable inference runner (#5): dataset requests -> OpenAI-compatible chat endpoints -> results.

One async client for local vLLM and hosted OpenRouter (or any OpenAI-compatible endpoint), with
durable, resumable per-request results. Model serving, inference and task-specific scoring are
kept separate: the benchmark (#4, `czech_bench`) exports requests and scores the exported
predictions; this package only runs them.
"""
