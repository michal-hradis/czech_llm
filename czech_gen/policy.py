"""Source policy for hosted inference (#33, #142): which documents may leave our servers.

A document's `license.redistribution` class (pool.REDISTRIBUTION) says whether its text may be sent
to an external (hosted) model: only `allowed` (Wikipedia, Wikisource, psp.cz, UD CAC/CLTT/PUD,
Wiktionary). This is the one place that decides it; every route that sends text to a teacher, a
judge or a reference model applies it:

* **Runs.** The run config's `redistribution: [classes]` keeps only those documents in the pool
  (`SourcePool.restrict_redistribution`): main inputs, candidates, distractors, context and lexical
  resource documents all come from the pool. Upstream runs must have the same restriction
  (`Run.upstream_records`). A run whose teacher profile is hosted (`is_hosted`) must state a
  restriction within `HOSTED_CLASSES`, or it is refused before any request (`check_hosted`).
* **Scripts** that build requests outside a run (benchmarks, judging) check every source of every
  record they send with `hosted_problem`.

Local servers (vLLM on our own machines) may receive every class.
"""

from __future__ import annotations

from urllib.parse import urlparse

HOSTED_CLASSES = ("allowed",)
LOCAL_PROVIDERS = ("vllm", "local", "stub")
LOCAL_HOSTS = ("127.0.0.1", "localhost", "::1", "0.0.0.0")


class PolicyError(ValueError):
    pass


def is_hosted(endpoint) -> bool:
    """An endpoint (czech_infer config, or a dict with provider/base_url) outside our servers:
    any provider other than a local one, or a base URL that is not a loopback address."""
    get = endpoint.get if isinstance(endpoint, dict) else lambda k, d=None: getattr(endpoint, k, d)
    if (get("provider") or "") not in LOCAL_PROVIDERS:
        return True
    host = urlparse(get("base_url") or "http://127.0.0.1").hostname or ""
    # a bare host name (an internal server such as sophie4), .local, or the unresolvable .invalid of tests
    return host not in LOCAL_HOSTS and "." in host and not host.endswith((".local", ".invalid"))


def check_hosted(redistribution: list[str] | None, profiles: dict[str, object]) -> None:
    """Refuse hosted teacher profiles unless the run keeps only HOSTED_CLASSES documents."""
    hosted = sorted(name for name, ep in profiles.items() if is_hosted(ep))
    if not hosted:
        return
    classes = list(redistribution or [])
    if not classes or set(classes) - set(HOSTED_CLASSES):
        raise PolicyError(f"teacher profiles {hosted} are hosted: the run must state redistribution: "
                          f"{list(HOSTED_CLASSES)} (got {classes or 'none'})")


def hosted_problem(rec: dict) -> str | None:
    """Why a record may not be sent to a hosted model (None if it may): a source whose
    redistribution class is not in HOSTED_CLASSES, or a record without sources."""
    srcs = rec.get("sources") or []
    if not srcs:
        return "no sources"
    for s in srcs:
        if (s.get("redistribution") or "unknown") not in HOSTED_CLASSES:
            return f"source {s.get('doc_id')}: redistribution {s.get('redistribution') or 'unknown'}"
    return None
