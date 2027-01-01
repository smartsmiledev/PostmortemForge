"""Readers for the three offline export kinds.

Each reader yields Event records carrying provenance: the source file path and
the 1-based line span the event was parsed from. Provenance is what lets the
draft writer cite an exact source location for every statement it emits.

Export kinds:

- logs: application log lines in the form
      ISO8601 LEVEL message
  Example:
      2026-03-01T08:00:04Z INFO request served status=200
- metric: a metric series in the form
      ISO8601 value
  with a header line declaring the metric name, unit, and breach threshold:
      # metric latency_p99_ms unit=ms threshold=400 direction=above
- deploy: a deploy record, one action per line in the form
      ISO8601 action ref=<ref>
  where action is one of deploy or rollback.
- alerts: a Prometheus/Alertmanager webhook JSON export containing an
  "alerts" array of alert objects with status, labels, startsAt, and endsAt.

Timestamps are parsed as naive UTC seconds since the Unix epoch. Clock
alignment (offset and skew) is applied later by clockalign, not here. Reading
is deliberately dumb: it records what the file says, verbatim, with location.
"""

from __future__ import annotations

import datetime as _dt
import json
from dataclasses import dataclass, field
from typing import Iterator


class SourceError(ValueError):
    """Raised when a source file cannot be parsed."""


@dataclass(frozen=True)
class Provenance:
    """Where an event came from: a file and a 1-based inclusive line span."""

    path: str
    line_start: int
    line_end: int

    def span(self) -> str:
        if self.line_start == self.line_end:
            return f"{self.path}:{self.line_start}"
        return f"{self.path}:{self.line_start}-{self.line_end}"


@dataclass(frozen=True)
class Event:
    """A single observed event on one source's own clock.

    raw_ts is seconds since the Unix epoch as written in the file, before any
    clock alignment. kind is one of log, metric, deploy. attrs holds parsed
    fields specific to the kind. text is a short human label. prov records the
    exact source location.
    """

    raw_ts: float
    kind: str
    text: str
    attrs: dict = field(default_factory=dict)
    prov: Provenance = None  # type: ignore[assignment]


@dataclass(frozen=True)
class MetricMeta:
    """Declared metadata for a metric series, parsed from its header line."""

    name: str
    unit: str
    threshold: float
    direction: str  # above or below

    def breached(self, value: float) -> bool:
        if self.direction == "above":
            return value > self.threshold
        return value < self.threshold


def _parse_ts(token: str, path: str, line_no: int) -> float:
    """Parse an ISO8601 UTC timestamp to epoch seconds.

    Accepts a trailing Z or an explicit +00:00 offset. Rejects anything else so
    a malformed export fails loudly rather than silently misaligning.
    """
    t = token
    if t.endswith("Z"):
        t = t[:-1] + "+00:00"
    try:
        dt = _dt.datetime.fromisoformat(t)
    except ValueError as exc:
        raise SourceError(f"{path}:{line_no}: bad timestamp {token!r}") from exc
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=_dt.timezone.utc)
    return dt.timestamp()


def _iter_lines(text: str) -> Iterator[tuple[int, str]]:
    for i, line in enumerate(text.splitlines(), start=1):
        yield i, line


def read_logs(text: str, path: str) -> list[Event]:
    """Parse application log lines into Event records.

    Format per line: `<iso8601> <LEVEL> <message>`. Blank lines and lines
    starting with # are skipped. The message is kept verbatim as the label.
    """
    events: list[Event] = []
    for line_no, line in _iter_lines(text):
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split(None, 2)
        if len(parts) < 2:
            raise SourceError(f"{path}:{line_no}: log line needs a timestamp and level")
        ts = _parse_ts(parts[0], path, line_no)
        level = parts[1].upper()
        message = parts[2] if len(parts) == 3 else ""
        events.append(
            Event(
                raw_ts=ts,
                kind="log",
                text=message or level,
                attrs={"level": level, "message": message},
                prov=Provenance(path, line_no, line_no),
            )
        )
    return events


def read_metric(text: str, path: str) -> tuple[MetricMeta, list[Event]]:
    """Parse a metric series and its declared header.

    The header line, starting with `# metric`, declares name, unit, threshold,
    and direction. Each subsequent data line is `<iso8601> <value>`. Every data
    point becomes an Event; the attrs record the value and whether it breached
    the declared threshold, so correlation can find the breach window.
    """
    meta: MetricMeta | None = None
    events: list[Event] = []
    for line_no, line in _iter_lines(text):
        s = line.strip()
        if not s:
            continue
        if s.startswith("#"):
            if s.startswith("# metric"):
                meta = _parse_metric_header(s, path, line_no)
            continue
        if meta is None:
            raise SourceError(f"{path}:{line_no}: metric data before header")
        parts = s.split()
        if len(parts) != 2:
            raise SourceError(f"{path}:{line_no}: metric line needs a timestamp and value")
        ts = _parse_ts(parts[0], path, line_no)
        try:
            value = float(parts[1])
        except ValueError as exc:
            raise SourceError(f"{path}:{line_no}: bad metric value {parts[1]!r}") from exc
        breached = meta.breached(value)
        events.append(
            Event(
                raw_ts=ts,
                kind="metric",
                text=f"{meta.name}={value:g}{meta.unit}",
                attrs={
                    "metric": meta.name,
                    "value": value,
                    "unit": meta.unit,
                    "threshold": meta.threshold,
                    "direction": meta.direction,
                    "breached": breached,
                },
                prov=Provenance(path, line_no, line_no),
            )
        )
    if meta is None:
        raise SourceError(f"{path}: no metric header line found")
    return meta, events


def _parse_metric_header(line: str, path: str, line_no: int) -> MetricMeta:
    # Form: # metric <name> unit=<u> threshold=<t> direction=<above|below>
    tokens = line.split()
    if len(tokens) < 3:
        raise SourceError(f"{path}:{line_no}: metric header needs a name")
    name = tokens[2]
    fields: dict[str, str] = {}
    for tok in tokens[3:]:
        if "=" not in tok:
            raise SourceError(f"{path}:{line_no}: metric header field {tok!r} needs key=value")
        key, val = tok.split("=", 1)
        fields[key] = val
    for required in ("unit", "threshold", "direction"):
        if required not in fields:
            raise SourceError(f"{path}:{line_no}: metric header missing {required}")
    if fields["direction"] not in ("above", "below"):
        raise SourceError(f"{path}:{line_no}: direction must be above or below")
    try:
        threshold = float(fields["threshold"])
    except ValueError as exc:
        raise SourceError(f"{path}:{line_no}: bad threshold {fields['threshold']!r}") from exc
    return MetricMeta(name=name, unit=fields["unit"], threshold=threshold, direction=fields["direction"])


def read_deploy(text: str, path: str) -> list[Event]:
    """Parse a deploy record into Event records.

    Format per line: `<iso8601> <action> ref=<ref>` where action is deploy or
    rollback. The ref (a commit or version) is kept in attrs so the timeline can
    name exactly what shipped.
    """
    events: list[Event] = []
    for line_no, line in _iter_lines(text):
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split()
        if len(parts) < 2:
            raise SourceError(f"{path}:{line_no}: deploy line needs a timestamp and action")
        ts = _parse_ts(parts[0], path, line_no)
        action = parts[1].lower()
        if action not in ("deploy", "rollback"):
            raise SourceError(f"{path}:{line_no}: action must be deploy or rollback")
        ref = ""
        for tok in parts[2:]:
            if tok.startswith("ref="):
                ref = tok[len("ref="):]
        events.append(
            Event(
                raw_ts=ts,
                kind="deploy",
                text=f"{action} {ref}".strip(),
                attrs={"action": action, "ref": ref},
                prov=Provenance(path, line_no, line_no),
            )
        )
    return events


_ZERO_ALERT_TS = "0001-01-01T00:00:00"


def _is_zero_ts(token: str) -> bool:
    return token in (f"{_ZERO_ALERT_TS}Z", f"{_ZERO_ALERT_TS}+00:00")


def _skip_ws(text: str, pos: int) -> int:
    n = len(text)
    while pos < n and text[pos] in " \t\r\n":
        pos += 1
    return pos


def _line_no(text: str, pos: int) -> int:
    return text.count("\n", 0, pos) + 1


def _alert_object_spans(text: str) -> list[tuple[int, int]]:
    """Locate 1-based (start, end) line spans for each entry in top-level 'alerts'."""
    decoder = json.JSONDecoder()
    pos = _skip_ws(text, 0)
    if pos >= len(text) or text[pos] != "{":
        return []
    pos = _skip_ws(text, pos + 1)
    spans: list[tuple[int, int]] = []
    while pos < len(text) and text[pos] != "}":
        key, pos = decoder.raw_decode(text, pos)
        pos = _skip_ws(text, pos)
        if pos >= len(text) or text[pos] != ":":
            return []
        pos = _skip_ws(text, pos + 1)
        if key == "alerts" and pos < len(text) and text[pos] == "[":
            current: list[tuple[int, int]] = []
            pos = _skip_ws(text, pos + 1)
            while pos < len(text) and text[pos] != "]":
                start = pos
                _, end = decoder.raw_decode(text, pos)
                current.append((_line_no(text, start), _line_no(text, max(start, end - 1))))
                pos = _skip_ws(text, end)
                if pos < len(text) and text[pos] == ",":
                    pos = _skip_ws(text, pos + 1)
                else:
                    break
            if pos < len(text) and text[pos] == "]":
                pos += 1
            spans = current
        else:
            _, pos = decoder.raw_decode(text, pos)
        pos = _skip_ws(text, pos)
        if pos < len(text) and text[pos] == ",":
            pos = _skip_ws(text, pos + 1)
        else:
            break
    return spans


def _alert_event(
    status: str,
    raw_ts: float,
    alertname: str,
    labels: dict,
    annotations: dict | None,
    prov: Provenance,
) -> Event:
    attrs: dict = {
        "status": status,
        "alertname": alertname,
        "labels": labels,
    }
    if annotations:
        attrs["annotations"] = dict(annotations)
    return Event(
        raw_ts=raw_ts,
        kind="alert",
        text=f"{status} {alertname}",
        attrs=attrs,
        prov=prov,
    )


def read_alerts(text: str, path: str) -> list[Event]:
    """Parse Prometheus/Alertmanager webhook JSON into alert Event records.

    Expects a top-level JSON object with an ``alerts`` array. Each firing alert
    emits a ``firing`` event at ``startsAt``. Each resolved alert emits its
    ``firing`` event (deduplicated against matching firing entries by labels and
    ``startsAt``) and a ``resolved`` event at ``endsAt``. Alertmanager's zero
    sentinel timestamp (``0001-01-01T00:00:00Z``) is ignored for ``endsAt``.
    """
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise SourceError(f"{path}:{exc.lineno}: invalid JSON: {exc.msg}") from exc
    if not isinstance(payload, dict) or "alerts" not in payload:
        raise SourceError(f"{path}: alert JSON must be an object with an 'alerts' list")
    raw_alerts = payload["alerts"]
    if not isinstance(raw_alerts, list):
        raise SourceError(f"{path}: 'alerts' must be a list")

    spans = _alert_object_spans(text)
    events: list[Event] = []
    seen_firing: set[tuple[tuple[tuple[str, str], ...], float]] = set()

    for idx, entry in enumerate(raw_alerts):
        line_start, line_end = spans[idx] if idx < len(spans) else (1, 1)
        if not isinstance(entry, dict):
            raise SourceError(f"{path}:{line_start}: alert entry must be an object")

        raw_status = entry.get("status")
        if not isinstance(raw_status, str):
            raise SourceError(f"{path}:{line_start}: alert missing string 'status'")
        status = raw_status.lower()
        if status not in ("firing", "resolved"):
            raise SourceError(f"{path}:{line_start}: alert status must be firing or resolved")

        raw_labels = entry.get("labels", {})
        if not isinstance(raw_labels, dict):
            raise SourceError(f"{path}:{line_start}: alert 'labels' must be an object")
        labels = dict(raw_labels)
        alertname = str(labels.get("alertname") or "alert")

        raw_annotations = entry.get("annotations")
        if raw_annotations is not None and not isinstance(raw_annotations, dict):
            raise SourceError(f"{path}:{line_start}: alert 'annotations' must be an object")

        starts_at = entry.get("startsAt")
        if not isinstance(starts_at, str) or not starts_at or _is_zero_ts(starts_at):
            raise SourceError(f"{path}:{line_start}: alert missing valid 'startsAt'")
        starts_ts = _parse_ts(starts_at, path, line_start)

        prov = Provenance(path, line_start, line_end)
        label_key = tuple(sorted((str(k), str(v)) for k, v in labels.items()))
        firing_key = (label_key, starts_ts)

        if status == "firing":
            if firing_key not in seen_firing:
                seen_firing.add(firing_key)
                events.append(_alert_event("firing", starts_ts, alertname, labels, raw_annotations, prov))
            continue

        ends_at = entry.get("endsAt")
        if not isinstance(ends_at, str) or not ends_at or _is_zero_ts(ends_at):
            raise SourceError(f"{path}:{line_start}: resolved alert missing valid 'endsAt'")
        ends_ts = _parse_ts(ends_at, path, line_start)
        if ends_ts < starts_ts:
            raise SourceError(f"{path}:{line_start}: alert 'endsAt' precedes 'startsAt'")

        if firing_key not in seen_firing:
            seen_firing.add(firing_key)
            events.append(_alert_event("firing", starts_ts, alertname, labels, raw_annotations, prov))
        events.append(_alert_event("resolved", ends_ts, alertname, labels, raw_annotations, prov))

    return events


def read_file(path: str) -> str:
    with open(path, "r", encoding="utf-8", newline="") as fh:
        return fh.read()
