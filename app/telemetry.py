"""Single telemetry setup: traces + logs from one module.

Traces: one TracerProvider exporting to Phoenix AND LGTM/Tempo.

Phoenix (arize-phoenix, host-side) is the primary LLM tracing/eval backend and
keeps its OpenInference conventions. The Grafana LGTM stack (Tempo) is a second
general-purpose tracing backend for Grafana dashboards/TraceQL. Both attach to
the same provider so every span fans out to both.

Logs: Python logging is routed to Loki via the LGTM collector (gated by the
same LGTM_OTLP_GRPC endpoint as the Tempo trace exporter). Log records carry
trace/span ids when inside an active span, so Grafana can jump log -> trace.

Conflict notes:
- Ports: LGTM's OTLP receiver is remapped off Phoenix's 4317/4318 (see
  docker-compose.yml) — no host port collision.
- Provider: phoenix.otel.register() installs a DEFAULT span processor that
  exports to Phoenix. Adding the Tempo exporter with
  replace_default_processor=False keeps Phoenix exporting instead of silently
  replacing it.

Set LGTM_OTLP_GRPC (e.g. http://lgtm:4317 in compose, http://localhost:4319 on
host) to enable the Tempo exporter; leave it unset to trace Phoenix only.
"""

import logging
import os

from opentelemetry._logs import set_logger_provider
from opentelemetry.exporter.otlp.proto.grpc._log_exporter import OTLPLogExporter
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk._logs import LoggerProvider, LoggingHandler
from opentelemetry.sdk._logs.export import BatchLogRecordProcessor
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from phoenix.otel import register

# One provider for the whole app. register() sets it global and installs the
# Phoenix exporter as the default processor.
tracer_provider = register(
    project_name="rag_demo",
    auto_instrument=True
)


def _lgtm_grpc_endpoint() -> str:
    """LGTM collector OTLP gRPC endpoint; empty = LGTM not configured."""
    return os.getenv("LGTM_OTLP_GRPC", "").strip()


def _add_lgtm_exporter(provider) -> None:
    """Attach a second (Tempo) exporter without dropping the Phoenix default."""
    endpoint = _lgtm_grpc_endpoint()
    if not endpoint:
        return  # LGTM not configured -> Phoenix-only tracing
    provider.add_span_processor(
        BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint)),
        replace_default_processor=False,  # keep Phoenix's default export alive
    )


def _setup_lgtm_logging() -> None:
    """Route Python logs to Loki via the LGTM collector (same gating as traces).

    One handler on the ROOT logger captures every module logger. Uvicorn's
    access logger has propagate=False, so it gets its own handler attachment
    (flipping propagate instead would double-print to stdout). Server error
    logs already propagate to root. With LGTM_OTLP_GRPC unset, logging is
    left completely untouched.
    """
    endpoint = _lgtm_grpc_endpoint()
    if not endpoint:
        return  # LGTM not configured -> plain stdout logging only
    provider = LoggerProvider(
        resource=Resource.create(
            {"service.name": "rag_demo", "openinference.project.name": "rag_demo"}
        )
    )
    set_logger_provider(provider)
    provider.add_log_record_processor(
        BatchLogRecordProcessor(OTLPLogExporter(endpoint=endpoint))
    )
    handler = LoggingHandler(logger_provider=provider)
    logging.getLogger().addHandler(handler)
    logging.getLogger("uvicorn.access").addHandler(handler)


_add_lgtm_exporter(tracer_provider)
_setup_lgtm_logging()

tracer = tracer_provider.get_tracer(__name__)
