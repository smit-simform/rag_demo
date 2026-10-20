"""Single telemetry setup: one TracerProvider exporting to Phoenix AND LGTM/Tempo.

Phoenix (arize-phoenix, host-side) is the primary LLM tracing/eval backend and
keeps its OpenInference conventions. The Grafana LGTM stack (Tempo) is a second
general-purpose tracing backend for Grafana dashboards/TraceQL. Both attach to
the same provider so every span fans out to both.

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

import os

from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from phoenix.otel import register

# One provider for the whole app. register() sets it global and installs the
# Phoenix exporter as the default processor.
tracer_provider = register(
    project_name="rag_demo",
)


def _add_lgtm_exporter(provider) -> None:
    """Attach a second (Tempo) exporter without dropping the Phoenix default."""
    endpoint = os.getenv("LGTM_OTLP_GRPC", "").strip()
    if not endpoint:
        return  # LGTM not configured -> Phoenix-only tracing
    provider.add_span_processor(
        BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint)),
        replace_default_processor=False,  # keep Phoenix's default export alive
    )


_add_lgtm_exporter(tracer_provider)

tracer = tracer_provider.get_tracer(__name__)
