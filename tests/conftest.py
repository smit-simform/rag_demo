"""Shared test configuration.

Guardrails default to OFF for the suite so no test ever triggers a real
ONNX model download or judge HTTP call. Guardrail tests re-enable tiers via
monkeypatch.setattr(config, ...) and mock _tier2_prob/_judge_blocked.
"""

import os

# Must run before `config` (python-decouple) is first imported anywhere.
os.environ["GUARDRAILS_ENABLED"] = "false"
os.environ["QUERY_DECOMPOSITION_ENABLED"] = "false"
