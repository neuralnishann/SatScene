"""AI analyst: turn a classification summary into a narrative report.

The advisor sends *aggregate* analysis context (class mix, flag rules,
confidence statistics, per-tile rows — never imagery) to a user-configured
language model and returns a markdown scene report. Three provider families
are supported, all bring-your-own-key:

* ``openai``      — api.openai.com Chat Completions (``OPENAI_API_KEY``),
* ``anthropic``   — api.anthropic.com Messages (``ANTHROPIC_API_KEY``),
* ``compatible``  — any OpenAI-compatible endpoint (``CUSTOM_AI_BASE_URL``
  + ``CUSTOM_AI_API_KEY``: OpenRouter, DeepSeek, local servers, …).

Keys are read from environment variables (or ``st.secrets``) and are never
logged or stored by this module. When no key is configured, a deterministic
rule-based narrative keeps the workbench usable offline.
"""
from __future__ import annotations

import json
import os
from typing import Any

REQUEST_TIMEOUT = 90.0
DEFAULT_MODELS = {
    "openai": "gpt-4o-mini",
    "anthropic": "claude-3-5-haiku-latest",
    "compatible": "",
}
PROVIDER_LABELS = {
    "openai": "OpenAI (OPENAI_API_KEY)",
    "anthropic": "Anthropic (ANTHROPIC_API_KEY)",
    "compatible": "Custom OpenAI-compatible endpoint (CUSTOM_AI_BASE_URL + CUSTOM_AI_API_KEY)",
}

_SYSTEM_PROMPT = (
    "You are a remote-sensing analyst assistant for SatScene, a 14-class "
    "overhead-imagery scene classifier. You receive aggregate classification "
    "statistics (never imagery) as JSON. Write a concise markdown scene "
    "report with these sections: '## Scene overview', '## What the numbers "
    "say' (interpret class shares and confidence honestly), '## Areas to "
    "verify' (flagged/low-confidence tiles), '## Suggested next steps', and "
    "'## Caveats'. Never assert ground truth: these are model predictions "
    "from proxy labels with one training seed. Be specific, quantitative, "
    "and do not invent classes or numbers that are not in the JSON."
)


def _secret(name: str) -> str | None:
    """Read a key from the environment, falling back to st.secrets."""
    value = os.environ.get(name)
    if value:
        return value
    try:
        import streamlit as st

        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:  # no secrets file / outside streamlit runtime
        return None
    return None


def provider_status() -> dict[str, dict[str, Any]]:
    """Which providers have keys configured (booleans only, no key values)."""
    return {
        "openai": {"has_key": bool(_secret("OPENAI_API_KEY")),
                   "model": DEFAULT_MODELS["openai"]},
        "anthropic": {"has_key": bool(_secret("ANTHROPIC_API_KEY")),
                      "model": DEFAULT_MODELS["anthropic"]},
        "compatible": {
            "has_key": bool(_secret("CUSTOM_AI_API_KEY")
                            and _secret("CUSTOM_AI_BASE_URL")),
            "model": _secret("CUSTOM_AI_MODEL") or "",
        },
    }


def build_context(summary: dict[str, Any], insight: dict[str, Any] | None = None,
                  change: dict[str, Any] | None = None,
                  max_tiles: int = 40) -> dict[str, Any]:
    """Compact, privacy-safe JSON context for the model.

    Includes provenance, class mix, confidence statistics, flag-rule results,
    the most uncertain tiles (up to ``max_tiles``), and — when provided — the
    two-date change delta. Imagery is never included.
    """
    tile_rows = summary.get("tile_rows", [])
    uncertain = sorted(
        tile_rows,
        key=lambda row: row.get("confidence", 1.0),
    )[:max_tiles]
    confidences = [row.get("confidence", 0.0) for row in tile_rows]
    confidences_by_class: dict[str, list[float]] = {}
    for row in tile_rows:
        confidences_by_class.setdefault(row["predicted_class"], []).append(
            float(row.get("confidence", 0.0))
        )
    total = max(int(summary.get("tiles", len(tile_rows))), 1)
    context: dict[str, Any] = {
        "run": summary.get("run"),
        "model_name": summary.get("model_name"),
        "crs": summary.get("crs"),
        "n_tiles": summary.get("tiles", len(tile_rows)),
        "tile_size": summary.get("tile_size"),
        "stride": summary.get("stride"),
        "class_mix": {
            name: {
                "tiles": count,
                "share": round(count / total, 4),
                "mean_confidence": (
                    round(sum(confidences_by_class[name])
                          / len(confidences_by_class[name]), 4)
                    if confidences_by_class.get(name) else None
                ),
            }
            for name, count in (summary.get("per_class") or {}).items()
        },
        "confidence": {
            "mean": round(sum(confidences) / len(confidences), 4) if confidences else None,
            "min": round(min(confidences), 4) if confidences else None,
            "max": round(max(confidences), 4) if confidences else None,
        },
        "most_uncertain_tiles": [
            {
                "tile": f"({row['col']},{row['row']})",
                "predicted_class": row["predicted_class"],
                "confidence": round(row["confidence"], 4),
                "center": [row["center_x"], row["center_y"]],
            }
            for row in uncertain
        ],
    }
    if insight:
        context["use_case"] = {
            "program": insight.get("title"),
            "flags": insight.get("flags", []),
            "actions": insight.get("actions", []),
        }
    if change:
        context["change_between_dates"] = {
            "comparable_settings": change.get("comparable_settings"),
            "tiles_a": change.get("tiles_a"),
            "tiles_b": change.get("tiles_b"),
            "largest_changes": change.get("rows", [])[:6],
        }
    return context


def build_aoi_briefing(summary: dict[str, Any]) -> dict[str, Any]:
    """Build a cautious, human-readable summary of tile-level AOI predictions."""
    context = build_context(summary)
    total = int(context["n_tiles"])
    class_mix = [
        {"name": name, **details}
        for name, details in context["class_mix"].items()
    ]
    class_mix.sort(key=lambda row: (-row["tiles"], row["name"]))
    dominant = class_mix[0] if class_mix else None
    tile_rows = summary.get("tile_rows", [])
    review_rows = sorted(
        (row for row in tile_rows if row.get("low_confidence")),
        key=lambda row: row.get("confidence", 1.0),
    )
    review_tiles = [
        {
            "col": row.get("col"),
            "row": row.get("row"),
            "class": row["predicted_class"],
            "confidence": round(float(row.get("confidence", 0.0)), 4),
            "center_x": row.get("center_x"),
            "center_y": row.get("center_y"),
        }
        for row in review_rows[:8]
    ]
    review_count = len(review_rows)

    if dominant and total:
        share = dominant["tiles"] / total
        interpretation = (
            f"{dominant['name']} is the most frequent scene label "
            f"({dominant['tiles']} of {total} tile predictions, {share:.1%})."
        )
        if len(class_mix) > 1 and share < 0.6:
            interpretation = f"Mixed scene labels. {interpretation}"
    else:
        interpretation = "No tile predictions are available for this AOI."
    if review_count:
        interpretation += (
            f" Review {review_count} low-confidence "
            f"{'tile' if review_count == 1 else 'tiles'} before relying on the result."
        )
    else:
        interpretation += " No tiles were flagged below the model review threshold."

    provenance = summary.get("provenance") or {}
    return {
        "location": summary.get("location") or "Uploaded AOI",
        "source": provenance.get("source") or "uploaded GeoTIFF",
        "raster": {
            "crs": summary.get("crs"),
            "width": summary.get("width"),
            "height": summary.get("height"),
            "tile_size": summary.get("tile_size"),
            "stride": summary.get("stride"),
        },
        "tile_count": total,
        "dominant_class": {
            "name": dominant["name"],
            "tiles": dominant["tiles"],
            "share": round(dominant["tiles"] / total, 4),
        } if dominant and total else None,
        "class_mix": class_mix,
        "confidence": context["confidence"],
        "low_confidence": {
            "tiles": review_count,
            "share": round(review_count / total, 4) if total else 0.0,
            "threshold": summary.get("low_confidence_threshold"),
        },
        "review_tiles": review_tiles,
        "interpretation": interpretation,
        "caveats": [
            "Each tile receives one scene-level label; this is not pixel-level segmentation.",
            "Class shares describe tile predictions, not percentages of land area.",
            "Confidence is a model score, not measured accuracy; verify flagged tiles.",
        ],
    }


def _openai_compatible_payload(model: str, prompt: str, context: dict) -> dict:
    return {
        "model": model,
        "messages": [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user",
             "content": f"Analysis context JSON:\n```json\n{json.dumps(context, indent=1)}\n```\n"
                        "Write the scene report now."},
        ],
        "temperature": 0.4,
    }


def _anthropic_payload(model: str, prompt: str, context: dict) -> dict:
    return {
        "model": model,
        "max_tokens": 1600,
        "system": _SYSTEM_PROMPT,
        "messages": [
            {"role": "user",
             "content": f"Analysis context JSON:\n```json\n{json.dumps(context, indent=1)}\n```\n"
                        "Write the scene report now."},
        ],
    }


def call_model(provider: str, model: str, context: dict[str, Any],
               api_key: str | None = None, base_url: str | None = None,
               timeout: float = REQUEST_TIMEOUT) -> str:
    """Send the context to the selected provider and return the text reply."""
    import requests

    if provider == "anthropic":
        api_key = api_key or _secret("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError("No ANTHROPIC_API_KEY configured")
        url = f"{(base_url or 'https://api.anthropic.com').rstrip('/')}/v1/messages"
        headers = {"x-api-key": api_key, "anthropic-version": "2023-06-01",
                   "content-type": "application/json"}
        payload = _anthropic_payload(model, _SYSTEM_PROMPT, context)
        response = requests.post(url, headers=headers, json=payload, timeout=timeout)
        response.raise_for_status()
        blocks = response.json().get("content", [])
        return "\n".join(block.get("text", "") for block in blocks
                         if block.get("type") == "text")

    # OpenAI-compatible family (openai + custom endpoints)
    api_key = api_key or _secret("OPENAI_API_KEY" if provider == "openai" else "CUSTOM_AI_API_KEY")
    if provider == "openai":
        base_url = base_url or "https://api.openai.com/v1"
    else:
        base_url = base_url or _secret("CUSTOM_AI_BASE_URL")
    if not api_key or not base_url:
        raise RuntimeError(f"No API key/base URL configured for provider {provider!r}")
    url = f"{base_url.rstrip('/')}/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "content-type": "application/json"}
    payload = _openai_compatible_payload(model, _SYSTEM_PROMPT, context)
    response = requests.post(url, headers=headers, json=payload, timeout=timeout)
    response.raise_for_status()
    choices = response.json().get("choices", [])
    return choices[0]["message"]["content"] if choices else ""


def call_messages(provider: str, model: str, messages: list[dict[str, str]],
                  api_key: str | None = None, base_url: str | None = None,
                  timeout: float = REQUEST_TIMEOUT) -> str:
    """Send a raw message list (system included) to the provider."""
    import requests

    if provider == "anthropic":
        api_key = api_key or _secret("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError("No ANTHROPIC_API_KEY configured")
        system = next((m["content"] for m in messages if m["role"] == "system"), None)
        rest = [m for m in messages if m["role"] != "system"]
        url = f"{(base_url or 'https://api.anthropic.com').rstrip('/')}/v1/messages"
        headers = {"x-api-key": api_key, "anthropic-version": "2023-06-01",
                   "content-type": "application/json"}
        payload = {"model": model, "max_tokens": 1200, "messages": rest}
        if system:
            payload["system"] = system
        response = requests.post(url, headers=headers, json=payload, timeout=timeout)
        response.raise_for_status()
        blocks = response.json().get("content", [])
        return "\n".join(block.get("text", "") for block in blocks
                         if block.get("type") == "text")

    api_key = api_key or _secret(
        "OPENAI_API_KEY" if provider == "openai" else "CUSTOM_AI_API_KEY")
    if provider == "openai":
        base_url = base_url or "https://api.openai.com/v1"
    else:
        base_url = base_url or _secret("CUSTOM_AI_BASE_URL")
    if not api_key or not base_url:
        raise RuntimeError(f"No API key/base URL configured for provider {provider!r}")
    url = f"{base_url.rstrip('/')}/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "content-type": "application/json"}
    payload = {"model": model, "messages": messages, "temperature": 0.3}
    response = requests.post(url, headers=headers, json=payload, timeout=timeout)
    response.raise_for_status()
    choices = response.json().get("choices", [])
    return choices[0]["message"]["content"] if choices else ""


def rule_based_narrative(summary: dict[str, Any], insight: dict[str, Any] | None = None,
                         change: dict[str, Any] | None = None) -> str:
    """Deterministic offline report mirroring the LLM report's structure."""
    per_class = summary.get("per_class") or {}
    total = max(summary.get("tiles", 0), 1)
    tile_rows = summary.get("tile_rows", [])
    lines = ["## Scene overview",
             f"The model classified {total} tiles from "
             f"`{summary.get('raster', 'the AOI')}` using run `{summary.get('run')}` "
             f"({summary.get('model_name')})."]
    if per_class:
        dominant, count = max(per_class.items(), key=lambda item: item[1])
        lines.append(f"The dominant class is **{dominant}** ({count} tiles, "
                     f"{count / total:.0%} of the scene).")
    lines += ["", "## What the numbers say"]
    for name, count in sorted(per_class.items(), key=lambda item: -item[1]):
        lines.append(f"- {name}: {count} tiles ({count / total:.1%})")
    if tile_rows:
        confidences = [row["confidence"] for row in tile_rows]
        lines.append(f"- mean calibrated confidence {sum(confidences) / len(confidences):.3f} "
                     f"(min {min(confidences):.3f}, max {max(confidences):.3f})")
    flagged = [row for row in tile_rows if row.get("low_confidence")]
    lines += ["", "## Areas to verify"]
    if flagged:
        for row in flagged[:10]:
            lines.append(f"- tile ({row['col']},{row['row']}) predicted "
                         f"**{row['predicted_class']}** at {row['confidence']:.3f}")
    else:
        lines.append("- no tiles fell below the review threshold.")
    if insight:
        lines += ["", f"## Program notes — {insight.get('title', '')}"]
        lines += [f"- [{flag['level']}] {flag['message']}" for flag in insight.get("flags", [])]
        actions = insight.get("actions", [])
        if actions:
            lines.append(f"- follow-up for {actions[0]['class']}: "
                         f"{actions[0]['suggested_follow_up']}")
    if change:
        largest = change.get("largest_change")
        lines += ["", "## Change between dates"]
        if largest:
            lines.append(
                f"- largest share change: **{largest['class']}** "
                f"{largest['share_a']:.0%} → {largest['share_b']:.0%} "
                f"({largest['change_pp']:+.1f} pp)"
            )
        if not change.get("comparable_settings"):
            lines.append("- warning: the two runs used different tiling settings.")
    lines += ["", "## Caveats",
              "Predictions come from one fine-tuned checkpoint with proxy labels and a "
              "single seed; they are decision support, not measurements. Verify flagged "
              "tiles before acting."]
    return "\n".join(lines)
