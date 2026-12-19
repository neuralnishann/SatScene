"""Agentic local AI: an on-device LLM that inspects satellite analyses with tools.

Runs a Qwen-class model locally on Apple Silicon via MLX (``pip install
mlx-lm``), with model weights stored inside the project directory and
configured in ``configs/local_ai.yaml`` — no API calls, no data leaves the
Mac. The agent follows a strict JSON tool-calling protocol: it may query the
classification session (class mix, flagged tiles, per-program flags,
confidence statistics, two-date change) before writing its final markdown
report.

Design notes:

* The model never receives imagery — tools return aggregates and tile
  coordinates, exactly like the cloud advisor path.
* Tool calls are parsed with ``json.loads`` after stripping fences; malformed
  calls feed an error observation back so the model can recover.
* The loop is bounded (``agent_max_steps``) and every observation is truncated
  to keep the larger multimodal model context budget healthy.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator

import yaml

DEFAULT_CONFIG_PATH = "configs/local_ai.yaml"
_OBSERVATION_CHAR_BUDGET = 2600


# ------------------------------------------------------------------ config
def load_local_config(path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Read the project-local AI model configuration."""
    config_path = Path(path)
    if not config_path.is_file():
        return {
            "provider": "local_mlx",
            "model_type": "vlm",
            "model_path": "models/qwen2.5-vl-7b-instruct-4bit",
            "hf_repo": "mlx-community/Qwen2.5-VL-7B-Instruct-4bit",
            "max_tokens": 1500,
            "temperature": 0.3,
            "agent_max_steps": 5,
        }
    with config_path.open(encoding="utf-8") as fh:
        config = yaml.safe_load(fh) or {}
    config.setdefault("provider", "local_mlx")
    config.setdefault("model_type", "vlm")
    config.setdefault("model_path", "models/qwen2.5-vl-7b-instruct-4bit")
    config.setdefault("hf_repo", "mlx-community/Qwen2.5-VL-7B-Instruct-4bit")
    config.setdefault("max_tokens", 1200)
    config.setdefault("temperature", 0.3)
    config.setdefault("agent_max_steps", 5)
    return config


def save_local_config(config: dict[str, Any], path: str | Path = DEFAULT_CONFIG_PATH) -> Path:
    """Persist edited fields back to the project configuration file."""
    config_path = Path(path)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    with config_path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(config, fh, sort_keys=False)
    return config_path


def download_local_model(config: dict[str, Any],
                         progress: Callable[[int, int], None] | None = None) -> str:
    """Fetch the configured model repo into the project model path."""
    from huggingface_hub import snapshot_download

    destination = Path(config["model_path"])
    destination.mkdir(parents=True, exist_ok=True)
    return str(snapshot_download(config["hf_repo"], local_dir=destination,
                                 max_workers=2))


def model_status(config: dict[str, Any]) -> dict[str, Any]:
    """Install/model presence facts for the workbench UI (no weight loading)."""
    model_dir = Path(config["model_path"])
    weights = list(model_dir.glob("*.safetensors")) if model_dir.is_dir() else []
    runtime = None
    try:
        if config.get("model_type") == "vlm":
            import mlx_vlm  # noqa: F401

            runtime = "mlx-vlm (multimodal)"
        else:
            import mlx_lm  # noqa: F401

            runtime = "mlx-lm"
    except ImportError:
        runtime = None
    return {
        "runtime": runtime,
        "runtime_missing_hint": ("pip install mlx-vlm" if config.get("model_type") == "vlm"
                                 else "pip install mlx-lm"),
        "model_path": str(model_dir),
        "model_downloaded": bool(weights),
        "weight_files": [w.name for w in weights],
        "size_mb": round(sum(w.stat().st_size for w in weights) / 1e6, 1),
        "hf_repo": config.get("hf_repo"),
    }


def download_model(config: dict[str, Any], progress: Callable[[int, int], None] | None = None) -> str:
    """Fetch the configured Hugging Face repo into the project model path."""
    from huggingface_hub import snapshot_download

    destination = Path(config["model_path"])
    destination.mkdir(parents=True, exist_ok=True)
    path = snapshot_download(
        config["hf_repo"], local_dir=destination, max_workers=2,
    )
    return str(path)


# ------------------------------------------------------------------ runner
def _chunk_text(response: Any) -> str:
    """Text carried by one streamed chunk (mlx-lm and mlx-vlm result objects)."""
    return str(getattr(response, "text", response) or "")


class MlxWorker:
    """Single dedicated thread that owns every MLX model operation.

    MLX GPU streams are thread-local: a model loaded (or used) on one thread
    cannot be touched from another ("There is no Stream(gpu, ...) in current
    thread"). Web servers and UI toolkits run handlers on varying threads, so
    each model must live on ONE persistent thread; a worker is that thread.
    """

    def __init__(self, name: str = "mlx-worker") -> None:
        import queue as _queue
        import threading as _threading

        self._queue: "_queue.Queue[tuple[Callable[[], Any], Any]]" = _queue.Queue()
        self._thread = _threading.Thread(target=self._loop, daemon=True, name=name)
        self._pending = 0
        self._pending_lock = _threading.Lock()
        self._thread.start()

    def _loop(self) -> None:
        while True:
            fn, future = self._queue.get()
            try:
                future.set_result(fn())
            except BaseException as error:  # surfaced to the awaiting caller
                future.set_exception(error)
            finally:
                with self._pending_lock:
                    self._pending -= 1

    @property
    def busy(self) -> bool:
        """True while a job is running on, or waiting for, the model thread."""
        with self._pending_lock:
            return self._pending > 0

    def submit(self, fn: Callable[[], Any]) -> "concurrent.futures.Future":
        """Queue ``fn`` on the worker thread; returns a future for its result."""
        import concurrent.futures

        future: "concurrent.futures.Future" = concurrent.futures.Future()
        with self._pending_lock:
            self._pending += 1
        self._queue.put((fn, future))
        return future

    def run(self, fn: Callable[[], Any], timeout: float | None = 900.0) -> Any:
        """Run ``fn`` on the worker thread and wait for its result."""
        return self.submit(fn).result(timeout=timeout)

    def stream(self, factory: Callable[[], Iterator[Any]]) -> Iterator[Any]:
        """Run a GENERATOR on the worker thread and yield its items here.

        The job starts on first iteration. Items cross a queue, so the caller
        sees every chunk as it is produced. When the consumer stops early the
        job is flagged and ends before its next chunk instead of occupying the
        single model thread.
        """
        import queue as _queue
        import threading as _threading

        items: "_queue.Queue[tuple[str, Any]]" = _queue.Queue()  # jobs are token-bounded
        released = _threading.Event()

        def job() -> None:
            try:
                for item in factory():
                    if released.is_set():
                        break
                    items.put(("item", item))
                items.put(("end", None))
            except BaseException as error:
                items.put(("error", error))

        self.submit(job)
        try:
            while True:
                kind, item = items.get()
                if kind == "item":
                    yield item
                elif kind == "end":
                    return
                else:
                    raise item
        finally:
            released.set()


class LocalModelRunner:
    """Local model runner: text chat with mlx-lm, vision Q&A with mlx-vlm.

    ``model_type: "vlm"`` loads a Qwen2.5-VL checkpoint through mlx-vlm so
    the same agent can look at images (tiles, uploaded rasters, detection
    results); ``model_type: "text"`` keeps the original mlx-lm path. Both
    stream: :meth:`stream_chat` yields text as it is generated and
    :meth:`chat` is the same generation joined into one string.
    """

    def __init__(self, config: dict[str, Any]):
        model_path = Path(config["model_path"])
        if not list(model_path.glob("*.safetensors") if model_path.is_dir() else []):
            raise RuntimeError(
                f"No model weights at {model_path}; download the model first "
                f"(hf_repo: {config.get('hf_repo')})."
            )
        self.config = {**config, "model_type": config.get("model_type", "text")}
        self.model_type = self.config["model_type"]
        if self.model_type == "vlm":
            self._load_vlm(model_path)
        else:
            self._load_text(model_path)

    def _load_vlm(self, model_path: Path) -> None:
        try:
            from mlx_vlm import load
        except ImportError as error:
            raise RuntimeError(
                "mlx-vlm is not installed; run `pip install mlx-vlm` to use "
                "the multimodal agent on this Mac."
            ) from error
        loaded = load(str(model_path))
        # mlx-vlm >= 0.8 returns (model, processor); older versions add more.
        self.model, self.processor = loaded[0], loaded[1]
        self.generation_kwargs = {
            "max_tokens": int(self.config.get("max_tokens", 1500)),
            "temperature": float(self.config.get("temperature", 0.3)),
        }

    def _load_text(self, model_path: Path) -> None:
        try:
            from mlx_lm import load
        except ImportError as error:
            raise RuntimeError(
                "mlx-lm is not installed; run `pip install mlx-lm` to use the "
                "local agentic analyst on this Mac."
            ) from error
        self.model, self.tokenizer = load(str(model_path))
        # mlx-lm >= 0.25 routes temperature through a sampler object.
        from mlx_lm.sample_utils import make_sampler

        self.sampler = make_sampler(temp=float(self.config.get("temperature", 0.3)))
        self.generation_kwargs = {
            "max_tokens": int(self.config.get("max_tokens", 1500)),
            "sampler": self.sampler,
        }

    def _generation_kwargs(self, max_tokens: int | None) -> dict[str, Any]:
        kwargs = dict(self.generation_kwargs)
        if max_tokens:
            kwargs["max_tokens"] = int(max_tokens)
        return kwargs

    def chat(self, messages: list[dict[str, str]],
             images: list[str] | None = None,
             max_tokens: int | None = None) -> str:
        """Blocking completion: the streamed chunks joined into one string."""
        return "".join(self.stream_chat(messages, images=images, max_tokens=max_tokens))

    def stream_chat(self, messages: list[dict[str, str]],
                    images: list[str] | None = None,
                    max_tokens: int | None = None,
                    cancel: Any = None) -> Iterator[str]:
        """Yield text chunks as the model generates them.

        Must run on the thread that owns the model (see :class:`MlxWorker`).
        ``images`` are file paths for the vision model; ``cancel`` (a
        ``threading.Event``) stops generation early.
        """
        if self.model_type == "vlm":
            yield from self._stream_vlm(messages, images, max_tokens, cancel)
        else:
            yield from self._stream_text(messages, max_tokens, cancel)

    def _stream_text(self, messages: list[dict[str, str]],
                     max_tokens: int | None, cancel: Any) -> Iterator[str]:
        from mlx_lm import stream_generate

        prompt = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False,
        )
        for response in stream_generate(
            self.model, self.tokenizer, prompt=prompt, verbose=False,
            **self._generation_kwargs(max_tokens),
        ):
            if cancel is not None and cancel.is_set():
                return
            text = _chunk_text(response)
            if text:
                yield text

    def _stream_vlm(self, messages: list[dict[str, str]],
                    images: list[str] | None, max_tokens: int | None,
                    cancel: Any) -> Iterator[str]:
        from mlx_vlm import stream_generate
        from mlx_vlm.prompt_utils import apply_chat_template

        image_paths = [str(path) for path in (images or [])]
        # The model's own chat template frames every role (the system
        # instruction and the conversation turns included) and places the
        # image tokens in the last user message.
        formatted = apply_chat_template(
            self.processor, self.model.config, messages,
            num_images=len(image_paths),
        )
        for response in stream_generate(
            self.model, self.processor, formatted,
            image=image_paths or None, verbose=False,
            **self._generation_kwargs(max_tokens),
        ):
            if cancel is not None and cancel.is_set():
                return
            text = _chunk_text(response)
            if text:
                yield text

    def ask_about_image(self, question: str, image_path: str | Path,
                        context: str | None = None,
                        max_tokens: int | None = None) -> str:
        """Visual Q&A: the model looks at one image and answers."""
        prompt = (f"{context}\n\n" if context else "") + str(question)
        return self.chat([{"role": "user", "content": prompt}],
                         images=[str(image_path)], max_tokens=max_tokens)


# ------------------------------------------------------------------ toolkit
@dataclass
class Tool:
    name: str
    description: str
    args_schema: str
    fn: Callable[[dict[str, Any]], Any]


@dataclass
class AnalysisToolkit:
    """Query tools the local agent may call against one analysis session.

    Beyond session aggregates, the toolkit exposes the run's recorded
    artifacts (recipe, per-class validation/test performance, confusions,
    training history, cross-run comparison, dataset audit, McNemar pairs)
    and the saved project sessions, so the agent can answer overview and
    "any kind of analysis" questions with recorded numbers.
    """

    summary: dict[str, Any]
    change: dict[str, Any] | None = None
    insight_cache: dict[str, dict[str, Any]] = field(default_factory=dict)
    observation_budget: int = _OBSERVATION_CHAR_BUDGET
    runs_dir: str = "runs"
    project_path: str | None = None
    vision_fn: Callable[[str, str], str] | None = None
    """Optional visual Q&A callback: (question, image_path) -> answer."""
    image_classifier_fn: Callable[[str], dict[str, Any]] | None = None
    """Optional selected scene classifier: image path -> compact prediction."""

    _vision_cache: dict[tuple[str, str], str] = field(default_factory=dict)

    def _trim(self, payload: Any, budget: int | None = None) -> str:
        limit = budget or self.observation_budget
        text = json.dumps(payload, indent=1, default=str)
        if len(text) > limit:
            text = text[:limit] + "\n… (truncated)"
        return text

    @staticmethod
    def _row_label(row: dict[str, Any]) -> str:
        """Label of one item: its file name, or tile (col,row) for rasters.

        Studio upload names carry a millisecond uniqueness prefix
        (``1743..._tile.jpg``) that is stripped for display.
        """
        image = row.get("image")
        if image:
            name = Path(str(image)).name
            return re.sub(r"^\d{10,}_", "", name)
        return f"({row.get('col')},{row.get('row')})"

    def tool_verify_candidates(self, args: dict) -> dict[str, Any]:
        """ONLY the items an analyst should verify, already sorted.

        Flagged (low-confidence) items first, then the remainder by
        confidence ascending — the answer cannot invert the semantics when
        the data itself names the verification candidates.
        """
        limit = int(args.get("limit", 8))
        rows = sorted(self.summary.get("tile_rows", []),
                      key=lambda row: row.get("confidence", 1.0))
        flagged = [row for row in rows if row.get("low_confidence")]
        candidates = flagged if flagged else rows[:limit]
        return {
            "verification_rule": "verify these items, in this order",
            "candidates": [
                {"item": self._row_label(r),
                 "class": r["predicted_class"],
                 "confidence": round(r["confidence"], 3),
                 "flagged": bool(r.get("low_confidence")),
                 "center_xy": [r["center_x"], r["center_y"]]
                 if "center_x" in r and "center_y" in r else None,
                 "crs": r.get("crs") or self.summary.get("crs"),
                 "top_alternatives": [
                     {"class": name, "score": round(float(score), 3)}
                     for name, score in (r.get("top_k") or [])[:3]
                 ]}
                for r in candidates[:limit]
            ],
        }

    def tool_evaluation_metrics(self, _args: dict) -> dict[str, Any]:
        """Accuracy of the current analysis when its items carry true labels.

        Uploaded imagery has no reference labels; evaluations of the labeled
        dataset splits do, and then accuracy, per-class accuracy and the top
        confusions of exactly this evaluation are reported.
        """
        rows = [row for row in self.summary.get("tile_rows", [])
                if row.get("true_class")]
        if not rows:
            return {"available": False,
                    "note": "the current analysis has no reference labels "
                            "(uploaded imagery without ground truth)"}
        per_class: dict[str, list[int]] = {}
        confusions: dict[str, int] = {}
        for row in rows:
            truth = str(row["true_class"])
            bucket = per_class.setdefault(truth, [0, 0])
            bucket[1] += 1
            if row["predicted_class"] == truth:
                bucket[0] += 1
            else:
                pair = f"{truth} -> {row['predicted_class']}"
                confusions[pair] = confusions.get(pair, 0) + 1
        correct = sum(bucket[0] for bucket in per_class.values())
        return {
            "available": True,
            "n": len(rows),
            "correct": correct,
            "accuracy": round(correct / len(rows), 4),
            "accuracy_scope": "this labeled evaluation only; not unlabeled imagery",
            "per_class_accuracy": {
                name: {"correct": bucket[0], "total": bucket[1],
                       "accuracy": round(bucket[0] / bucket[1], 3)}
                for name, bucket in sorted(
                    per_class.items(), key=lambda kv: kv[1][0] / kv[1][1])
            },
            "top_confusions": [
                {"true": pair.split(" -> ")[0], "predicted_as": pair.split(" -> ")[1],
                 "count": count}
                for pair, count in sorted(confusions.items(),
                                          key=lambda kv: -kv[1])[:8]
            ],
        }

    def tool_class_mix(self, _args: dict) -> str:
        counts = self.summary.get("per_class", {})
        total = max(self.summary.get("tiles", 1), 1)
        return ({
            "n_tiles": self.summary.get("tiles"),
            "per_class": {
                name: {"tiles": count, "share": round(count / total, 4)}
                for name, count in sorted(counts.items(), key=lambda kv: -kv[1])
            },
            "share_denominator": "tile predictions; not land area",
            "overlapping_tiles": bool(
                isinstance(self.summary.get("tile_size"), int)
                and isinstance(self.summary.get("stride"), int)
                and self.summary["stride"] < self.summary["tile_size"]),
        })

    def tool_tile_details(self, args: dict) -> str:
        class_filter = args.get("class")
        limit = max(1, min(24, int(args.get("limit", 12))))
        rows = self.summary.get("tile_rows", [])
        if class_filter:
            rows = [row for row in rows if row["predicted_class"] == class_filter]
        rows = sorted(rows, key=lambda row: row.get("confidence", 1.0))[:limit]
        return [{
            "item": self._row_label(row),
            "tile_window_px": {key: row[key] for key in ("col", "row", "width", "height")
                               if key in row},
            "predicted_class": row["predicted_class"],
            "confidence_score": round(float(row["confidence"]), 3),
            "low_confidence_flag": bool(row.get("low_confidence")),
            "center_xy": [row["center_x"], row["center_y"]]
            if "center_x" in row and "center_y" in row else None,
            "coordinate_reference_system": row.get("crs") or self.summary.get("crs"),
            "top_alternatives": [
                {"class": name, "score": round(float(score), 3)}
                for name, score in (row.get("top_k") or [])[:3]
            ],
        } for row in rows]

    def tool_spatial_context(self, _args: dict) -> dict[str, Any]:
        """Spatial metadata with explicit CRS and safe coordinate semantics."""
        summary = self.summary
        crs_text = summary.get("crs")
        crs_kind, units = None, None
        if crs_text:
            try:
                from rasterio.crs import CRS

                crs = CRS.from_user_input(crs_text)
                crs_kind = "geographic" if crs.is_geographic else (
                    "projected" if crs.is_projected else "other")
                units = sorted({axis.unit_name for axis in crs.axis_info
                                if axis.unit_name})
            except Exception:
                crs_kind = "unknown"
        raw_bounds = summary.get("bounds")
        if raw_bounds is None:
            raw_bounds = (summary.get("provenance") or {}).get("bounds")
        extent = None
        if isinstance(raw_bounds, (list, tuple)) and len(raw_bounds) == 4:
            extent = {
                "minimum_x": raw_bounds[0], "minimum_y": raw_bounds[1],
                "maximum_x": raw_bounds[2], "maximum_y": raw_bounds[3],
                "coordinate_reference_system": crs_text,
            }
        rows = summary.get("tile_rows") or []
        example_center = None
        if rows and "center_x" in rows[0] and "center_y" in rows[0]:
            example_center = {
                "x": rows[0]["center_x"], "y": rows[0]["center_y"],
                "coordinate_reference_system": rows[0].get("crs") or crs_text,
            }
        tile_size, stride = summary.get("tile_size"), summary.get("stride")
        return {
            "source": summary.get("raster") or summary.get("raster_label"),
            "location": summary.get("location"),
            "coordinate_reference_system": crs_text,
            "crs_kind": crs_kind,
            "coordinate_units": units,
            "extent_in_source_crs": extent,
            "raster_dimensions_pixels": [summary.get("width"), summary.get("height")]
            if summary.get("width") is not None and summary.get("height") is not None else None,
            "pixel_size_in_crs_units": summary.get("resolution"),
            "tile_grid": {
                "tile_count": summary.get("tiles"),
                "window_size_pixels": tile_size,
                "stride_pixels": stride,
                "overlap_pixels": max(0, tile_size - stride)
                if isinstance(tile_size, int) and isinstance(stride, int) else None,
            },
            "example_tile_center": example_center,
            "interpretation_limits": [
                "Coordinates are x,y in the stated CRS; do not call them longitude/latitude unless the CRS is geographic.",
                "Class counts are counts of tile predictions, not land-area percentages.",
                "Each tile gets one scene label; the class map paints that label over the tile and is not pixel-level segmentation.",
            ],
        }

    def tool_class_guide(self, args: dict) -> dict[str, Any]:
        """Explain dataset labels without presenting them as observed ground truth."""
        from .knowledge import lookup

        requested = args.get("class")
        names = ([str(requested)] if requested else
                 list(self.summary.get("class_names") or self.summary.get("per_class", {})))
        if not names:
            return {"available": False, "note": "No class list is available in this session."}
        return {
            "label_source": "dataset class vocabulary and curated domain notes",
            "class_notes": [
                {"class": name, "category": lookup(name)[0],
                 "possible_follow_up": lookup(name)[1]}
                for name in names[:14]
            ],
            "caveat": "These notes explain label names; they do not prove that a tile contains the class or that a suggested indicator was measured.",
        }

    def tool_confidence_stats(self, _args: dict) -> str:
        rows = self.summary.get("tile_rows", [])
        confidences = [row["confidence"] for row in rows]
        flagged = sum(bool(row.get("low_confidence")) for row in rows)
        return ({
            "n": len(rows),
            "mean": round(sum(confidences) / len(confidences), 4) if confidences else None,
            "min": round(min(confidences), 4) if confidences else None,
            "max": round(max(confidences), 4) if confidences else None,
            "flagged_below_threshold": flagged,
            "interpretation": "Confidence is a model score, not measured accuracy or certainty.",
        })

    def tool_program_flags(self, args: dict) -> str:
        from .usecases import USE_CASES, build_insight

        program = args.get("program")
        if program not in USE_CASES:
            return ({"error": f"unknown program {program!r}",
                               "available": sorted(USE_CASES)})
        if program not in self.insight_cache:
            self.insight_cache[program] = build_insight(self.summary["tile_rows"], program)
        return (self.insight_cache[program])

    def tool_change(self, _args: dict) -> str:
        if not self.change:
            return ({"change_available": False})
        return (self.change)

    # ---------------------------------------------------- run artifact tools
    def _run_dir(self) -> Path:
        name = self.summary.get("run")
        return Path(self.runs_dir) / str(name) if name else Path(self.runs_dir)

    def _read_json(self, path: Path) -> Any | None:
        try:
            with path.open(encoding="utf-8") as fh:
                return json.load(fh)
        except (OSError, json.JSONDecodeError):
            return None

    def tool_overview(self, _args: dict) -> str:
        """Everything needed for an overview answer, in one observation."""
        summary = self.summary
        total = max(summary.get("tiles", 1), 1)
        counts = summary.get("per_class", {})
        rows = summary.get("tile_rows", [])
        confidences = [row["confidence"] for row in rows]
        flagged = sum(bool(row.get("low_confidence")) for row in rows)
        overview = {
            "session": {
                "run": summary.get("run"),
                "model_name": summary.get("model_name"),
                "crs": summary.get("crs"),
                "raster": summary.get("raster"),
                "n_tiles": summary.get("tiles"),
                "tile_size": summary.get("tile_size"),
                "stride": summary.get("stride"),
            },
            "class_mix": {
                name: {"tiles": count, "share": round(count / total, 4)}
                for name, count in sorted(counts.items(), key=lambda kv: -kv[1])
            },
            "confidence": {
                "mean": round(sum(confidences) / len(confidences), 4) if confidences else None,
                "min": round(min(confidences), 4) if confidences else None,
                "max": round(max(confidences), 4) if confidences else None,
                "flagged": flagged,
            },
            "change_available": bool(self.change),
        }
        record = self._record()
        if record and "error" not in record:
            overview["run_recipe"] = record.get("config")
            overview["run_validation"] = record.get("validation")
        return (overview)

    def _record(self) -> dict[str, Any] | None:
        try:
            from .registry import inspect_run

            return inspect_run(self._run_dir())
        except Exception:
            return None

    def tool_run_recipe(self, _args: dict) -> str:
        record = self._record()
        if not record:
            return ({"error": f"run folder not found: {self._run_dir()}"})
        return ({
            "model": record.get("model_name"),
            "input_px": record.get("img_size"),
            "num_classes": record.get("num_classes"),
            "recipe": record.get("config"),
            "validation": record.get("validation"),
            "calibration_temperature": record.get("calibration_temperature"),
        })

    def tool_per_class_performance(self, _args: dict) -> str:
        result: dict[str, Any] = {}
        validation = self._read_json(self._run_dir() / "validation" / "metrics.json")
        if validation and validation.get("per_class"):
            result["validation"] = {
                name: {
                    "precision": round(values.get("precision", 0), 3),
                    "recall": round(values.get("recall", 0), 3),
                    "f1": round(values.get("f1-score", 0), 3),
                    "support": values.get("support"),
                }
                for name, values in validation["per_class"].items()
            }
        test_counts = self._read_json(
            Path(self.runs_dir) / "comparison" / "test_diagnostics"
            / str(self.summary.get("run")) / "confusion_counts.csv")
        if test_counts is None:
            result["test"] = {"error": "test diagnostics not found for this run"}
        else:
            import csv as _csv

            with open(Path(self.runs_dir) / "comparison" / "test_diagnostics"
                      / str(self.summary.get("run")) / "confusion_counts.csv",
                      encoding="utf-8") as fh:
                rows = list(_csv.reader(fh))
            classes, matrix = rows[0], [[int(v) for v in r] for r in rows[1:]]
            per_class = {}
            for index, name in enumerate(classes):
                tp = matrix[index][index]
                support = sum(matrix[index])
                predicted = sum(matrix[r][index] for r in range(len(classes)))
                precision = tp / predicted if predicted else 0.0
                recall = tp / support if support else 0.0
                f1 = (2 * precision * recall / (precision + recall)
                      if precision + recall else 0.0)
                per_class[name] = {"f1": round(f1, 3), "support": support}
            result["test"] = per_class
        return (result)

    def tool_class_confusion(self, args: dict) -> str:
        class_name = args.get("class")
        if not class_name:
            return ({"error": 'args must include {"class": "<name>"}'})
        path = (Path(self.runs_dir) / "comparison" / "test_diagnostics"
                / str(self.summary.get("run")) / "confusion_counts.csv")
        if not path.is_file():
            return ({"error": f"confusion counts not found at {path}"})
        import csv as _csv

        with path.open(encoding="utf-8") as fh:
            rows = list(_csv.reader(fh))
        classes, matrix = rows[0], [[int(v) for v in r] for r in rows[1:]]
        if class_name not in classes:
            return ({"error": f"unknown class {class_name!r}",
                               "available": classes})
        index = classes.index(class_name)
        support = sum(matrix[index])
        wrong = [(classes[j], matrix[index][j]) for j in range(len(classes))
                 if j != index and matrix[index][j] > 0]
        wrong.sort(key=lambda item: -item[1])
        return ({
            "true_class": class_name,
            "support": support,
            "correct": matrix[index][index],
            "confused_with": wrong[:5],
        })

    def tool_compare_runs(self, _args: dict) -> str:
        try:
            from .registry import list_models

            records = list_models(self.runs_dir)
        except Exception as error:
            return ({"error": str(error)})
        comparison = []
        for record in records:
            if "error" in record or not record.get("validation"):
                continue
            comparison.append({
                "run": record["name"],
                "model": record["model_name"],
                "input_px": record["img_size"],
                "validation": record["validation"],
            })
        return (comparison)

    def tool_training_history(self, _args: dict) -> str:
        history = self._read_json(self._run_dir() / "training" / "history.json")
        if not history:
            return ({"error": "training history not found for this run"})
        rows = history.get("history") or []
        first, last = rows[0], rows[-1]
        return ({
            "best_epoch": history.get("best_epoch"),
            "best_score": round(history.get("best_score", 0), 4),
            "selection_metric": history.get("selection_metric"),
            "epochs_completed": history.get("epochs_completed"),
            "stopped_early": history.get("stopped_early"),
            "seconds": round(history.get("seconds", 0), 1),
            "train_loss_first": round(first.get("train_loss", 0), 4),
            "train_loss_last": round(last.get("train_loss", 0), 4),
            "val_macro_f1_trajectory": [round(r.get("val_macro_f1", 0), 3)
                                        for r in rows[-6:]],
        })

    def tool_dataset_audit(self, _args: dict) -> str:
        audit = self._read_json(Path(self.runs_dir) / "comparison"
                                / "dataset_audit" / "summary.json")
        if not audit:
            return ({"error": "dataset audit not found"})
        compact = {}
        for split, info in audit.get("splits", {}).items():
            compact[split] = {
                "images": info.get("n_images"),
                "imbalance_ratio": round(info.get("imbalance_ratio", 0), 2),
                "top_classes": dict(sorted(
                    (info.get("class_counts") or {}).items(),
                    key=lambda kv: -kv[1])[:4]),
            }
        return ({"splits": compact,
                           "exact_duplicate_groups": audit.get("exact_duplicate_groups")})

    def tool_mcnemar_pairs(self, _args: dict) -> str:
        pairs = self._read_json(Path(self.runs_dir) / "comparison"
                                / "test_diagnostics" / "mcnemar_exploratory.json")
        if not pairs:
            return ({"error": "McNemar comparisons not found"})
        return ([
            {"a": pair.get("model_a"), "b": pair.get("model_b"),
             "a_only_correct": pair.get("a_only_correct"),
             "b_only_correct": pair.get("b_only_correct"),
             "p_value": pair.get("p_value")}
            for pair in pairs
        ])

    def tool_project_sessions(self, _args: dict) -> str:
        if not self.project_path:
            return ({"project_available": False})
        from .project import SceneProject

        path = Path(self.project_path)
        if not path.is_file():
            return ({"project_available": False,
                               "path": str(path)})
        with SceneProject(path, create=False) as project:
            info = project.info()
            return ({
                "project_available": True,
                "counts": info["counts"],
                "runs": info["runs"],
                "class_counts": project.class_counts(),
                "corrections": project.correction_counts(),
                "retraining_manifest_size": len(project.retraining_manifest()),
            })

    def tool_visual_inspection(self, args: dict) -> str:
        """Look at an image with the multimodal model (VLM sessions only)."""
        if not self.vision_fn:
            return json.dumps({"error": "visual inspection requires the "
                                        "multimodal (vlm) agent model"})
        image_path = args.get("image_path")
        question = args.get("question", "Describe this satellite image: land "
                                        "cover, visible structures, and "
                                        "anything notable for scene analysis.")
        if not image_path:
            return json.dumps({"error": "args must include image_path"})
        key = (str(image_path), str(question))
        if key not in self._vision_cache:
            self._vision_cache[key] = self.vision_fn(str(question),
                                                     str(image_path))
        return {"image": str(image_path),
                "question": str(question),
                "observation": self._vision_cache[key]}

    def as_list(self) -> list[Tool]:
        return [
            Tool("overview",
                 "One-observation overview: session provenance, class mix, "
                 "confidence stats, flag count, run recipe, validation metrics.",
                 "{}", self.tool_overview),
            Tool("class_mix", "Tile counts and share for every predicted class.", "{}",
                 self.tool_class_mix),
            Tool("spatial_context",
                 "Current raster CRS, extent, pixel size, tile size/stride, overlap, and example tile coordinates. Coordinates are always labeled with their CRS.",
                 "{}", self.tool_spatial_context),
            Tool("class_guide",
                 "Explain the dataset scene-class labels using curated class notes. These definitions are not evidence about the current pixels.",
                 '{"class": "Forest"}', self.tool_class_guide),
            Tool("tile_details",
                 "Per-tile rows for one class (or all), sorted least confident first.",
                 '{"class": "Forest", "limit": 12}',
                 self.tool_tile_details),
            Tool("verify_candidates",
                 "The exact tiles an analyst should verify (flagged and "
                 "lowest-confidence, pre-sorted) with their classes.",
                 "{}", self.tool_verify_candidates),
            Tool("confidence_stats", "Aggregate confidence statistics and flag count.",
                 "{}", self.tool_confidence_stats),
            Tool("program_flags",
                 "Advisory flag rules for a monitoring program (coastal_hydro, "
                 "urban_infrastructure, agriculture_vegetation, hazard).",
                 '{"program": "coastal_hydro"}', self.tool_program_flags),
            Tool("change", "Two-date class-share comparison when available.", "{}",
                 self.tool_change),
            Tool("run_recipe",
                 "How this run was trained: optimizer settings, augmentation, "
                 "validation metrics, calibration temperature.",
                 "{}", self.tool_run_recipe),
            Tool("per_class_performance",
                 "Per-class precision/recall/F1 and support, validation and test.",
                 "{}", self.tool_per_class_performance),
            Tool("class_confusion",
                 "For one true class: support, correct count, top confused-with classes.",
                 '{"class": "River"}', self.tool_class_confusion),
            Tool("compare_runs",
                 "Validation metrics of every recorded run in the project.",
                 "{}", self.tool_compare_runs),
            Tool("training_history",
                 "Epoch history summary: best epoch, losses, early stopping, duration.",
                 "{}", self.tool_training_history),
            Tool("dataset_audit",
                 "Dataset split statistics: class counts, imbalance ratios, duplicates.",
                 "{}", self.tool_dataset_audit),
            Tool("mcnemar_pairs",
                 "Paired exact McNemar comparisons between the three recorded runs.",
                 "{}", self.tool_mcnemar_pairs),
            Tool("project_sessions",
                 "Saved .satproj session: prediction counts, corrections, manifest.",
                 "{}", self.tool_project_sessions),
            Tool("visual_inspection",
                 "Look at an image file with the multimodal model: land cover, "
                 "structures, notable features. Requires image_path on disk.",
                 '{"image_path": "path/to/tile.jpg", "question": "What is visible?"}',
                 self.tool_visual_inspection),
            Tool("evaluation_metrics",
                 "Accuracy of the current labeled evaluation: overall accuracy, "
                 "per-class accuracy (weakest first) and top confusions.",
                 "{}", self.tool_evaluation_metrics),
        ]

    def call(self, name: str, args: dict[str, Any]) -> Any:
        """Execute a tool and return the RAW payload (never truncated).

        Programmatic callers (prefetch, exports) must use this; the trimmed
        string form is only for feeding the model.
        """
        for tool in self.as_list():
            if tool.name == name:
                try:
                    return tool.fn(args)
                except Exception as error:
                    return {"error": f"{type(error).__name__}: {error}"}
        return {"error": f"unknown tool {name!r}",
                "available": [t.name for t in self.as_list()]}

    def dispatch(self, name: str, args: dict[str, Any]) -> str:
        """Model-facing form: raw payload serialized and trimmed to budget."""
        return self._trim(self.call(name, args))


# -------------------------------------------------------------- agent loop
_TOOL_INSTRUCTION = """You are SatScene's on-device satellite-analysis agent.

You can call tools to inspect the classification session before answering.
Reply with EXACTLY ONE JSON object per turn, either a tool call:
{"tool": "<name>", "args": {...}}
or, when you have enough evidence, the final report:
{"final": "<markdown report with sections '## Scene overview', '## What the numbers say', '## Areas to verify', '## Suggested next steps', '## Caveats'>"}

Available tools:
{tools}

Rules: be quantitative; never invent numbers or classes; predictions come from
proxy labels with one training seed, so avoid decisive ranking claims; keep the
final report under 600 words."""


def _extract_json(text: str) -> dict[str, Any] | None:
    """Pull the first JSON object out of a model reply (fences tolerated)."""
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    candidates = [fenced.group(1) if fenced else None, text.strip()]
    for candidate in candidates:
        if not candidate:
            continue
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", candidate, re.DOTALL)
            if match:
                try:
                    parsed = json.loads(match.group(0))
                    if isinstance(parsed, dict):
                        return parsed
                except json.JSONDecodeError:
                    continue
    return None


def _extract_tool_call(text: str) -> dict[str, Any] | None:
    """Find an embedded ``{"tool": ...}`` call inside a prose reply.

    Small models often write commentary and then append the tool JSON; a scan
    of balanced-flat candidates recovers the call even then.
    """
    for candidate in re.findall(r"\{[^{}]*\}", text, re.DOTALL):
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict) and "tool" in parsed:
            return parsed
    return None


def _extract_final_field(text: str, field: str = "final") -> str | None:
    """Recover the payload of a ``{"<field>": "..."}`` envelope.

    Small models emit markdown inside the JSON string without escaping line
    breaks or inner quotes, which defeats strict ``json.loads``; a greedy
    field extraction handles those envelope shapes (including stray
    parentheses some models append).
    """
    marker = f'"{field}"'
    start = text.find(marker)
    if start < 0:
        return None
    rest = text[start + len(marker):]
    colon = rest.find(":")
    if colon < 0:
        return None
    value = rest[colon + 1:].strip()
    if value.startswith('"'):
        value = value[1:]
    value = re.sub(r'"\s*\}\s*$', "", value).rstrip()
    if value.endswith(")") and value.count("(") < value.count(")"):
        value = value[:-1].rstrip()
    return value or None


_DEEP_REPORT_INSTRUCTION = (
    "You are SatScene's satellite-analysis agent. You receive the full "
    "recorded data of one classification session (class mix, confidence, "
    "flagged tiles, run recipe, validation metrics, dataset audit). Write a "
    "thorough markdown analysis report with sections: '## Scene overview', "
    "'## What the numbers say', '## Model & training', '## Areas to verify', "
    "'## Suggested next steps', '## Caveats'. Be quantitative, use ONLY the "
    "provided numbers, never repeat raw JSON, hedge ranking claims (proxy "
    "labels, one seed), and keep it under 450 words. Lead each section with "
    "its conclusion.")


def deep_report(runner: LocalModelRunner, toolkit: AnalysisToolkit) -> dict[str, Any]:
    """Full-session analysis composed from a deterministic tool fetch.

    Used for multimodal models (which are unreliable at JSON tool loops) and
    as the guaranteed-quality path for deep analysis requests: all core tools
    run first, then the model writes the report from their raw payloads.
    """
    prefetch = [("overview", {}), ("confidence_stats", {}),
                ("run_recipe", {}), ("per_class_performance", {}),
                ("dataset_audit", {}), ("change", {})]
    fetched: dict[str, Any] = {}
    trace = []
    for name, args in prefetch:
        payload = toolkit.call(name, args)
        fetched[name] = payload
        trace.append({"tool": name, "prefetched": True})
    data_blob = toolkit._trim(fetched, budget=4200)
    prompt = (f"Recorded session data:\n{data_blob}\n\n"
              "Write the analysis report now.")
    reply = runner.chat([
        {"role": "system", "content": _DEEP_REPORT_INSTRUCTION},
        {"role": "user", "content": prompt},
    ])
    report = (_extract_final_field(reply, "answer")
              or _extract_final_field(reply, "final")
              or reply.strip())
    return {"report": report, "trace": trace,
            "steps_used": len(trace), "fallback": False}


def run_agent(runner: LocalModelRunner, toolkit: AnalysisToolkit,
              max_steps: int | None = None) -> dict[str, Any]:
    """Bounded tool-calling loop; returns the report and the decision trace.

    Each step gives the model one turn; tool calls are executed and their
    observations appended to the transcript until the model emits
    ``{"final": ...}`` or the step budget is exhausted (then a fallback
    rule-based report is returned so the UI always has content).
    """
    from .advisor import rule_based_narrative

    max_steps = int(max_steps or runner.config.get("agent_max_steps", 5))
    tool_lines = "\n".join(
        f'- {tool.name}: {tool.description} args example: {tool.args_schema}'
        for tool in toolkit.as_list()
    )
    # Plain replace (not .format): the template embeds literal JSON braces.
    system = _TOOL_INSTRUCTION.replace("{tools}", tool_lines)
    messages: list[dict[str, str]] = [
        {"role": "system", "content": system},
        {"role": "user", "content":
            "Session provenance: "
            f"{json.dumps({k: toolkit.summary.get(k) for k in ('run', 'model_name', 'crs', 'tiles')})}. "
            "Begin by calling the tools you need, then produce the final report."},
    ]

    trace: list[dict[str, Any]] = []
    seen_calls: set[tuple[str, str]] = set()
    for step in range(1, max_steps + 1):
        if step == max_steps:
            # Reserve the last step for the report: forbid further tool calls
            # so small models actually terminate instead of exploring forever.
            messages.append({"role": "user", "content":
                             "Final step: do NOT call any more tools. Reply now with "
                             'the single JSON object {"final": "<your full markdown '
                             'report>"} based on the evidence you have collected.'})
        reply = runner.chat(messages)
        parsed = _extract_json(reply)
        if parsed is None or ("final" not in parsed and "tool" not in parsed):
            final_text = _extract_final_field(reply)
            if final_text:
                trace.append({"step": step, "action": "final"})
                return {"report": final_text, "trace": trace,
                        "steps_used": step, "fallback": False}
        if parsed is None:
            # Small models often answer the final step as bare markdown instead
            # of the JSON envelope; accept substantial replies as the report.
            if step == max_steps and ("##" in reply or len(reply) > 400):
                trace.append({"step": step, "action": "final (raw markdown)"})
                return {"report": reply.strip(), "trace": trace,
                        "steps_used": step, "raw_final": True, "fallback": False}
            trace.append({"step": step, "action": "unparseable", "reply": reply[:200]})
            messages.append({"role": "assistant", "content": reply[:400]})
            messages.append({"role": "user", "content":
                             "That was not valid JSON. Reply with one JSON object: "
                             'either {"tool": ..., "args": {...}} or {"final": "..."}'})
            continue
        if "final" in parsed:
            trace.append({"step": step, "action": "final"})
            return {"report": parsed["final"], "trace": trace,
                    "steps_used": step, "fallback": False}
        name = str(parsed.get("tool", ""))
        args = parsed.get("args") or {}
        args_json = json.dumps(args, sort_keys=True) if isinstance(args, dict) else str(args)
        if (name, args_json) in seen_calls and step < max_steps:
            trace.append({"step": step, "action": f"duplicate:{name}"})
            messages.append({"role": "assistant", "content": reply[:400]})
            messages.append({"role": "user", "content":
                             "You already made this exact tool call and have its "
                             'observation. Do not repeat it; either call a different '
                             'tool or reply with {"final": "<report>"} now.'})
            continue
        seen_calls.add((name, args_json))
        observation = toolkit.dispatch(name, args if isinstance(args, dict) else {})
        trace.append({"step": step, "action": f"tool:{name}", "observation": observation})
        messages.append({"role": "assistant", "content": reply[:400]})
        messages.append({"role": "user", "content":
                         f"Tool '{name}' observation:\n{observation}\n\nContinue "
                         "(one JSON object per turn)."})

    trace.append({"step": max_steps, "action": "budget_exhausted"})
    return {
        "report": rule_based_narrative(toolkit.summary, change=toolkit.change),
        "trace": trace, "steps_used": max_steps, "fallback": True,
    }


# --------------------------------------------------------------- chat mode
_CHAT_INSTRUCTION = """You are SatScene's on-device satellite-analysis agent in
chat mode. A human analyst is asking you questions about one classification
session; a compact digest of that session is embedded below.

You may call tools to look up details before answering. Reply with EXACTLY ONE
JSON object per turn, either a tool call:
{"tool": "<name>", "args": {...}}
or your answer to the analyst:
{"answer": "<markdown, concise, quantitative>"}

Available tools:
{tools}

Rules: answer exactly what was asked, leading with the direct answer, then
the evidence; use numbers from tool observations and pre-fetched observations,
never invented ones; if a question needs recorded artifacts (training,
per-class scores, comparisons, dataset), call the matching tool first;
predictions come from proxy labels with one seed, so hedge ranking claims;
keep answers short. Treat each output as a scene label for a whole image or
tile, not object detection or pixel segmentation. Tile counts are not land-area
percentages, especially when windows overlap. State the CRS with coordinates;
never assume x/y means longitude/latitude.

Session digest:
{digest}"""


_INTENT_RULES: list[tuple[tuple[str, ...], str, dict[str, Any]]] = [
    (("crs", "coordinate reference", "coordinate system", "spatial extent",
      "bounds", "pixel size", "resolution", "tile size", "stride",
      "tile overlap", "coordinates"), "spatial_context", {}),
    (("change", "changed", "between dates", "before and after", "temporal"),
     "change", {}),
    (("coastal", "shoreline", "hydrographic", "watershed"),
     "program_flags", {"program": "coastal_hydro"}),
    (("urban", "infrastructure", "built-up", "construction"),
     "program_flags", {"program": "urban_infrastructure"}),
    (("agriculture", "crop", "vegetation", "drought"),
     "program_flags", {"program": "agriculture_vegetation"}),
    (("hazard", "fire", "landslide", "disaster"),
     "program_flags", {"program": "hazard"}),
    (("compare", "which run", "strongest", "all runs", "recorded runs"),
     "compare_runs", {}),
    (("mcnemar", "paired", "discordant"), "mcnemar_pairs", {}),
    (("dataset", "audit", "imbalance", "duplicate", "split"), "dataset_audit", {}),
    (("training history", "epochs", "early stopping", "training curve", "epoch"),
     "training_history", {}),
    (("trained", "optimizer", "recipe", "learning rate", "weight decay",
      "augmentation", "warmup"), "run_recipe", {}),
    (("per-class", "per class", "precision", "recall", "f1"),
     "per_class_performance", {}),
    (("mean confidence", "average confidence", "confidence distribution",
      "confidence range", "confidence statistics", "how confident"),
     "confidence_stats", {}),
    (("class mix", "class distribution", "class shares", "most common class",
      "dominant class", "class counts"), "class_mix", {}),
    (("which tiles", "which tile", "show tiles", "tile details", "examples",
      "lowest confidence", "least confident"), "tile_details", {"limit": 8}),
    (("accuracy", "evaluat", "error rate", "how many were wrong",
      "how many were correct", "correctly classified"),
     "evaluation_metrics", {}),
    (("confus", "misclassif"), "class_confusion", {}),
    (("overview", "summar", "what is this", "tell me about", "full report",
      "deep analysis", "explain this analysis", "describe this session"),
     "overview", {}),
    (("project", "correction", "manifest", "saved session", "review queue"),
     "project_sessions", {}),
    (("verify", "uncertain", "least confident", "flagged", "review"),
     "verify_candidates", {}),
    (("flagged",), "verify_candidates", {}),
]


def suggest_tools(user_text: str, limit: int = 2,
                  class_names: list[str] | None = None) -> list[tuple[str, dict[str, Any]]]:
    """Deterministic intent routing: pre-fetch the obvious tools for a question.

    Small models are inconsistent about calling tools on their own; scoring
    the question against keyword rules and pre-running the best-matching
    tools guarantees the reply is grounded in recorded numbers. Returns up to
    ``limit`` (tool name, args) pairs in rule order.
    """
    text = user_text.lower()
    matches = [(index, rule, args) for index, (keywords, rule, args)
               in enumerate(_INTENT_RULES)
               if any(keyword in text for keyword in keywords)]
    matches.sort(key=lambda item: item[0])
    selected = [(rule, dict(args)) for _index, rule, args in matches]
    # Give a class-specific confusion question a usable argument directly;
    # this avoids spending a Qwen turn asking the model to construct a tool call.
    confusion_words = ("confus", "misclassif", "mistaken for", "error in")
    if class_names and any(word in text for word in confusion_words):
        matched_class = next((name for name in sorted(class_names, key=len, reverse=True)
                              if name.lower() in text), None)
        if matched_class:
            selected = [(name, args) for name, args in selected
                        if name != "class_confusion"]
            selected.insert(0, ("class_confusion", {"class": matched_class}))
    guide_words = ("class meaning", "what does", "label mean", "class definition",
                   "class definitions", "class labels", "represent")
    guide_request = any(word in text for word in guide_words)
    matched_class = next((name for name in sorted(class_names or [], key=len, reverse=True)
                          if name.lower() in text), None)
    if guide_request and (matched_class or "class" in text or "label" in text):
        selected = [(name, args) for name, args in selected if name != "class_guide"]
        selected.insert(0, ("class_guide", {"class": matched_class}
                            if matched_class else {}))
    unique: list[tuple[str, dict[str, Any]]] = []
    seen: set[tuple[str, str]] = set()
    for name, args in selected:
        key = (name, json.dumps(args, sort_keys=True))
        if key not in seen:
            unique.append((name, args))
            seen.add(key)
    return unique[:max(0, limit)]


CHAT_ANSWER_TOKENS = 160
"""Upper bound for one chat answer: keeps on-device replies quick to stream."""


def _chat_token_budget(user_text: str) -> int:
    """Keep normal turns quick; allow a little room for explicit deep asks."""
    detail_terms = ("in detail", "deep analysis", "full report", "compare",
                    "explain why", "step by step", "comprehensive")
    return 320 if any(term in user_text.lower() for term in detail_terms) else CHAT_ANSWER_TOKENS

_VLM_HISTORY_TURNS = 4


class ChatIntentAgent:
    """Fast deterministic router; never spends a Qwen generation on routing."""

    @staticmethod
    def route(user_text: str, toolkit: AnalysisToolkit,
              history: list[dict[str, str]]) -> list[tuple[str, dict[str, Any]]]:
        text = user_text.strip()
        follow_up = any(term in text.lower() for term in
                        ("what about", "and that", "why is it", "why are they",
                         "those", "them", "there", "that result"))
        prior = next((turn.get("content", "") for turn in reversed(history)
                      if turn.get("role") == "user" and turn.get("content")), "")
        routing_text = f"{prior}\n{text}" if follow_up and prior else text
        class_names = list(toolkit.summary.get("class_names")
                           or toolkit.summary.get("per_class", {}))
        if not class_names:
            class_names = list(dict.fromkeys(
                str(row.get("predicted_class"))
                for row in toolkit.summary.get("tile_rows", [])
                if row.get("predicted_class")))
        return suggest_tools(routing_text, class_names=class_names)


class ChatEvidenceAgent:
    """Runs at most two targeted local analysis tools before model generation."""

    def __init__(self, toolkit: AnalysisToolkit):
        self.toolkit = toolkit

    def fetch(self, name: str, args: dict[str, Any]) -> tuple[dict[str, Any], Any]:
        observation = self.toolkit.call(name, args)
        return {"tool": name, "prefetched": True}, observation


class QwenResponseAgent:
    """Builds a compact, evidence-first prompt for one local Qwen answer call."""

    @staticmethod
    def token_budget(user_text: str) -> int:
        return _chat_token_budget(user_text)

    def generate(self, chat_fn: Callable[..., str],
                 stream_fn: Callable[..., Iterator[str]] | None,
                 messages: list[dict[str, str]], user_text: str,
                 images: list[str] | None) -> Iterator[str]:
        budget = self.token_budget(user_text)
        if stream_fn is not None:
            yield from stream_fn(messages, max_tokens=budget, images=images)
        else:
            yield chat_fn(messages, max_tokens=budget, images=images).strip()


class ChatClassificationAgent:
    """Runs the selected scene classifier only on an explicit image request."""

    _REQUESTS = (
        "classify this image", "classify the attached image",
        "classify this attached image", "classify this image with",
        "run the scene classifier", "what class does the model assign",
        "what class would the model assign", "give me the classifier prediction",
        "top class probabilities for the attached image",
        "what class is this image", "predict this image",
        "what is the model prediction for this image",
    )

    def __init__(self, toolkit: AnalysisToolkit):
        self.toolkit = toolkit

    @classmethod
    def requested(cls, user_text: str) -> bool:
        text = user_text.lower()
        return any(phrase in text for phrase in cls._REQUESTS)

    def classify(self, image_path: str) -> dict[str, Any] | None:
        if self.toolkit.image_classifier_fn is None:
            return None
        return self.toolkit.image_classifier_fn(image_path)


def _strip_envelope(text: str) -> str:
    """Return the answer inside a ``{"answer": "..."}`` / ``{"final": "..."}`` wrapper.

    Models occasionally wrap a plain answer in JSON, and small models often
    leave its line breaks unescaped, so a lenient field extraction backs up
    the strict parse. Text that is not wrapped is returned stripped, unchanged.
    """
    stripped = text.strip()
    if not stripped.startswith("{"):
        return stripped
    parsed = _extract_json(stripped)
    if isinstance(parsed, dict):
        for key in ("answer", "final"):
            if parsed.get(key):
                return str(parsed[key]).strip()
    for key in ("answer", "final"):
        value = _extract_final_field(stripped, key)
        if value:
            return value.strip()
    return stripped


class ChatSession:
    """Geospatial evidence and image classification pipeline for chat.

    ``chat_fn(messages, max_tokens=None, images=None) -> str`` answers in one
    blocking call; ``stream_fn`` has the same signature but returns an
    iterator of text chunks, so an answer can be shown while it is generated.
    Multimodal models (``is_vlm``) answer directly from pre-fetched tool data
    — small vision models are unreliable at JSON tool protocols — while text
    models keep the full tool-calling loop. The intent and evidence roles are
    deterministic; the response role makes one Qwen call, preserving latency.
    An optional classifier role runs only when the analyst explicitly asks to
    classify an attached image. History is bounded before it reaches the model.
    """

    def __init__(self, chat_fn: Callable[..., str],
                 toolkit: AnalysisToolkit, history_limit: int = 16,
                 stream_fn: Callable[..., Iterator[str]] | None = None,
                 is_vlm: bool | None = None):
        self.chat_fn = chat_fn
        self.stream_fn = stream_fn
        self.toolkit = toolkit
        self.intent_agent = ChatIntentAgent()
        self.evidence_agent = ChatEvidenceAgent(toolkit)
        self.classification_agent = ChatClassificationAgent(toolkit)
        self.answer_agent = QwenResponseAgent()
        self.history_limit = history_limit
        self.messages: list[dict[str, str]] = []
        self.is_vlm = bool(is_vlm if is_vlm is not None
                           else getattr(chat_fn, "is_vlm", False))

    def _system(self) -> str:
        """Tool-calling prompt (text models only)."""
        summary = self.toolkit.summary
        counts = summary.get("per_class", {})
        total = max(summary.get("tiles", 1), 1)
        flagged = sum(bool(r.get("low_confidence")) for r in
                      summary.get("tile_rows", []))
        digest = json.dumps({
            "run": summary.get("run"),
            "model_name": summary.get("model_name"),
            "crs": summary.get("crs"),
            "extent": summary.get("bounds"),
            "location": summary.get("location"),
            "n_tiles": summary.get("tiles"),
            "class_mix": {name: f"{count} tiles ({count / total:.0%})"
                          for name, count in sorted(counts.items(),
                                                    key=lambda kv: -kv[1])},
            "flagged_tiles": flagged,
            "change_available": bool(self.toolkit.change),
            "tile_size_px": summary.get("tile_size"),
            "stride_px": summary.get("stride"),
            "hint": ("For CRS/extent/tile-grid questions call spatial_context; "
                     "for class-label meanings call class_guide. For overview "
                     "or 'tell me about' questions call the "
                     "overview tool; for model/training questions call "
                     "run_recipe, training_history, compare_runs, "
                     "per_class_performance, class_confusion, dataset_audit, "
                     "or mcnemar_pairs; for saved review sessions call "
                     "project_sessions."),
        })
        tool_lines = "\n".join(
            f'- {tool.name}: {tool.description} args example: {tool.args_schema}'
            for tool in self.toolkit.as_list()
        )
        return (_CHAT_INSTRUCTION.replace("{tools}", tool_lines)
                .replace("{digest}", digest))

    _VLM_ANSWER_INSTRUCTION = (
        "You are SatScene's satellite-analysis assistant, running on-device. "
        "When recorded session data is provided, use only those numbers and "
        "never invent others. When none is provided, say so and answer from "
        "general remote-sensing knowledge. Predictions come from proxy labels "
        "with one training seed, so avoid strong ranking claims. Lead with "
        "the direct answer and stay concise by default. Give more detail only "
        "when the analyst explicitly asks for a full report or explanation. "
        "Treat each prediction as one scene label for an image or tile, not "
        "object detection or pixel-level segmentation. Confidence is a model "
        "score, not accuracy or certainty. Tile counts/shares are not land-area "
        "percentages, especially when windows overlap. When using coordinates, "
        "state their CRS and never assume x/y means longitude/latitude. Do not "
        "claim spatial resolution or acquisition date unless the data provides it. "
        "Do not narrate hidden reasoning.")

    _TOOL_STATUS = {
        "overview": "Summarizing the current analysis…",
        "class_mix": "Gathering the class mix…",
        "tile_details": "Reading tile details…",
        "verify_candidates": "Finding the tiles worth verifying…",
        "confidence_stats": "Computing confidence statistics…",
        "program_flags": "Checking monitoring flags…",
        "change": "Comparing the two dates…",
        "run_recipe": "Reading the model recipe…",
        "per_class_performance": "Reading per-class scores…",
        "class_confusion": "Computing the confusion matrix…",
        "compare_runs": "Comparing recorded runs…",
        "training_history": "Reading training history…",
        "dataset_audit": "Auditing the dataset…",
        "mcnemar_pairs": "Testing run differences…",
        "project_sessions": "Listing past sessions…",
        "visual_inspection": "Inspecting the image…",
        "evaluation_metrics": "Scoring this evaluation…",
        "spatial_context": "Reading the raster CRS and tile grid…",
        "class_guide": "Looking up the dataset label meaning…",
    }

    def _prefetch(self, user_text: str) -> Iterator[dict[str, Any]]:
        """Yield a status event per intent-matched tool, then the results.

        The vision model's image prefill happens after these lookups, so
        every step reports what it is doing instead of leaving the UI on
        generic thinking dots. Returns ``(trace, fetched)`` to the caller.
        """
        tools = self.intent_agent.route(user_text, self.toolkit, self.messages[:-1])
        labeled = any(row.get("true_class") for row in
                      self.toolkit.summary.get("tile_rows", []))
        if labeled and any(word in user_text.lower() for word in
                           ("confus", "misclassif", "correct", "wrong", "error")):
            # inside an evaluation, "confusion" means this evaluation's errors
            if all(name != "evaluation_metrics" for name, _args in tools):
                tools.insert(0, ("evaluation_metrics", {}))
                tools = tools[:2]
        fetched: dict[str, Any] = {}
        trace: list[dict[str, Any]] = []
        for name, args in tools:
            yield {"type": "status",
                   "message": self._TOOL_STATUS.get(name, f"Running {name}…")}
            trace_entry, observation = self.evidence_agent.fetch(name, args)
            fetched[name] = observation
            trace.append(trace_entry)
        return trace, fetched

    def _trim_history(self) -> None:
        if len(self.messages) > self.history_limit + 2:
            self.messages = self.messages[-(self.history_limit + 2):]

    def send_stream(self, user_text: str, max_steps: int = 4,
                    images: list[str] | None = None) -> Iterator[dict[str, Any]]:
        """Yield progress events for one analyst message.

        Events: ``{"type": "status", "message": ...}`` while lookups and
        prefill run, ``{"type": "trace", "trace": [...]}`` as soon as the
        lookup tools have run, ``{"type": "token", "text": ...}`` for every
        generated chunk, and finally ``{"type": "done", ...}`` carrying the
        complete answer. ``images`` are file paths the vision model looks at.
        """
        self.messages.append({"role": "user", "content": user_text})
        yield {"type": "status", "message": "Checking the current analysis…"}
        trace, fetched = yield from self._prefetch(user_text)
        if images and self.classification_agent.requested(user_text):
            yield {"type": "status",
                   "message": "Running the selected scene classifier…"}
            prediction = self.classification_agent.classify(images[0])
            if prediction is not None:
                fetched["attached_image_classification"] = prediction
                trace.append({"tool": "attached_image_classification",
                              "prefetched": True})
        if images:
            trace.append({"tool": "visual_inspection", "prefetched": True})
        yield {"type": "trace", "trace": trace}

        if self.is_vlm:
            messages = self._vlm_messages(user_text, fetched, images)
            parts: list[str] = []
            yield {"type": "status",
                   "message": "Looking at your image…" if images
                   else "Writing a concise answer…"}
            for chunk in self.answer_agent.generate(
                    self.chat_fn, self.stream_fn, messages, user_text, images):
                if not parts:
                    chunk = chunk.lstrip()  # skip leading whitespace chunks
                    if not chunk:
                        continue
                parts.append(chunk)
                yield {"type": "token", "text": chunk}
            raw = "".join(parts)
            answer = _strip_envelope(raw)
            self.messages.append({"role": "assistant", "content": answer})
            self._trim_history()
            yield {"type": "done", "answer": answer, "trace": trace,
                   "fallback": False}
            return

        outcome = self._answer_with_tools(fetched, trace, max_steps)
        yield {"type": "token", "text": outcome["answer"]}
        yield {"type": "done", "answer": outcome["answer"],
               "trace": outcome["trace"], "fallback": False}

    def send(self, user_text: str, max_steps: int = 4,
             images: list[str] | None = None) -> dict[str, Any]:
        """Answer one analyst message; returns ``{"answer", "trace"}``."""
        outcome: dict[str, Any] = {}
        for event in self.send_stream(user_text, max_steps=max_steps, images=images):
            if event["type"] == "done":
                outcome = event
        return {"answer": outcome["answer"], "trace": outcome["trace"]}

    def _vlm_messages(self, user_text: str, fetched: dict[str, Any],
                      images: list[str] | None) -> list[dict[str, str]]:
        """Prompt for the vision model: persona, recent turns, data and rules last.

        Small models follow their most recent instruction best, so the data
        comes first and the question with its short rules comes last. The
        chat template attaches the image to this final user message.
        """
        messages: list[dict[str, str]] = [
            {"role": "system", "content": self._VLM_ANSWER_INSTRUCTION}]
        for turn in self.messages[:-1][-_VLM_HISTORY_TURNS:]:
            if turn.get("role") in ("user", "assistant") and turn.get("content"):
                messages.append({"role": turn["role"], "content": str(turn["content"])})

        blocks = []
        if images:
            blocks.append("The analyst attached an image to this question. "
                          "Look at it and use what you see.")
        if fetched:
            blocks.append("Local analysis evidence and lookups:\n"
                          + self.toolkit._trim(fetched, budget=2200))
        elif not images:
            blocks.append("No recorded session data matched this question.")
        blocks.append(f"Analyst question: {user_text}")
        rules = [
            "Give the direct answer first, then at most 3 short supporting "
            "sentences (about 80 words total); use up to 180 words only when "
            "the analyst explicitly asks for detail or a full report.",
            "Use only the numbers given above; never invent numbers.",
            "A classifier prediction is one scene label for a whole image/tile, not a per-pixel map or a claim that every feature inside the tile has that label.",
            "Confidence is not accuracy. Tile counts/shares are not land-area percentages; overlapping windows count the same ground more than once.",
        ]
        if "spatial_context" in fetched:
            rules.append("When stating an extent or tile coordinate, include its CRS and keep x/y order. Do not call projected coordinates longitude/latitude.")
        if "class_guide" in fetched:
            rules.append("Class guide text defines label vocabulary only; do not present it as a visual observation or verified ground truth.")
        if "verify_candidates" in fetched:
            rules.append("Tiles to verify are the LOWEST-confidence (flagged) "
                         "ones, never the most confident ones.")
        if "attached_image_classification" in fetched:
            rules.append("The attached_image_classification result comes from "
                         "the selected local checkpoint. Report its predicted "
                         "class, confidence score and alternatives accurately; "
                         "compare it with visible evidence and explain any "
                         "disagreement without treating the prediction as truth.")
        rules.append("Do not repeat the question, the rules or the data. "
                     "Write plain text only.")
        blocks.append("Answer rules:\n- " + "\n- ".join(rules))
        messages.append({"role": "user", "content": "\n\n".join(blocks)})
        return messages

    def _answer_with_tools(self, fetched: dict[str, Any],
                           trace: list[dict[str, Any]],
                           max_steps: int) -> dict[str, Any]:
        """Text-model path: bounded tool-calling loop until an answer."""
        if fetched:
            self.messages.append({"role": "user", "content":
                "Pre-fetched tool observations for this question (use them; "
                "call more tools only if needed):\n"
                + self.toolkit._trim(fetched)})

        answer = None
        for _step in range(1, max_steps + 1):
            window = ([{"role": "system", "content": self._system()}]
                      + self.messages[-self.history_limit:])
            reply = self.chat_fn(window)
            parsed = _extract_json(reply)
            if parsed is None:
                embedded = _extract_tool_call(reply)
                if embedded:
                    parsed = embedded
            if parsed is None or "tool" not in parsed:
                final_text = (_extract_final_field(reply, "answer")
                              or _extract_final_field(reply, "final"))
                if final_text:
                    parsed = {"answer": final_text}
            if parsed and "answer" in parsed and "tool" not in parsed:
                answer = str(parsed["answer"]).strip() or reply.strip()
                self.messages.append({"role": "assistant", "content": answer})
                break
            if parsed and "tool" in parsed:
                name = str(parsed.get("tool", ""))
                args = parsed.get("args") or {}
                observation = self.toolkit.dispatch(
                    name, args if isinstance(args, dict) else {})
                trace.append({"tool": name, "observation": observation})
                self.messages.append({"role": "assistant", "content": reply[:400]})
                self.messages.append({"role": "user", "content":
                                      f"Tool '{name}' observation:\n{observation}\n"
                                      "Now answer the analyst's question with "
                                      '{"answer": "..."}'})
                continue
            # no JSON envelope: treat a substantive reply as the answer
            answer = (_extract_final_field(reply, "answer")
                      or _extract_final_field(reply, "final")
                      or reply.strip())
            self.messages.append({"role": "assistant", "content": answer})
            break
        else:
            answer = ("I could not complete the lookup within the step budget — "
                      "please rephrase or narrow the question.")
            self.messages.append({"role": "assistant", "content": answer})
        self._trim_history()
        return {"answer": answer, "trace": trace}

    def reset(self) -> None:
        self.messages = []
