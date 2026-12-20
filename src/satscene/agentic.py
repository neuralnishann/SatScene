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
from collections import Counter
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator

import yaml

from .agents import (
    AGENTS,
    REPORT_INSTRUCTION,
    VISION_INSTRUCTION,
    AgentSpec,
    RouteDecision,
    route_question,
)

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
    """Optional selected-checkpoint callback: image_path -> prediction data."""
<<<<<<< HEAD
    area: dict[str, Any] | None = None
    """Area intelligence of the selected map area: measures, place, land-cover
    profile, description, objects, flags, pixel change, capture dates."""
    geodata: dict[str, Any] | None = None
    """The loaded vector/raster dataset: kind, summary, dataset or path."""
    context_image: str | None = None
    """Preview image of the selected area that area agents may look at."""
    change_image: str | None = None
    """Numbered before|after composite of the change regions (Date compare)."""
=======
>>>>>>> 5ac4e3a (SatSceneUIUpdate)

    _vision_cache: dict[tuple[str, str], str] = field(default_factory=dict)

    def _trim(self, payload: Any, budget: int | None = None) -> str:
        limit = budget or self.observation_budget
        text = json.dumps(payload, indent=1, default=str, ensure_ascii=False)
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
                 "flagged": bool(r.get("low_confidence"))}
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
        })

    def tool_tile_details(self, args: dict) -> str:
        class_filter = args.get("class")
        limit = int(args.get("limit", 12))
        rows = self.summary.get("tile_rows", [])
        if class_filter:
            rows = [row for row in rows if row["predicted_class"] == class_filter]
        rows = sorted(rows, key=lambda row: row.get("confidence", 1.0))[:limit]
        return [
            {"item": self._row_label(r), "class": r["predicted_class"],
             "confidence": round(r["confidence"], 3), "flagged": r.get("low_confidence"),
             "center": [r["center_x"], r["center_y"]] if "center_x" in r else None}
            for r in rows
        ]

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

    # ------------------------------------------------------ area & data tools
    _NO_AREA = {"unavailable": "No map area has been analysed yet. Draw an area on "
                "the Analysis → Map area tab and press Analyze area."}

    def routing_context(self) -> dict[str, Any]:
        """What data is loaded, for context-aware agent routing."""
        area = self.area or {}
        geodata = self.geodata or {}
        fields = list(((geodata.get("summary") or {}).get("fields") or {}))[:60]
        return {"geodata": geodata.get("kind"), "fields": fields,
                "change": bool(self.change or area.get("pixel_change")),
                "objects": bool(area.get("objects")),
                "area": bool(area) or bool(self.summary.get("tiles"))}

    def available(self, name: str) -> bool:
        """Whether a tool has data to report (used for fallback lookups)."""
        area = self.area or {}
        geodata_kind = (self.geodata or {}).get("kind")
        requirements = {
            "area_profile": bool(area), "area_flags": bool(area),
            "object_counts": bool(area.get("objects")),
            "object_changes": bool(area.get("object_changes")),
            "pixel_change": bool(area.get("pixel_change")),
            "change_regions": bool((area.get("pixel_change") or {}).get("regions")),
            "change": bool(self.change),
            "dataset_info": bool(geodata_kind),
            "band_stats": geodata_kind == "raster", "spectral_index": geodata_kind == "raster",
            "attribute_profile": geodata_kind == "vector",
            "feature_lookup": geodata_kind == "vector",
        }
        return requirements.get(name, True)

    def tool_area_profile(self, args: dict) -> dict[str, Any]:
        if not self.area:
            return self._NO_AREA
        area = self.area
        objects = area.get("objects") or {}
        return {
            "location": area.get("place"),
            "bbox_wgs84": area.get("bbox"),
            "size": area.get("measures"),
            "imagery": area.get("imagery"),
            "description": area.get("description"),
            "land_cover": {k: area.get("profile", {}).get(k) for k in (
                "group_shares", "class_shares", "dominant_class", "dominant_group",
                "diversity_shannon", "evenness", "classes_present")},
            "tiles_classified": self.summary.get("tiles"),
            "objects": {k: objects.get(k) for k in ("count", "class_counts", "group_counts",
                                                    "gsd_m", "reliable_resolution")}
            if objects else None,
            "flag_count": len(area.get("flags") or []),
        }

    def tool_area_flags(self, args: dict) -> dict[str, Any]:
        if not self.area:
            return self._NO_AREA
        flags = self.area.get("flags") or []
        level = str(args.get("level", "")).lower()
        if level:
            flags = [f for f in flags if f["level"] == level]
        return {"flag_count": len(flags),
                "by_level": dict(Counter(f["level"] for f in flags)),
                "flags": [{**{k: f[k] for k in ("level", "programme", "title", "detail", "value")},
                           "locations": f.get("tiles", [])[:4]} for f in flags[:12]]}

    def tool_object_counts(self, args: dict) -> dict[str, Any]:
        objects = (self.area or {}).get("objects")
        if not objects:
            return {"unavailable": "No object detection has been run. Analyze a map area "
                    "with 'Count objects' enabled (works best for small areas at high zoom)."}
        if objects.get("error"):
            return {"unavailable": objects["error"]}
        wanted = str(args.get("class", "")).lower()
        counts = objects.get("class_counts") or {}
        density = objects.get("density_per_km2") or {}
        detections = [d for d in objects.get("detections", [])
                      if not wanted or d["class"] == wanted]
        area_km2 = (self.area.get("measures") or {}).get("area_km2")
        dates = (self.area or {}).get("dates")
        result: dict[str, Any] = {
            "imagery_date": ("after date of the comparison" if dates else "current imagery"),
            "counts_by_class": {name: f"{n} ({density.get(name, 0):,.1f} per km²)"
                                for name, n in counts.items()},
            "total_detections_all_classes": objects.get("count"),
            "groups": objects.get("group_counts"),
            "area": f"{area_km2:.3f} km²" if area_km2 else None,
            "imagery_resolution": f"{objects.get('gsd_m')} m per pixel",
            "resolution_sufficient_for_small_objects": objects.get("reliable_resolution"),
            "resolution_note": objects.get("resolution_note"),
            "model": objects.get("model"),
            "note": "counts are model detections, not a verified census",
        }
        if wanted:
            result["requested_class"] = wanted
            result["requested_class_count"] = counts.get(wanted, 0)
        result["example_locations"] = [
            {"class": d["class"], "confidence": d["confidence"],
             "lon": d["center"][0], "lat": d["center"][1]} for d in detections[:6]]
        return result

    def tool_pixel_change(self, args: dict) -> dict[str, Any]:
        pixel = (self.area or {}).get("pixel_change")
        if not pixel:
            return {"unavailable": "No two-date pixel comparison yet. Use Analysis → "
                    "Date compare on a drawn area."}
        change = self.change or {}
        km2 = pixel.get("types_km2") or {}

        def fmt(share: float, area: float | None) -> str:
            return f"{share * 100:.2f}% of the area" + (f" = {area:.4f} km²" if area is not None else "")

        return {
            "dates": (self.area or {}).get("dates"),
            "same_image_on_both_dates": pixel.get("identical_imagery"),
            "total_changed": fmt(pixel.get("changed_share", 0), pixel.get("changed_km2")),
            "change_types": {name: fmt(share, km2.get(name))
                             for name, share in (pixel.get("types") or {}).items()},
            "mean_vegetation_index": pixel.get("vegetation_index_mean"),
            "confirmed_class_transitions": change.get("confirmed_transitions", [])[:8],
            "tiles_whose_label_flipped_without_confirmation": change.get("tile_changes"),
            "hotspots": [{"lon": h["lon"], "lat": h["lat"],
                          "changed": f"{h['changed_share'] * 100:.0f}% of the tile"}
                         for h in (pixel.get("hotspots") or [])[:5]],
            "method": pixel.get("method"),
        }

    def tool_change_regions(self, args: dict) -> dict[str, Any]:
        pixel = (self.area or {}).get("pixel_change") or {}
        regions = pixel.get("regions")
        if not regions:
            return {"unavailable": "No change regions yet. Use Analysis → Date compare "
                    "on a drawn area." if not pixel else
                    "The two dates show no change region above the minimum size."}
        wanted = str(args.get("type") or "").lower()
        rows = [r for r in regions if not wanted or wanted in r["type"] or wanted in r["label"].lower()]
        limit = max(1, min(int(args.get("limit") or 10), 15))
        stats = pixel.get("region_stats") or {}

        def row(region: dict[str, Any]) -> dict[str, Any]:
            item: dict[str, Any] = {
                "id": region["id"], "change": region["label"],
                "usually_means": region["meaning"],
                "area_m2": region["area_m2"], "lon": region["lon"], "lat": region["lat"],
            }
            if region.get("likely_real") is False:
                item["probably_not_real_change"] = True
            if region.get("before_class"):
                item["classifier_before_to_after"] = (
                    f"{region['before_class']} ({region['before_confidence']:.0%}) → "
                    f"{region['after_class']} ({region['after_confidence']:.0%})")
                item["classifier_class_changed"] = region["class_changed"]
            if region.get("objects"):
                item["objects_before_to_after"] = [
                    f"{o['class']}: {o['before']} → {o['after']}" for o in region["objects"]]
            return item

        return {
            "dates": (self.area or {}).get("dates"),
            "regions_found": stats.get("regions_found", len(regions)),
            "regions_listed": len(rows[:limit]),
            "likely_real_changes_listed": sum(r.get("likely_real", True) for r in rows[:limit]),
            "shadow_or_water_effects_checked": stats.get("likely_artefacts"),
            "minimum_region_m2": stats.get("min_area_m2"),
            "regions_largest_first": [row(r) for r in rows[:limit]],
            "how": "connected changed pixels; type from vegetation index and brightness; "
                   "regions that look like a moved shadow or a water-colour difference "
                   "are marked probably_not_real_change and listed last; classifier "
                   "labels come from the same crop on both dates and are model opinions",
        }

    def tool_object_changes(self, args: dict) -> dict[str, Any]:
        rows = (self.area or {}).get("object_changes")
        if not rows:
            return {"unavailable": "No object counts for two dates. Run Date compare "
                    "with 'Count objects' enabled."}
        return {"dates": (self.area or {}).get("dates"),
                "changes_before_to_after": [
                    f"{r['class']}: {r['before']} → {r['after']} ({r['change']:+d}"
                    + (f", {r['change_pct']:+.0f}%" if r.get("change_pct") is not None else "")
                    + ")" for r in rows[:12]]}

    def _geodata_or_none(self) -> dict[str, Any] | None:
        return self.geodata if self.geodata and self.geodata.get("summary") else None

    _NO_DATA = {"unavailable": "No vector or raster file is loaded. Use Analysis → "
                "Geodata to load GeoJSON, Shapefile (.zip), KML, GPX, CSV or GeoTIFF."}

    def tool_dataset_info(self, args: dict) -> dict[str, Any]:
        data = self._geodata_or_none()
        if not data:
            return self._NO_DATA
        from .geodata import agent_overview

        return agent_overview(data)

    def tool_band_stats(self, args: dict) -> dict[str, Any]:
        data = self._geodata_or_none()
        if not data or data.get("kind") != "raster":
            return {"unavailable": "The loaded dataset is not a raster."} if data else self._NO_DATA
        summary = data["summary"]
        return {k: summary.get(k) for k in ("name", "band_count", "dtypes", "nodata",
                                            "pixel_size_m", "band_roles", "kind_hint", "bands")}

    def tool_spectral_index(self, args: dict) -> dict[str, Any]:
        data = self._geodata_or_none()
        if not data or data.get("kind") != "raster":
            return {"unavailable": "The loaded dataset is not a raster."} if data else self._NO_DATA
        from .geodata import INDEX_PRESETS, spectral_index

        roles = data["summary"].get("band_roles") or {}
        preset = str(args.get("preset") or "").lower() or None
        band_a, band_b = args.get("band_a"), args.get("band_b")
        if preset in INDEX_PRESETS and not (band_a and band_b):
            first, second = INDEX_PRESETS[preset]["bands"]
            band_a, band_b = roles.get(first), roles.get(second)
            if not (band_a and band_b):
                return {"unavailable": f"{preset.upper()} needs {first} and {second} bands; "
                        f"this raster's known band roles are {roles or 'unknown'}. "
                        "Pass band_a and band_b explicitly."}
        if not (band_a and band_b):
            return {"unavailable": "Give a preset (ndvi, ndwi, ndbi) or band_a and band_b."}
        result = spectral_index(data["path"], int(band_a), int(band_b), preset)
        data["index"] = result
        return result

    def tool_attribute_profile(self, args: dict) -> dict[str, Any]:
        data = self._geodata_or_none()
        if not data or data.get("kind") != "vector":
            return {"unavailable": "The loaded dataset is not a vector layer."} if data else self._NO_DATA
        from .geodata import attribute_profile

        field_name = args.get("field") or next(iter(data["summary"].get("fields") or {}), "")
        return attribute_profile(data["dataset"], field_name)

    def tool_feature_lookup(self, args: dict) -> dict[str, Any]:
        data = self._geodata_or_none()
        if not data or data.get("kind") != "vector":
            return {"unavailable": "The loaded dataset is not a vector layer."} if data else self._NO_DATA
        from .geodata import feature_lookup

        return feature_lookup(data["dataset"], args.get("field"), args.get("value"),
                              int(args.get("limit", 10)))

    def as_list(self) -> list[Tool]:
        return [
            Tool("area_profile",
                 "What the selected map area is: place, size, imagery date, land-cover "
                 "groups, class shares, description, objects, flag count.",
                 "{}", self.tool_area_profile),
            Tool("area_flags",
                 "Severity-ranked programme flags for the selected area, with locations.",
                 '{"level": "high"}', self.tool_area_flags),
            Tool("object_counts",
                 "Detected objects in the area: counts, groups, density per km², resolution check.",
                 '{"class": "small vehicle"}', self.tool_object_counts),
            Tool("pixel_change",
                 "Two-date pixel change: changed share and km², change types, hotspots, dates.",
                 "{}", self.tool_pixel_change),
            Tool("object_changes", "Object-count differences between the two dates.",
                 "{}", self.tool_object_changes),
            Tool("change_regions",
                 "Numbered change regions (largest first): type, area m², location, "
                 "classifier class before → after, object-count change inside each.",
                 '{"type": "vegetation_loss", "limit": 10}', self.tool_change_regions),
            Tool("dataset_info",
                 "The loaded vector or raster file: format, CRS, extent, size, bands or fields.",
                 "{}", self.tool_dataset_info),
            Tool("band_stats", "Per-band statistics and band roles of the loaded raster.",
                 "{}", self.tool_band_stats),
            Tool("spectral_index",
                 "Normalized-difference index on the loaded raster (preset ndvi/ndwi/ndbi "
                 "or band_a/band_b).", '{"preset": "ndvi"}', self.tool_spectral_index),
            Tool("attribute_profile",
                 "Profile of one attribute field of the loaded vector layer.",
                 '{"field": "landuse"}', self.tool_attribute_profile),
            Tool("feature_lookup",
                 "Features of the loaded vector layer, optionally where field == value.",
                 '{"field": "name", "value": "Park", "limit": 10}', self.tool_feature_lookup),
            Tool("overview",
                 "One-observation overview: session provenance, class mix, "
                 "confidence stats, flag count, run recipe, validation metrics.",
                 "{}", self.tool_overview),
            Tool("class_mix", "Tile counts and share for every predicted class.", "{}",
                 self.tool_class_mix),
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


_DEEP_REPORT_INSTRUCTION = REPORT_INSTRUCTION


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
keep answers short.

Session digest:
{digest}"""


_INTENT_RULES: list[tuple[tuple[str, ...], str, dict[str, Any]]] = [
    (("what changed", "pixel change", "changed area", "vegetation loss", "construction",
      "hotspot", "change detection", "km²", "km2"), "pixel_change", {}),
    (("how many", "count ", "counts", "vehicle", " car", "plane", "aircraft", "ship", "boat",
      "storage tank", "pool", "object", "density", "detect"), "object_counts", {}),
    (("object change", "more cars", "fewer", "count change"), "object_changes", {}),
    (("region", "where did", "where are the change", "where is the change", "which area",
      "which part", "biggest change", "largest change", "each change", "list the change",
      "what was built", "new building", "cleared", "demolish", "what changes",
      "changes made"), "change_regions", {}),
    (("ndvi",), "spectral_index", {"preset": "ndvi"}),
    (("ndwi", "water index"), "spectral_index", {"preset": "ndwi"}),
    (("ndbi", "built-up index"), "spectral_index", {"preset": "ndbi"}),
    (("band", "statistic", "histogram", "nodata", "pixel value"), "band_stats", {}),
    (("attribute", "field", "column", "most common", "category", "categories"),
     "attribute_profile", {}),
    (("feature", "polygon", "which", "list", "find"), "feature_lookup", {}),
    (("this file", "this layer", "this raster", "loaded", "uploaded", "summar",
      "describe", "crs", "extent", "resolution", "format"), "dataset_info", {}),
    (("flag", "risk", "hazard", "alert", "attention", "priority", "concern", "flood"),
     "area_flags", {}),
    (("what is this", "where", "location", "place", "describe", "land cover",
      "what is in", "what's in", "composition"), "area_profile", {}),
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
    (("accuracy", "evaluat", "error rate", "how many were wrong",
      "how many were correct", "correctly classified"),
     "evaluation_metrics", {}),
    (("confus", "misclassif"), "class_confusion", {}),
    (("overview", "summar", "what is this", "tell me about", "full report"),
     "overview", {}),
    (("project", "correction", "manifest", "saved session", "review queue"),
     "project_sessions", {}),
    (("verify", "uncertain", "least confident", "flagged", "review"),
     "verify_candidates", {}),
    (("flagged",), "verify_candidates", {}),
]


_TEMPORAL_WORDS = ("change", "since", "earlier", "before", "previous", "increase",
                   "decrease", "grew", "rose", "drop", "fell", "difference",
                   "between the", "compared", "then and now")
"""Words that make a count question about two dates rather than one."""


def suggest_tools(user_text: str, limit: int = 2) -> list[tuple[str, dict[str, Any]]]:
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
    return [(rule, dict(args)) for _index, rule, args in matches[:limit]]


CHAT_ANSWER_TOKENS = 320
"""Token budget for grounded visual answers without turning chat into long reports."""

_VLM_HISTORY_TURNS = 4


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
    """Analyst conversation, answered by one of SatScene's agent roles.

    Every message is first routed (:func:`satscene.agents.route_question`) to
    an agent: the general assistant answers directly with no project data,
    while the scene analyst, model analyst, vision analyst and report writer
    receive only the tool results their role allows.

    ``chat_fn(messages, max_tokens=None, images=None) -> str`` answers in one
    blocking call; ``stream_fn`` has the same signature but returns an
    iterator of text chunks, so an answer can be shown while it is generated.
    Multimodal models (``is_vlm``) answer directly from pre-fetched tool data
    — small vision models are unreliable at JSON tool protocols — while text
    models keep the full tool-calling loop for the analyst agents. History is
    bounded.
    """

    def __init__(self, chat_fn: Callable[..., str],
                 toolkit: AnalysisToolkit, history_limit: int = 16,
                 stream_fn: Callable[..., Iterator[str]] | None = None,
                 is_vlm: bool | None = None):
        self.chat_fn = chat_fn
        self.stream_fn = stream_fn
        self.toolkit = toolkit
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
            "n_tiles": summary.get("tiles"),
            "class_mix": {name: f"{count} tiles ({count / total:.0%})"
                          for name, count in sorted(counts.items(),
                                                    key=lambda kv: -kv[1])},
            "flagged_tiles": flagged,
            "change_available": bool(self.toolkit.change),
            "hint": ("For overview or 'tell me about' questions call the "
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

    _VLM_ANSWER_INSTRUCTION = VISION_INSTRUCTION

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
        "area_profile": "Profiling the selected area…",
        "area_flags": "Checking programme flags…",
        "object_counts": "Reading object counts…",
        "pixel_change": "Measuring pixel change…",
        "change_regions": "Reading the change regions and their classifier labels…",
        "object_changes": "Comparing object counts…",
        "dataset_info": "Reading the loaded dataset…",
        "band_stats": "Reading band statistics…",
        "spectral_index": "Computing the spectral index…",
        "attribute_profile": "Profiling the attribute table…",
        "feature_lookup": "Looking up features…",
    }

    @staticmethod
    def _requests_image_classification(user_text: str) -> bool:
        """Whether the analyst explicitly asks for a model label or score."""
        text = user_text.lower()
        return any(phrase in text for phrase in (
            "classify this", "classify the image", "classify this image",
            "classification of this", "predicted class", "prediction for this",
            "what class", "which class", "model assign", "checkpoint predict",
            "classifier predict", "confidence score", "model confidence",
        ))

<<<<<<< HEAD
    def _prefetch(self, user_text: str,
                  spec: AgentSpec | None = None) -> Iterator[dict[str, Any]]:
=======
    def _prefetch(self, user_text: str) -> Iterator[dict[str, Any]]:
>>>>>>> 5ac4e3a (SatSceneUIUpdate)
        """Yield a status event per intent-matched tool, then the results.

        Only tools in the agent's allow-list are run; an agent with
        ``default_tools`` falls back to those when nothing matches. The
        vision model's image prefill happens after these lookups, so every
        step reports what it is doing instead of leaving the UI on generic
        thinking dots. Returns ``(trace, fetched)`` to the caller.
        """
        if spec is not None and spec.id == "reporter":
            tools = [(name, dict(args)) for name, args in spec.default_tools]
        else:
            tools = suggest_tools(user_text, limit=4)
            if spec is not None:
                tools = [item for item in tools if item[0] in spec.tools]
                if not tools:
                    defaults = [(name, dict(args)) for name, args in spec.default_tools]
                    usable = [item for item in defaults if self.toolkit.available(item[0])]
                    # fall back to every default only when none has data, so the
                    # answer can say which step produces it
                    tools = usable or (defaults if spec.id != "scene_analyst" else [])
            tools = tools[:2]
        tools = [self._tool_args(user_text, name, args) for name, args in tools]
        if (spec is not None and "object_changes" in spec.tools
                and any(name == "object_counts" for name, _args in tools)
                and all(name != "object_changes" for name, _args in tools)
                and self.toolkit.available("object_changes")
                and any(word in user_text.lower() for word in _TEMPORAL_WORDS)):
            # "how many ships, and how did that change?" needs both dates' counts;
            # without them a small model guesses the direction of the change
            tools.append(("object_changes", {}))
        if (spec is not None and spec.id == "change_analyst"
                and all(name != "change_regions" for name, _args in tools)
                and self.toolkit.available("change_regions")):
            # the per-region pixel + classifier evidence is what lets the
            # answer say what changed where, not only how much
            tools.append(("change_regions", {}))
        if (spec is not None and spec.id in ("raster_analyst", "vector_analyst")
                and all(name != "dataset_info" for name, _args in tools)):
            # the dataset overview (totals, extent, CRS) grounds every data answer
            tools.insert(0, ("dataset_info", {}))
        labeled = any(row.get("true_class") for row in
                      self.toolkit.summary.get("tile_rows", []))
        if labeled and (spec is None or "evaluation_metrics" in spec.tools) and any(
                word in user_text.lower() for word in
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
            fetched[name] = self.toolkit.call(name, args)
            trace.append({"tool": name, "prefetched": True})
        return trace, fetched

    def _tool_args(self, user_text: str, name: str,
                   args: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        """Fill tool arguments the question names (a field, an object class)."""
        text = user_text.lower()
        if name in ("attribute_profile", "feature_lookup") and self.toolkit.geodata:
            fields = (self.toolkit.geodata.get("summary") or {}).get("fields") or {}
            for field_name in sorted(fields, key=len, reverse=True):
                if re.search(r"(?<![a-z0-9_])" + re.escape(field_name.lower())
                             + r"(?![a-z0-9_])", text):
                    args = {**args, "field": field_name}
                    break
        if name == "object_counts":
            for label in ("small vehicle", "large vehicle", "plane", "helicopter", "ship",
                          "storage tank", "swimming pool", "tennis court", "bridge"):
                if label in text:
                    args = {**args, "class": label}
                    break
        return name, args

    def _trim_history(self) -> None:
        if len(self.messages) > self.history_limit + 2:
            self.messages = self.messages[-(self.history_limit + 2):]

    def send_stream(self, user_text: str, max_steps: int = 4,
                    images: list[str] | None = None,
                    agent: str | None = None) -> Iterator[dict[str, Any]]:
        """Yield progress events for one analyst message.

        Events: ``{"type": "agent", "agent": {...}}`` naming the agent that
        answers and why, ``{"type": "status", "message": ...}`` while lookups
        and prefill run, ``{"type": "trace", "trace": [...]}`` as soon as the
        lookup tools have run, ``{"type": "token", "text": ...}`` for every
        generated chunk, and finally ``{"type": "done", ...}`` carrying the
        complete answer. ``images`` are file paths the vision model looks at;
        ``agent`` pins an agent id instead of automatic routing.
        """
        decision = route_question(user_text, has_image=bool(images), override=agent,
                                  context=self.toolkit.routing_context())
        spec = decision.agent
        self.messages.append({"role": "user", "content": user_text})
        yield {"type": "agent", "agent": decision.public()}
        if spec.id == "assistant":
            yield from self._assistant_stream(user_text, images, decision)
            return

        yield {"type": "status", "message": "Checking the current analysis…"}
        trace, fetched = yield from self._prefetch(user_text, spec)
        if images:
            trace.append({"tool": "visual_inspection", "prefetched": True})
            classifier = self.toolkit.image_classifier_fn
<<<<<<< HEAD
            if classifier:
                # the scene classifier and the vision model see the same image,
                # so the answer can cross-check one against the other
=======
            if classifier and self._requests_image_classification(user_text):
>>>>>>> 5ac4e3a (SatSceneUIUpdate)
                yield {"type": "status",
                       "message": "Running the selected scene classifier…"}
                try:
                    fetched["attached_image_classification"] = classifier(images[0])
                    trace.append({"tool": "attached_image_classification",
                                  "prefetched": True})
                except Exception as error:
                    fetched["attached_image_classification"] = {
                        "unavailable": f"{type(error).__name__}: {error}"}
<<<<<<< HEAD
        missing = [value["unavailable"] for value in fetched.values()
                   if isinstance(value, dict) and value.get("unavailable")]
        if fetched and not images and len(missing) == len(fetched):
            # Nothing to ground on: say which Studio step produces the data
            # instead of letting the model turn "no data" into "zero found".
            answer = ("I can't answer that from recorded data yet.\n\n"
                      + "\n".join(f"- {text}" for text in dict.fromkeys(missing)))
            yield {"type": "trace", "trace": trace}
            yield {"type": "token", "text": answer}
            self.messages.append({"role": "assistant", "content": answer})
            self._trim_history()
            yield {"type": "done", "answer": answer, "trace": trace,
                   "fallback": False, "agent": decision.public()}
            return
        context_image = None
        if (not images and self.is_vlm and spec.id == "change_analyst"
                and self.toolkit.area and self.toolkit.change_image
                and Path(self.toolkit.change_image).is_file()):
            # change questions look at both dates side by side, with the
            # change regions numbered as in the change_regions data
            context_image = "change"
            images = [self.toolkit.change_image]
            trace.append({"tool": "before_after_composite", "prefetched": True})
        elif (not images and self.is_vlm and spec.id == "scene_analyst"
                and self.toolkit.area and self.toolkit.context_image
                and Path(self.toolkit.context_image).is_file()):
            # area questions can look at the selected area itself
            context_image = "area"
            images = [self.toolkit.context_image]
            trace.append({"tool": "area_preview_image", "prefetched": True})
=======
>>>>>>> 5ac4e3a (SatSceneUIUpdate)
        yield {"type": "trace", "trace": trace}

        if self.is_vlm:
            messages = self._vlm_messages(user_text, fetched, images, spec,
                                          context_image=context_image or False)
            budget = CHAT_ANSWER_TOKENS if spec.id == "scene_analyst" else spec.max_tokens
            parts: list[str] = []
            if self.stream_fn is not None:
                yield {"type": "status", "message": spec.status}
                for chunk in self.stream_fn(messages, max_tokens=budget,
                                             images=images):
                    if not parts:
                        chunk = chunk.lstrip()  # skip leading whitespace chunks
                        if not chunk:
                            continue
                    parts.append(chunk)
                    yield {"type": "token", "text": chunk}
                raw = "".join(parts)
            else:
                raw = self.chat_fn(messages, max_tokens=budget,
                                   images=images).strip()
                yield {"type": "token", "text": raw}
            answer = _strip_envelope(raw)
            self.messages.append({"role": "assistant", "content": answer})
            self._trim_history()
            yield {"type": "done", "answer": answer, "trace": trace,
                   "fallback": False, "agent": decision.public()}
            return

        outcome = self._answer_with_tools(fetched, trace, max_steps)
        yield {"type": "token", "text": outcome["answer"]}
        yield {"type": "done", "answer": outcome["answer"],
               "trace": outcome["trace"], "fallback": False,
               "agent": decision.public()}

    def _conversation(self, turns: int) -> list[dict[str, str]]:
        """Recent user/assistant turns, without tool protocol messages."""
        if turns <= 0:
            return []
        plain = [turn for turn in self.messages[:-1]
                 if turn.get("role") in ("user", "assistant") and turn.get("content")
                 and not str(turn["content"]).startswith(
                     ("Pre-fetched tool observations", "Tool '", '{"tool"'))]
        return [{"role": turn["role"], "content": str(turn["content"])}
                for turn in plain[-2 * turns:]]

    def _assistant_stream(self, user_text: str, images: list[str] | None,
                          decision: RouteDecision) -> Iterator[dict[str, Any]]:
        """General assistant: the question goes straight to the model.

        No session digest, tool results or satellite rules are added, so the
        model can answer any kind of question at full length.
        """
        spec = decision.agent
        messages = ([{"role": "system", "content": spec.instruction}]
                    + self._conversation(spec.history_turns)
                    + [{"role": "user", "content": user_text}])
        yield {"type": "trace", "trace": []}
        yield {"type": "status", "message": spec.status}
        parts: list[str] = []
        if self.stream_fn is not None:
            for chunk in self.stream_fn(messages, max_tokens=spec.max_tokens,
                                         images=images):
                if not parts:
                    chunk = chunk.lstrip()
                    if not chunk:
                        continue
                parts.append(chunk)
                yield {"type": "token", "text": chunk}
            raw = "".join(parts)
        else:
            raw = (self.chat_fn(messages, max_tokens=spec.max_tokens, images=images)
                   if self.is_vlm else self.chat_fn(messages))
            raw = str(raw).strip()
            yield {"type": "token", "text": raw}
        answer = _strip_envelope(raw)
        self.messages.append({"role": "assistant", "content": answer})
        self._trim_history()
        yield {"type": "done", "answer": answer, "trace": [], "fallback": False,
               "agent": decision.public()}

    def send(self, user_text: str, max_steps: int = 4,
             images: list[str] | None = None,
             agent: str | None = None) -> dict[str, Any]:
        """Answer one analyst message; returns ``{"answer", "trace", "agent"}``."""
        outcome: dict[str, Any] = {}
        for event in self.send_stream(user_text, max_steps=max_steps,
                                      images=images, agent=agent):
            if event["type"] == "done":
                outcome = event
        return {"answer": outcome["answer"], "trace": outcome["trace"],
                "agent": outcome.get("agent")}

    def _vlm_messages(self, user_text: str, fetched: dict[str, Any],
                      images: list[str] | None,
                      spec: AgentSpec | None = None,
                      context_image: bool | str = False) -> list[dict[str, str]]:
        """Prompt for the vision model: persona, recent turns, data and rules last.

        Small models follow their most recent instruction best, so the data
        comes first and the question with its short rules comes last. The
        chat template attaches the image to this final user message.
        """
        spec = spec or AGENTS["vision"]
        if spec.id == "reporter":
            return [
                {"role": "system", "content": spec.instruction},
                {"role": "user", "content":
                    "Recorded session data:\n"
                    + self.toolkit._trim(fetched, budget=4200)
                    + f"\n\nAnalyst request: {user_text}\n\nWrite the analysis report now."},
            ]
        messages: list[dict[str, str]] = [
            {"role": "system", "content": spec.instruction}]
        for turn in self.messages[:-1][-_VLM_HISTORY_TURNS:]:
            if turn.get("role") in ("user", "assistant") and turn.get("content"):
                messages.append({"role": turn["role"], "content": str(turn["content"])})

        summary = self.toolkit.summary or {}
        rows = summary.get("tile_rows") or []
        total_tiles = int(summary.get("tiles") or len(rows) or 0)
        per_class = summary.get("per_class") or {}
        session_context = None
        if spec.uses_session and (total_tiles > 0 or per_class):
            denominator = max(total_tiles, 1)
            confidences = []
            for row in rows:
                try:
                    confidences.append(float(row.get("confidence")))
                except (TypeError, ValueError):
                    continue
            session_context = {
                "run": summary.get("run"),
                "model_name": summary.get("model_name"),
                "crs": summary.get("crs"),
                "tile_count": total_tiles,
                "class_mix": {
                    name: {
                        "tiles": int(count),
                        "share": round(float(count) / denominator, 3),
                    }
                    for name, count in sorted(
                        per_class.items(), key=lambda item: (-item[1], item[0])
                    )[:8]
                },
                "confidence": {
                    "mean": round(sum(confidences) / len(confidences), 3)
                    if confidences else None,
                    "min": round(min(confidences), 3) if confidences else None,
                    "max": round(max(confidences), 3) if confidences else None,
                },
                "flagged_tiles": sum(bool(row.get("low_confidence")) for row in rows),
            }

        blocks = []
        if context_image == "change":
            blocks.append("Attached is the selected area on both dates side by side "
                          "(left = before, right = after, north up). Coloured boxes "
                          "numbered N mark change region N from change_regions in the "
                          "data below. Look inside the boxes to say what visibly "
                          "changed (for example a new building, cleared land, filled "
                          "water) and whether it agrees with the region's change type "
                          "and classifier labels.")
        elif context_image:
            blocks.append("Attached is a true-colour preview of the selected map area "
                          "(north up). Use it to describe what is visible, and keep "
                          "visual observations separate from the recorded numbers.")
        elif images:
            blocks.append("The analyst attached a satellite or aerial image. "
                          "Inspect the image itself; do not infer details that are "
                          "too small or unclear to resolve.")
        if session_context:
            blocks.append(
                "Current SatScene session context (aggregate context, not "
                "necessarily specific to the attached image). Only connect "
                "these metrics to the image if the analyst says it belongs to "
                "this active session:\n"
                + json.dumps(session_context, ensure_ascii=False)
            )
        if fetched:
            budget = 1200 if spec.id == "vision" else 3000
            blocks.append("Recorded analysis data:\n"
                          + self.toolkit._trim(fetched, budget=budget))
        elif not session_context:
            blocks.append("No recorded classifier or AOI session data is "
                          "available for this question.")
        blocks.append(f"Analyst question: {user_text}")
        rules = [
            "Answer the question directly first. Then give up to 3 concise "
            "supporting observations and a limitation when relevant.",
            "Use only supplied model numbers; never invent scores, counts, "
            "coordinates, or measurements.",
        ]
        if (images and not context_image) or spec.id == "vision":
            rules += [
                "Keep visual observations, classifier predictions, and YOLO "
                "detections clearly separate.",
                "If the attached image and model outputs disagree, describe the "
                "disagreement rather than forcing them to match.",
                "Do not treat detector boxes as confirmed objects or verified counts.",
            ]
        if "change_regions" in fetched:
            rules.append("When listing changes, refer to regions by their number (#1, "
                         "#2…) with type, area and the classifier's before → after "
                         "label; call the classifier labels model opinions. Lead with "
                         "real changes; mention shadow or water effects only as caveats.")
        if context_image:
            rules.append("Combine the two sources: say what you see in the image and "
                         "what the scene classifier and detector recorded, and point "
                         "out where they agree or disagree.")
        if session_context:
            rules.append("Do not treat session-level class shares as pixel-level "
                         "land-cover percentages or as results for one image.")
        if "verify_candidates" in fetched:
            rules.append("Tiles to verify are the LOWEST-confidence (flagged) "
                         "ones, never the most confident ones.")
        if "attached_image_classification" in fetched:
            rules.append("attached_image_classification is the selected local "
                         "checkpoint's prediction for this exact attached image. "
                         "Report its predicted class and confidence when relevant, "
                         "and label it as a model prediction, not verified truth. "
                         "If it is marked unavailable, say the checkpoint result "
                         "could not be retrieved.")
        rules.append("Do not repeat the question, the rules or the data. "
                     "Write clear Markdown.")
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
