"""YAML inheritance, explicit overrides and validation (no torch import)."""
from copy import deepcopy
from pathlib import Path
import math

import yaml


def merge(base, update):
    result = deepcopy(base)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def _read(path, seen):
    path = Path(path).resolve()
    if path in seen:
        raise ValueError(f"Configuration inheritance cycle: {path}")
    with path.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Expected a mapping in {path}")
    parent = config.pop("_base_", None)
    return merge(_read(path.parent / parent, seen | {path}), config) if parent else config


def _check_keys(config, schema, prefix=""):
    missing = set(schema) - set(config)
    if missing:
        raise ValueError(f"Missing configuration keys under {prefix or 'root'}: {sorted(missing)}")
    for key, value in config.items():
        name = f"{prefix}.{key}" if prefix else key
        if key not in schema:
            raise ValueError(f"Unknown configuration key: {name}")
        if isinstance(schema[key], dict):
            if not isinstance(value, dict):
                raise ValueError(f"Expected a mapping for {name}")
            _check_keys(value, schema[key], name)
        elif value is None and name in {"model.top_k", "audio.allow_windowed_npy"}:
            continue
        elif isinstance(schema[key], bool):
            if type(value) is not bool:
                raise ValueError(f"{name} must be a YAML boolean")
        elif isinstance(schema[key], float):
            if isinstance(value, bool):
                raise ValueError(f"{name} must be numeric")
            try:
                config[key] = float(value)
            except (TypeError, ValueError):
                raise ValueError(f"{name} must be numeric") from None
            if not math.isfinite(config[key]):
                raise ValueError(f"{name} must be finite")
        elif type(schema[key]) is int and type(value) is not int:
            raise ValueError(f"{name} must be an integer")
        elif isinstance(schema[key], str) and not isinstance(value, str):
            raise ValueError(f"{name} must be a string")


def validate(config):
    schema_path = Path(__file__).with_name("defaults.yaml")
    schema = yaml.safe_load(schema_path.read_text())
    _check_keys(config, schema)
    if set(config) != set(schema):
        raise ValueError("Configuration must inherit configs/base.yaml")
    for group, key in [("training", "epochs"), ("training", "batch_size"),
                       ("training", "eval_batch_size"), ("training", "accumulation_steps"),
                       ("training", "patience"), ("model", "n_layers")]:
        value = config[group][key]
        if type(value) is not int or value < 1:
            raise ValueError(f"{group}.{key} must be a positive integer")
    training, model, data = config["training"], config["model"], config["data"]
    for key in ("p_av", "p_video"):
        if not isinstance(training[key], (int, float)) or not 0 <= training[key] <= 1:
            raise ValueError(f"training.{key} must be between 0 and 1")
    if training["p_av"] + training["p_video"] > 1:
        raise ValueError("p_av + p_video must not exceed 1 (remaining probability is audio)")
    if model["top_k"] is not None and (type(model["top_k"]) is not int or model["top_k"] < 1):
        raise ValueError("model.top_k must be a positive integer or null (all tokens)")
    if model["fusion"] not in {"moe", "concat", "selfattn", "crossattn"}:
        raise ValueError("Invalid model.fusion")
    if model["moe_route"] not in {"mode_top1_general", "general_only", "shared", "soft"}:
        raise ValueError("Invalid model.moe_route")
    if model["moe_route"] == "soft" and model["n_ffn"] not in {3, 5}:
        raise ValueError("Soft routing requires n_ffn=3 or 5")
    if training["class_weighting"] not in {"none", "positive_ratio"}:
        raise ValueError("class_weighting must be none or positive_ratio")
    if training["loss"] not in {"bce", "ce"}:
        raise ValueError("training.loss must be bce or ce")
    if training["selection_metric"] not in {"mAP", "accuracy"}:
        raise ValueError("Invalid selection_metric")
    if model["architecture"] not in {"paper", "archive"}:
        raise ValueError("model.architecture must be paper or archive")
    if training["selection_policy"] not in {"best_validation", "final_epoch"}:
        raise ValueError("Unknown selection_policy")
    if training["selection_policy"] == "final_epoch":
        if training["allow_test_selection"] or training["evaluate_test_each_epoch"]:
            raise ValueError("Final-epoch training evaluates the test set only after training")
    elif not data["val_split"]:
        raise ValueError("A validation split is required for best_validation")
    if model["architecture"] == "paper":
        if training["allow_test_selection"] or training["evaluate_test_each_epoch"]:
            raise ValueError("Manuscript recipes reserve test data for final evaluation")
        if model["av_pool"] != "all":
            raise ValueError("The paper architecture pools all fused tokens")
        if model["moe_route"] == "soft":
            raise ValueError("Soft routing is supported by the archive architecture")
    if training["early_stopping"] not in {"av", "legacy_multi", "conference_main", "table3_ablation"}:
        raise ValueError("Unknown early_stopping protocol")
    if data["val_split"] == data["test_split"] and not training["allow_test_selection"]:
        raise ValueError("Test-set selection requires explicit training.allow_test_selection=true")
    for key in ("lr", "audio_lr_multiplier", "grad_clip_norm"):
        value = float(training[key])
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"training.{key} must be positive and finite")
    for key in ("weight_decay", "router_balance_weight", "min_delta"):
        value = float(training[key])
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"training.{key} must be nonnegative and finite")
    if type(training["num_workers"]) is not int or training["num_workers"] < 0:
        raise ValueError("num_workers must be a nonnegative integer")
    for key in ("frames", "size"):
        if type(config["video"][key]) is not int or config["video"][key] <= 0:
            raise ValueError(f"video.{key} must be a positive integer")
    if config["video"]["sample"] not in {"first", "uniform"}:
        raise ValueError("Invalid video.sample")
    if config["audio"]["frontend"] not in {"kaldi_fbank", "official_logmel", "paper_logmel"}:
        raise ValueError("Invalid audio.frontend")
    if config["audio"]["backbone"] not in {"imagenet_mobilenet_v2", "official_mv2"}:
        raise ValueError("Invalid audio.backbone")
    if config["audio"]["backbone"] == "official_mv2" and config["audio"]["frontend"] != "official_logmel":
        raise ValueError("official_mv2 requires official_logmel")
    if config["audio"]["frontend"] == "paper_logmel":
        audio = config["audio"]
        if not (0 <= audio["fmin"] < audio["fmax"] <= audio["sample_rate"] / 2):
            raise ValueError("paper_logmel requires 0 <= fmin < fmax <= Nyquist")
        if not 0 < audio["hop_size"] <= audio["window_size"]:
            raise ValueError("paper_logmel requires 0 < hop_size <= window_size")
    if config["video"]["backbone"] not in {"fastvit_t8", "fastvit", "resnet18", "r18"}:
        raise ValueError("Invalid video.backbone")
    for key in ("sample_rate", "fbank_length", "mel_bins", "window_size", "hop_size", "time_frames"):
        if config["audio"][key] <= 0:
            raise ValueError(f"audio.{key} must be positive")
    if model["audio_pool"] not in {"audio", "all"} or model["av_pool"] not in {"video", "all"}:
        raise ValueError("Invalid pooling mode")
    if model["n_bot"] < 0 or model["n_ffn"] < 1 or model["video_pos_tokens"] < 1:
        raise ValueError("Invalid model token/expert count")
    for key in ("embed_dim", "adapter_hidden", "ffn_hidden", "num_heads", "router_hidden"):
        if model[key] < 1:
            raise ValueError(f"model.{key} must be positive")
    if model["embed_dim"] % model["num_heads"] or not 0 <= model["dropout"] < 1:
        raise ValueError("embed_dim must be divisible by num_heads; dropout must be in [0, 1)")
    if training["save_every"] < 0 or float(training["adam_eps"]) <= 0:
        raise ValueError("Invalid save_every or adam_eps")
    betas = training["adam_betas"]
    if not isinstance(betas, list) or len(betas) != 2 or any(type(x) not in (int, float) or not 0 <= x < 1 for x in betas):
        raise ValueError("adam_betas requires two numbers in [0, 1)")
    return config


def load_config(path, overrides=()):
    config = _read(path, set())
    # Resolved configs written by earlier releases predate the architecture tag.
    # Their checkpoint tensors use the archive layout and the then-current trainer.
    model = config.get("model", {})
    if model and "architecture" not in model:
        model["architecture"] = "archive"
        config["training"].setdefault("selection_policy", "best_validation")
        config["training"].setdefault("class_weighting", "positive_ratio")
        config["training"].setdefault("normalize_partial_accumulation", True)
        config["training"].setdefault("evaluate_test_each_epoch", False)
        config["audio"].setdefault("wav_root", "")
        config["audio"].setdefault("allow_windowed_npy", None)
    for expression in overrides:
        if "=" not in expression:
            raise ValueError(f"Expected key=value, got {expression!r}")
        name, raw = expression.split("=", 1)
        keys = name.split(".")
        node = config
        for key in keys[:-1]:
            if key not in node or not isinstance(node[key], dict):
                raise ValueError(f"Unknown override: {name}")
            node = node[key]
        if keys[-1] not in node:
            raise ValueError(f"Unknown override: {name}")
        node[keys[-1]] = yaml.safe_load(raw)
    return validate(config)


def write_config(path, config):
    Path(path).write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
