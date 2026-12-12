"""Training and same-checkpoint evaluation for all three input modalities."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .config import load_config, write_config
from .checkpoint import load_checkpoint
from .data import ClipAVDataset
from .metrics import compute_metrics
from .model import MATMoE, sample_moe_mode

MODES = ("av", "video", "audio")


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def get_device(name):
    return torch.device("cuda" if torch.cuda.is_available() else "cpu") if name == "auto" else torch.device(name)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_dataset(config, split):
    dataset = ClipAVDataset(config["data"]["root"], split,
                            profile={"audio": config["audio"], "video": config["video"]})
    if not dataset.rows or not dataset.actions:
        raise ValueError(f"Empty split or categories: {split}")
    if len(set(dataset.actions)) != len(dataset.actions):
        raise ValueError("Duplicate category names")
    ids = [row["clip_id"] for row in dataset.rows]
    if len(set(ids)) != len(ids):
        raise ValueError(f"Duplicate clip IDs in {split}")
    for row in dataset.rows:
        labels = [int(row[action]) for action in dataset.actions]
        if any(value not in (0, 1) for value in labels):
            raise ValueError(f"Non-binary label in {row['clip_id']}")
        if config["training"]["loss"] == "ce" and sum(labels) != 1:
            raise ValueError("Cross-entropy requires exactly one positive class per row")
    return dataset


def make_loader(dataset, config, train=False):
    options = config["training"]
    loader = DataLoader(dataset, batch_size=options["batch_size" if train else "eval_batch_size"],
                        shuffle=train, num_workers=options["num_workers"],
                        pin_memory=get_device(config["device"]).type == "cuda",
                        drop_last=train and options["drop_last"])
    if len(loader) == 0:
        raise ValueError("No training batches: reduce batch_size or set drop_last=false")
    return loader


def build_model(config, actions, initialize=True):
    audio, video = deepcopy(config["audio"]), deepcopy(config["video"])
    if not initialize:
        audio["pretrained"] = video["pretrained"] = False
    return MATMoE(len(actions), class_names=actions, audio_cfg=audio, video_cfg=video, **config["model"])


def make_criterion(config, dataset, device):
    if config["training"]["loss"] == "ce":
        return nn.CrossEntropyLoss()
    if config["training"].get("class_weighting", "positive_ratio") == "none":
        return nn.BCEWithLogitsLoss()
    labels = np.array([[int(row[name]) for name in dataset.actions] for row in dataset.rows])
    positives = labels.sum(axis=0)
    weight = (len(labels) - positives) / np.maximum(positives, 1)
    return nn.BCEWithLogitsLoss(pos_weight=torch.as_tensor(weight, dtype=torch.float32, device=device))


def batch_to_device(sample, device):
    return (sample["audio_input"].to(device, non_blocking=True),
            sample["image"].to(device, non_blocking=True), sample["GT"].to(device))


@torch.no_grad()
def evaluate(model, loader, device, actions, loss_name, amp=False, criterion=None):
    model.eval()
    results = {}
    for mode in MODES:
        labels, probabilities, losses = [], [], []
        for sample in loader:
            audio, video, target = batch_to_device(sample, device)
            with torch.autocast(device_type=device.type, enabled=amp and device.type == "cuda"):
                logits = model(audio, video, moe_available=mode)
                if criterion is not None:
                    loss = criterion(logits, target.argmax(-1) if loss_name == "ce" else target)
                    losses.append(float(loss))
            probability = logits.float().softmax(-1) if loss_name == "ce" else logits.float().sigmoid()
            labels.append(target.cpu().numpy())
            probabilities.append(probability.cpu().numpy())
        results[mode] = compute_metrics(np.concatenate(labels), np.concatenate(probabilities), actions,
                                       float(np.mean(losses)) if losses else None)
    return results


def summarize_scores(results, metric):
    """Return the three input scores and their arithmetic mean (fractions)."""
    scores = {mode: results[mode][metric] for mode in MODES}
    return {"metric": metric, **scores, "mean": sum(scores.values()) / len(scores)}


class Selection:
    """AV selection plus the documented legacy multi-monitor early stopping."""
    def __init__(self, options):
        self.options = options
        self.best_av = self.best_audio = -float("inf")
        self.best_joint = None
        self.best_over_mean = -float("inf")
        self.bad_epochs = 0

    def update(self, metrics):
        metric, delta = self.options["selection_metric"], self.options["min_delta"]
        values = [metrics[mode][metric] for mode in MODES]
        if not all(np.isfinite(value) for value in values):
            raise ValueError("Non-finite selection metric")
        tags = []
        if values[0] > self.best_av + delta:
            self.best_av = values[0]
            tags.append("best_av")
        if values[2] > self.best_audio + delta:
            self.best_audio = values[2]
            tags.append("best_audio")
        protocol = self.options["early_stopping"]
        if self.best_joint is None:
            joint_improved = True
        elif protocol == "table3_ablation":
            joint_improved = min(values) > min(self.best_joint) + delta
        else:
            joint_improved = all(x > y + delta for x, y in zip(values, self.best_joint))
        if joint_improved:
            self.best_joint = values
            tags.append("best_joint")
        if protocol != "av":
            bars = self.options["legacy_accuracy_bars"]
            accuracy = [metrics[mode]["accuracy"] for mode in MODES]
            mean_accuracy = sum(accuracy) / len(accuracy)
            if all(value >= bars[mode] for value, mode in zip(accuracy, MODES)):
                if protocol != "conference_main" or mean_accuracy > self.best_over_mean + delta:
                    self.best_over_mean = mean_accuracy
                    tags.append("best_over_uffia")
        improved = bool(tags) if protocol in {"conference_main", "legacy_multi"} else "best_av" in tags
        self.bad_epochs = 0 if improved else self.bad_epochs + 1
        return tags


def train(config):
    options, data = config["training"], config["data"]
    out = Path(config["output_dir"])
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Output directory is nonempty; choose a new output_dir: {out}")
    set_seed(config["seed"])
    device = get_device(config["device"])
    torch.backends.cudnn.benchmark = options["cudnn_benchmark"]
    train_set = make_dataset(config, data["train_split"])
    selection_policy = options.get("selection_policy", "best_validation")
    fixed_epoch = selection_policy == "final_epoch"
    val_set = None if fixed_epoch else make_dataset(config, data["val_split"])
    test_set = val_set if val_set is not None and data["val_split"] == data["test_split"] else make_dataset(config, data["test_split"])
    sets = [dataset for dataset in (train_set, val_set, test_set) if dataset is not None]
    for i, left in enumerate(sets):
        for right in sets[i + 1:]:
            if left is right:
                continue
            if set(row["clip_id"] for row in left.rows) & set(row["clip_id"] for row in right.rows):
                raise ValueError("Train/validation/test clip IDs overlap")
    if val_set is test_set:
        print("Protocol: legacy test-set selection; scores are not independent held-out estimates.", flush=True)
    train_loader = make_loader(train_set, config, train=True)
    val_loader = None if val_set is None else make_loader(val_set, config)
    model = build_model(config, train_set.actions).to(device)
    criterion = make_criterion(config, train_set, device)
    if options["freeze_audio_encoder"]:
        model.audio_net.requires_grad_(False)
    audio_ids = {id(p) for p in model.audio_net.parameters()}
    audio = [p for p in model.parameters() if p.requires_grad and id(p) in audio_ids]
    other = [p for p in model.parameters() if p.requires_grad and id(p) not in audio_ids]
    groups = [{"params": other, "lr": options["lr"]}]
    if audio:
        groups.append({"params": audio, "lr": options["lr"] * options["audio_lr_multiplier"]})
    optimizer = torch.optim.AdamW(groups, lr=options["lr"], weight_decay=options["weight_decay"],
                                 betas=tuple(options["adam_betas"]), eps=options["adam_eps"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=options["epochs"])
    scaler = torch.amp.GradScaler("cuda", enabled=options["amp"] and device.type == "cuda")
    selection = Selection(options)
    out.mkdir(parents=True, exist_ok=True)
    write_config(out / "config.yaml", config)
    split_names = {data["train_split"], data["test_split"]}
    if val_set is not None:
        split_names.add(data["val_split"])
    split_hashes = {name: hashlib.sha256((Path(data["root"]) / "splits" / f"{name}.csv").read_bytes()).hexdigest()
                    for name in split_names}
    write_json(out / "protocol.json", {"split_sha256": split_hashes, "classes": train_set.actions,
                                      "test_used_for_selection": val_set is test_set,
                                      "selection_policy": selection_policy, "architecture": config["model"]["architecture"],
                                      "torch_version": str(torch.__version__)})
    accumulation = options["accumulation_steps"]
    history, best_record = [], None
    for epoch in range(1, options["epochs"] + 1):
        model.train()
        if options["freeze_audio_encoder"]:
            model.audio_net.eval()
        optimizer.zero_grad(set_to_none=True)
        total_loss, mode_counts = 0.0, dict.fromkeys(MODES, 0)
        for step, sample in enumerate(train_loader, 1):
            audio, video, target = batch_to_device(sample, device)
            mode = sample_moe_mode(options["p_av"], options["p_video"])
            mode_counts[mode] += 1
            with torch.autocast(device_type=device.type, enabled=options["amp"] and device.type == "cuda"):
                prediction = model(audio, video, moe_available=mode, return_aux=True)
                loss = criterion(prediction["logits"], target.argmax(-1) if options["loss"] == "ce" else target)
                loss = loss + options["router_balance_weight"] * prediction["router_balance_loss"]
                group_start = ((step - 1) // accumulation) * accumulation
                group_size = min(accumulation, len(train_loader) - group_start)
                divisor = group_size if options["normalize_partial_accumulation"] else accumulation
                scaled_loss = loss / divisor
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite training loss at epoch {epoch}, step {step}")
            scaler.scale(scaled_loss).backward()
            total_loss += float(loss.detach())
            if step % accumulation == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), options["grad_clip_norm"])
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
        scheduler.step()
        record = {"epoch": epoch, "train_loss": total_loss / len(train_loader), "mode_counts": mode_counts,
                  "lr": optimizer.param_groups[0]["lr"]}
        tags = []
        if val_loader is not None:
            record["validation"] = evaluate(model, val_loader, device, train_set.actions,
                                            options["loss"], options["amp"], criterion)
            tags = selection.update(record["validation"])
            if "best_av" in tags:
                best_record = record
            if options["evaluate_test_each_epoch"] and test_set is not val_set:
                record["test"] = evaluate(model, make_loader(test_set, config), device, train_set.actions,
                                          options["loss"], options["amp"], criterion)
        history.append(record)
        payload = {"model": model.state_dict(), "epoch": epoch, "record": record,
                   "config": config, "classes": train_set.actions}
        for tag in tags:
            torch.save(payload, out / f"{tag}.pt")
        torch.save(payload, out / "last.pt")
        if options["save_every"] and epoch % options["save_every"] == 0:
            torch.save(payload, out / f"epoch_{epoch:03d}.pt")
        with (out / "history.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        write_json(out / "results.json", {"status": "training", "best_av": best_record, "history": history})
        metric = options["selection_metric"]
        message = f"epoch={epoch}/{options['epochs']} loss={record['train_loss']:.4f}"
        if val_loader is not None:
            scores = " ".join(f"{mode}={100 * record['validation'][mode][metric]:.2f}" for mode in MODES)
            message += f" {metric}(%) {scores}"
        print(message, flush=True)
        if not fixed_epoch and selection.bad_epochs >= options["patience"]:
            break
    selected_file = "last.pt" if fixed_epoch else "best_av.pt"
    selected_record = history[-1] if fixed_epoch else best_record
    checkpoint = load_checkpoint(out / selected_file)
    model.load_state_dict(checkpoint["model"], strict=True)
    if val_set is test_set:
        test = selected_record["validation"]
    elif "test" in selected_record:
        test = selected_record["test"]
    else:
        test = evaluate(model, make_loader(test_set, config), device, train_set.actions,
                        options["loss"], options["amp"], criterion)
    write_json(out / "results.json", {"status": "complete", "best_av": best_record, "test": test,
                                      "selected_checkpoint": selected_file, "selected_epoch": selected_record["epoch"],
                                      "architecture": config["model"]["architecture"], "selection_policy": selection_policy,
                                      "test_summary": summarize_scores(test, options["selection_metric"]),
                                      "test_used_for_selection": val_set is test_set, "history": history})
    print(f"Finished: {out / 'results.json'}", flush=True)


def evaluate_checkpoint(args):
    checkpoint = load_checkpoint(args.checkpoint)
    config = checkpoint.get("config")
    if config is None:
        if not args.config:
            raise ValueError("Supply --config for checkpoints without an embedded config. Historical runs use configs/archive/.")
        config = load_config(args.config)
    elif args.config:
        raise ValueError("This checkpoint embeds its config; use --data-root or --source-path to relocate inputs")
    config = deepcopy(config)
    # Pre-paper releases embedded the archive architecture without a version tag.
    config["model"].setdefault("architecture", "archive")
    config["device"] = args.device
    if args.data_root:
        config["data"]["root"] = args.data_root
    if args.source_path:
        config["audio"]["source_path"] = args.source_path
    dataset = make_dataset(config, args.split)
    if "classes" in checkpoint and checkpoint["classes"] != dataset.actions:
        raise ValueError("Dataset category order differs from the checkpoint")
    device = get_device(args.device)
    model = build_model(config, dataset.actions, initialize=False).to(device)
    try:
        model.load_state_dict(checkpoint["model"], strict=True)
    except RuntimeError as error:
        raise ValueError(f"Checkpoint tensors do not match the {config['model']['architecture']} model. "
                         "Check the dataset and architecture. Historical runs use configs/archive/.") from error
    result = evaluate(model, make_loader(dataset, config), device, dataset.actions,
                      config["training"]["loss"], config["training"]["amp"])
    write_json(args.output, {"checkpoint": str(args.checkpoint), "epoch": checkpoint.get("epoch"),
                            "architecture": config["model"]["architecture"], "split": args.split, "metrics": result,
                            "summary": summarize_scores(result, config["training"]["selection_metric"]),
                            "classes": dataset.actions})
    print(json.dumps(result, ensure_ascii=False, indent=2))
