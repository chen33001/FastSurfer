"""Single-plane VINN fine-tuning with complete-volume validation and coherent resume."""

import json
import os
import platform
import random
import subprocess
import uuid
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from FastSurferCNN.models.losses import get_loss_func
from FastSurferCNN.models.networks import build_model
from FastSurferCNN.models.optimizer import get_optimizer
from FastSurferCNN.utils import logging
from FastSurferCNN.utils.lr_scheduler import get_lr_scheduler
from PedVINN.data_loader.data_utils import file_sha256
from PedVINN.data_loader.dataset import PedVINNDataset
from PedVINN.data_loader.loader import get_dataloader
from PedVINN.utils.checkpoint import PRETRAINED, initialize_pretrained, load_resume, save_resume
from PedVINN.utils.metrics import is_improvement
from PedVINN.validation import validate_plane, write_validation_report

ROOT = Path(__file__).resolve().parents[1]
LOGGER = logging.get_logger(__name__)


def _write_json(path, value):
    """Replace only this run's metadata after a complete temporary-file write."""
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    with temporary.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


class TimeBudgetReached(Exception):
    """A completed-batch boundary reached the cumulative experiment time limit."""


class BudgetValidationLoader:
    def __init__(self, loader, expired):
        self.loader, self.expired = loader, expired
        self.dataset, self.sampler = loader.dataset, loader.sampler

    def __iter__(self):
        iterator = iter(self.loader)
        while True:
            if self.expired():
                raise TimeBudgetReached()
            try:
                batch = next(iterator)
            except StopIteration:
                return
            if self.expired():
                raise TimeBudgetReached()
            yield batch


class Trainer:
    """Keep one experiment directory with immutable checkpoints and session logs.

    Pause/resume uses the same configuration and whole experiment directory.
    Time is cumulative across sessions and checked at operation boundaries.
    """

    def __init__(self, cfg, data_root, weights_root, output_dir, run_id, *, resume=None):
        self.cfg = cfg
        self.data_root, self.weights_root, self.output = [
            Path(path).resolve() for path in (data_root, weights_root, output_dir)
        ]
        if self.output.is_relative_to(ROOT) or any(
            self.output.is_relative_to(path) or path.is_relative_to(self.output)
            for path in (self.data_root, self.weights_root)
        ):
            raise ValueError("Use a separate external experiment output directory")
        if not run_id or not isinstance(run_id, str):
            raise ValueError("An explicit run ID is required")
        self.device = torch.device(cfg.PEDVINN.DEVICE)
        if self.device.type not in ("cpu", "cuda") or (self.device.type == "cuda" and not torch.cuda.is_available()):
            raise ValueError("Requested training device is unavailable")
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.train_data = PedVINNDataset(self.data_root, cfg.DATA.PLANE, "training", padded_size=cfg.DATA.PADDED_SIZE)
        self.val_data = PedVINNDataset(self.data_root, cfg.DATA.PLANE, "validation", padded_size=cfg.DATA.PADDED_SIZE)
        self.train_loader, self.sampler = get_dataloader(
            self.train_data,
            cfg.TRAIN.BATCH_SIZE,
            steps_per_epoch=cfg.TRAIN.NUM_STEPS,
            seed=cfg.RNG_SEED,
            num_workers=cfg.DATA_LOADER.NUM_WORKERS,
            pin_memory=cfg.DATA_LOADER.PIN_MEMORY,
        )
        self.val_loader, _ = get_dataloader(
            self.val_data,
            cfg.TEST.BATCH_SIZE,
            num_workers=cfg.DATA_LOADER.NUM_WORKERS,
            pin_memory=cfg.DATA_LOADER.PIN_MEMORY,
        )
        fixed = cfg.clone()
        fixed.defrost()
        fixed.DATA_LOADER.NUM_WORKERS, fixed.DATA_LOADER.PIN_MEMORY = 0, False
        fixed.PEDVINN.DEVICE = "runtime"
        filename, digest = PRETRAINED[cfg.DATA.PLANE]
        self.identity = {
            "format": "PedVINN.experiment.v1",
            "run_id": run_id,
            "config": fixed.dump(),
            "plane": cfg.DATA.PLANE,
            "training_data": self.train_data.fingerprint,
            "validation_data": self.val_data.fingerprint,
            "pretrained_sha256": digest,
            "torch": str(torch.__version__),
            "numpy": np.__version__,
        }
        self.resume = Path(resume).resolve() if resume is not None else None
        if self.resume is None and self.output.exists():
            raise FileExistsError("Fresh training never overwrites an existing experiment")
        if self.resume is not None:
            if not self.resume.is_relative_to(self.output / "checkpoints"):
                raise ValueError("Resume from a checkpoint inside the copied/intact experiment directory")
            manifest = json.loads((self.output / "run.json").read_text(encoding="utf-8"))
            if manifest["identity"] != self.identity:
                raise ValueError("Experiment identity/configuration differs from the saved run")
        random.seed(cfg.RNG_SEED)
        np.random.seed(cfg.RNG_SEED)
        torch.manual_seed(cfg.RNG_SEED)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(cfg.RNG_SEED)
        self.model = build_model(cfg).to(self.device)
        if any(not parameter.requires_grad for parameter in self.model.parameters()):
            raise ValueError("All VINN layers must remain trainable")
        self.state = initialize_pretrained(self.model, self.weights_root / filename, digest)
        self.optimizer = get_optimizer(self.model, cfg)
        self.scheduler = get_lr_scheduler(self.optimizer, cfg)
        self.loss_func = get_loss_func(cfg)
        if self.resume is not None:
            self.state = load_resume(self.resume, self.model, self.optimizer, self.scheduler, self.identity)
            self.sampler.load_state_dict(self.state.sampler_state)
            if (
                self.state.next_epoch != self.sampler.epoch
                or self.state.global_step != self.sampler.epoch * cfg.TRAIN.NUM_STEPS + self.sampler.committed_steps
            ):
                raise ValueError("Training counters and sampler progress disagree")
            if self.state.best_score is not None:
                best = (self.output / self.state.best_checkpoint).resolve()
                if (
                    not best.is_relative_to(self.output / "checkpoints")
                    or not best.is_file()
                    or file_sha256(best) != self.state.best_checkpoint_sha256
                ):
                    raise ValueError("Saved best model artifact is missing or changed")
        self._ran = False
        self.last_checkpoint = self.resume.relative_to(self.output).as_posix() if self.resume else None

    def _expired(self):
        return self.elapsed_before + perf_counter() - self.started >= self.cfg.PEDVINN.MAX_SECONDS

    def _event(self, event, **values):
        with (self.session / "events.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(
                json.dumps({"event": event, "global_step": self.state.global_step, **values}, allow_nan=False) + "\n"
            )

    def _checkpoint(self):
        self.state.sampler_state = self.sampler.state_dict()
        self.state.elapsed_seconds = self.elapsed_before + perf_counter() - self.started
        filename = (
            f"state-step{self.state.global_step:08d}-v{self.state.validation_count:04d}-{uuid.uuid4().hex[:8]}.pt"
        )
        path = self.output / "checkpoints" / filename
        save_resume(path, self.model, self.optimizer, self.scheduler, self.state, self.identity)
        self.last_checkpoint = path.relative_to(self.output).as_posix()
        _write_json(
            self.output / "latest.json", {"checkpoint": self.last_checkpoint, "global_step": self.state.global_step}
        )

    def _validate(self):
        self._checkpoint()  # A complete training boundary, even if validation fails or times out.
        report = validate_plane(self.model, BudgetValidationLoader(self.val_loader, self._expired), str(self.device))
        report.update(
            training_global_step=self.state.global_step,
            training_epoch=self.state.next_epoch,
            run_id=self.identity["run_id"],
        )
        write_validation_report(report, self.session / f"validation-step{self.state.global_step:08d}")
        score = report["mean_dice"]
        if is_improvement(score, self.state.best_score):
            filename = f"best-step{self.state.global_step:08d}-{uuid.uuid4().hex[:8]}.pt"
            path = self.output / "checkpoints" / filename
            with path.open("xb") as handle:
                torch.save(
                    {
                        "format": "PedVINN.model.v1",
                        "identity": self.identity,
                        "model_state": self.model.state_dict(),
                        "score": score,
                        "global_step": self.state.global_step,
                    },
                    handle,
                )
            digest = file_sha256(path)
            self.state.best_score, self.state.bad_epochs = score, 0
            self.state.best_checkpoint = path.relative_to(self.output).as_posix()
            self.state.best_checkpoint_sha256 = digest
        else:
            self.state.bad_epochs += 1
        self.state.last_validation_step = self.state.global_step
        self.state.validation_count += 1
        self._event("validation", score=score, bad_epochs=self.state.bad_epochs)

    def _complete_epoch(self):
        self.state.next_epoch += 1
        self.sampler.next_epoch()
        self._checkpoint()

    def _step(self, batch):
        started = perf_counter()
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        logits = self.model(batch["image"].to(self.device), batch["scale_factor"])
        loss, dice, ce = self.loss_func(logits, batch["label"].to(self.device), batch["weight"].to(self.device))
        if not all(torch.isfinite(value).all() for value in (loss, dice, ce)):
            raise ValueError("Training losses must be finite")
        loss.backward()
        gradients = [parameter.grad for parameter in self.model.parameters() if parameter.requires_grad]
        if not gradients or any(gradient is None or not torch.isfinite(gradient).all() for gradient in gradients):
            raise ValueError("Training gradients must be present and finite")
        self.optimizer.step()
        updated_tensors = list(self.model.state_dict().values())
        updated_tensors.extend(
            value
            for state in self.optimizer.state.values()
            for value in state.values()
            if isinstance(value, torch.Tensor)
        )
        if any(not torch.isfinite(value).all() for value in updated_tensors):
            raise ValueError("Updated model and optimizer tensors must be finite")
        if (
            self.scheduler is not None
            and self.cfg.OPTIMIZER.LR_SCHEDULER == "step_lr"
            and self.sampler.committed_steps + 1 == self.cfg.TRAIN.NUM_STEPS
        ):
            self.scheduler.step()
        if self.scheduler is not None and self.cfg.OPTIMIZER.LR_SCHEDULER == "cosineWarmRestarts":
            self.scheduler.step(self.sampler.epoch + (self.sampler.committed_steps + 1) / self.cfg.TRAIN.NUM_STEPS)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.sampler.commit_batch(batch)
        self.state.global_step += 1
        self._event(
            "train_step",
            loss=float(loss.detach()),
            dice_loss=float(dice.detach()),
            ce_loss=float(ce.detach()),
            sample_indices=batch["sample_index"].tolist(),
            seconds=perf_counter() - started,
        )
        if self.state.global_step % self.cfg.PEDVINN.CHECKPOINT_STEPS == 0:
            self._checkpoint()

    def run(self, *, pause_after_steps=None):
        if self._ran or (
            pause_after_steps is not None and (type(pause_after_steps) is not int or pause_after_steps <= 0)
        ):
            raise ValueError("Run once per Trainer and use a positive controlled-pause step count")
        self._ran = True
        if self.resume is None:
            self.output.mkdir(parents=True, exist_ok=False)
            (self.output / "checkpoints").mkdir()
            _write_json(self.output / "run.json", {"identity": self.identity})
            (self.output / "config.yaml").write_text(self.cfg.dump(), encoding="utf-8")
        lock = self.output / ".training.lock"
        with lock.open("x", encoding="utf-8") as handle:
            handle.write(str(os.getpid()))
        self.session = self.output / ("session-" + uuid.uuid4().hex[:12])
        initial_step = self.state.global_step
        reason = "unknown"
        try:
            self.session.mkdir()
            self.started, self.elapsed_before = perf_counter(), self.state.elapsed_seconds
            revision = subprocess.run(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, check=True, capture_output=True, text=True
            ).stdout.strip()
            _write_json(
                self.session / "runtime.json",
                {
                    "source_revision": revision,
                    "source_sha256": {
                        name: file_sha256(ROOT / name)
                        for name in (
                            "PedVINN/train.py",
                            "PedVINN/run_model.py",
                            "PedVINN/config/training.py",
                            "PedVINN/utils/checkpoint.py",
                            "PedVINN/validation.py",
                        )
                    },
                    "python": platform.python_version(),
                    "torch": str(torch.__version__),
                    "device": str(self.device),
                    "cuda": torch.version.cuda,
                    "workers": self.cfg.DATA_LOADER.NUM_WORKERS,
                    "data_root": str(self.data_root),
                    "resume": str(self.resume) if self.resume else None,
                },
            )
            self._checkpoint()
            while True:
                if self._expired():
                    reason = "max_seconds"
                    break
                if self.cfg.TRAIN.EARLY_STOPPING and self.state.bad_epochs >= self.cfg.TRAIN.EARLY_STOPPING_PATIENCE:
                    reason = "early_stopping"
                    break
                if self.state.next_epoch >= self.cfg.TRAIN.NUM_EPOCHS:
                    reason = "max_epochs"
                    break
                if self.state.global_step >= self.cfg.PEDVINN.MAX_STEPS:
                    if self.state.global_step and self.state.last_validation_step != self.state.global_step:
                        self._validate()
                    if len(self.sampler) == 0:
                        self._complete_epoch()
                    reason = "max_steps"
                    break
                if len(self.sampler) == 0:
                    due = (
                        self.state.next_epoch + 1
                    ) % self.cfg.PEDVINN.VALIDATE_EVERY == 0 or self.state.next_epoch + 1 == self.cfg.TRAIN.NUM_EPOCHS
                    if due and self.state.last_validation_step != self.state.global_step:
                        self._validate()
                    self._complete_epoch()
                    continue
                for batch in self.train_loader:
                    if self._expired():
                        raise TimeBudgetReached()
                    self._step(batch)
                    if pause_after_steps is not None and self.state.global_step - initial_step >= pause_after_steps:
                        reason = "controlled_pause"
                        break
                    if self.state.global_step >= self.cfg.PEDVINN.MAX_STEPS:
                        break
                if reason == "controlled_pause":
                    break
        except TimeBudgetReached:
            reason = "max_seconds"
        except BaseException as exc:
            try:
                _write_json(
                    self.session / "summary.json",
                    {
                        "status": "failed",
                        "error": str(exc),
                        "last_checkpoint": self.last_checkpoint,
                        "note": "Resume the last coherent checkpoint; partially executed training work was not saved",
                    },
                )
            finally:
                lock.unlink()
            raise
        try:
            self._checkpoint()
            result = {
                "status": "stopped",
                "reason": reason,
                "last_checkpoint": self.last_checkpoint,
                "session": self.session.relative_to(self.output).as_posix(),
                "state": asdict(self.state),
            }
            _write_json(self.session / "summary.json", result)
            LOGGER.info("Stopped: %s; step %s; best Dice %s", reason, self.state.global_step, self.state.best_score)
            return result
        finally:
            lock.unlink()
