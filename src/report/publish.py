"""Evaluate the best model, write the HTML report and send it, with the headline numbers, to ClearML."""
import datetime as dt
import os
import platform
import re

import numpy as np
import torch
from clearml import Task

from src.report.evaluate import at_threshold, predict, sweep_thresholds
from src.report.html import ReportData, render

PATH_REPORT = "training_report.html"


def positive_class(train_counts: list) -> int:
    """For two classes: the one with fewer training images is the one people look for."""
    return int(np.argmin(train_counts))


def best_epoch_of(path: str):
    found = re.search(r"epoch=(\d+)", os.path.basename(path or ""))
    return int(found.group(1)) + 1 if found else None


def machine() -> dict:
    info = {"python": platform.python_version(), "torch": torch.__version__, "cpus": os.cpu_count()}
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
        info["gpu memory used at most"] = f"{torch.cuda.max_memory_allocated() / 1024**3:.1f} GB"
    return info


def publish_report(model, data_module, checkpoint_path: str = "", epochs=None, timer=None):
    """`model` must hold the weights to report on. Never stops a run: the model matters more than its report."""
    try:
        _publish(model, data_module, checkpoint_path, epochs or [], timer)
    except Exception as e:
        import traceback

        print(traceback.format_exc())
        print("could not make the training report:", e)


def _publish(model, data_module, checkpoint_path, epochs, timer):
    task = Task.current_task()
    logger = task.get_logger()
    classes, meta = data_module.classes_name, data_module.d_metadata
    prepare = data_module.on_after_batch_transfer

    results = []
    if epochs and data_module.ls_val_dataset:
        results.append(predict(model, data_module.val_dataloader(), data_module.ls_val_dataset, "validation", classes, prepare))
    if data_module.ls_test_dataset:
        results.append(predict(model, data_module.test_dataloader(), data_module.ls_test_dataset, "test", classes, prepare))
    if not results:
        return

    sweep = test_at_best = None
    if len(classes) == 2 and results[0].name == "validation":
        positive = positive_class([meta["count"]["train"][c] for c in classes])
        sweep = sweep_thresholds(results[0], positive)
        if results[-1].name == "test":
            test_at_best = at_threshold(results[-1], positive, sweep.best.value)

    params = {k: v for k, v in task.get_parameters().items() if re.match(r"[1-4]_", k)}
    data = ReportData(
        title=task.name,
        subtitle=f"{model.model_architecture}, {data_module.d_model.input_size} px, made {dt.datetime.now():%Y-%m-%d %H:%M}, task {task.id}",
        classes=classes,
        train_counts=meta["count"]["train"],
        results=results,
        epochs=epochs,
        best_epoch=best_epoch_of(checkpoint_path),
        epoch_time=timer.median() if timer else {},
        copies_found=meta["copies_found"],
        copies_removed=len(meta["copies_removed"]),
        label_conflicts=len(meta["label_conflicts"]),
        sweep=sweep,
        test_at_best=test_at_best,
        params=params,
        machine=machine(),
    )
    with open(PATH_REPORT, "w", encoding="utf-8") as f:
        f.write(render(data))
    task.upload_artifact("training_report", PATH_REPORT)
    logger.report_media("Report", "training_report", iteration=0, local_path=PATH_REPORT)

    for r in results:
        logger.report_single_value(f"{r.name}: accuracy", r.accuracy)
        logger.report_single_value(f"{r.name}: macro F1", r.macro_f1)
        if len(classes) <= 5:
            for row in r.per_class():
                if row["images"]:
                    logger.report_single_value(f"{r.name}: recall {row['class']}", row["recall"])
    if sweep:
        logger.report_single_value(f"best threshold for {classes[sweep.positive]}", sweep.best.value)
    if data.epoch_time:
        logger.report_single_value("seconds per epoch (median)", data.epoch_time["total"])
    print(f"📄 training report: Artifacts > training_report ({os.path.getsize(PATH_REPORT) / 1024:.0f} kB)")
