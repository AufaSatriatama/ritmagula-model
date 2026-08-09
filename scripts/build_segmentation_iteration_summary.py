"""Assemble the locked calibration-only segmentation training audit."""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
EXPERIMENTS = PROJECT / "artifacts" / "food" / "experiments"
REPORT_PATH = PROJECT / "reports" / "food_segmentation_metrics.json"
SUMMARY_PATH = PROJECT / "reports" / "food_segmentation_iterations.json"
MANIFEST_PATH = PROJECT / "artifacts" / "food" / "manifest.json"
EPOCH_PATTERN = re.compile(
    r"epoch=(?P<epoch>\d+)/(?:\d+) loss=(?P<loss>[0-9.]+) "
    r"seconds=(?P<seconds>[0-9.]+) calibration=(?P<metrics>\{.*\})"
)


def read_log(path: Path) -> str:
    """Read logs produced by both Python and PowerShell Tee-Object."""
    raw = path.read_bytes()
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16")
    if b"\x00" in raw[:256]:
        return raw.decode("utf-16-le")
    return raw.decode("utf-8", errors="replace")


def parse_history() -> list[dict[str, object]]:
    by_epoch: dict[int, dict[str, object]] = {}
    for filename in [
        "segmentation_train.stdout.log",
        "segmentation_native_train.stdout.log",
        "segmentation_restart_train.stdout.log",
    ]:
        path = EXPERIMENTS / filename
        if not path.is_file():
            continue
        for match in EPOCH_PATTERN.finditer(read_log(path)):
            epoch = int(match.group("epoch"))
            by_epoch[epoch] = {
                "epoch": epoch,
                "loss": float(match.group("loss")),
                "seconds": float(match.group("seconds")),
                "calibration": ast.literal_eval(match.group("metrics")),
                "source_log": filename,
            }
    return [by_epoch[index] for index in sorted(by_epoch)]


def main() -> None:
    report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    history = parse_history()
    if not history:
        raise RuntimeError("no segmentation training history found")
    best_single = max(history, key=lambda row: row["calibration"]["miou"])
    selected = report["candidate_calibration_metrics"][report["selected"]]
    summary = {
        "synthetic": False,
        "selection_basis": "UECFoodPixComplete calibration split only; official test remains locked",
        "iterations": [
            {
                "name": "full_resolution_loss_initialization",
                "epochs_observed": [row["epoch"] for row in history if row["epoch"] <= 2],
            },
            {
                "name": "native_logit_loss",
                "epochs_observed": [row["epoch"] for row in history if 3 <= row["epoch"] <= 7],
            },
            {
                "name": "calibration_only_lr_restart_and_deployment_tta",
                "epochs_observed": [row["epoch"] for row in history if row["epoch"] >= 8],
                "restart_learning_rate": 3e-5,
                "horizontal_flip_tta": True,
            },
        ],
        "epoch_history": history,
        "best_single_pass_calibration": best_single,
        "deployment_tta_calibration": selected,
        "calibration_proxy_gates": {
            "miou_gte_0_50": selected["miou"] >= 0.50,
            "macro_dice_gte_0_60": selected["macro_dice"] >= 0.60,
        },
        "official_test_locked": report["test_metrics"] is None,
        "release_decision": "not_promoted_calibration_miou_below_prespecified_gate",
    }
    report["training"]["restart_learning_rate"] = 3e-5
    report["training"]["iteration_summary"] = str(SUMMARY_PATH.relative_to(PROJECT))
    report["iteration_summary"] = summary
    REPORT_PATH.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    manifest["segmentation_experiment"] = report
    manifest.setdefault("promotion", {})["segmenter"] = False
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
