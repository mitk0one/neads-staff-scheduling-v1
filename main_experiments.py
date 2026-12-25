"""main_experiments.py

Main entry point for the staff scheduling experiments (evaluator: nurse_rostering/evaluator.py).

NOTE (Windows):
  When mixing NumPy/torch/other scientific stacks, it is common to hit a
  duplicate-OpenMP-runtime crash like:

      OMP: Error #15: Initializing libiomp5md.dll, but found ... already initialized.

  We apply conservative runtime guards *before importing* modules that may load
  OpenMP (numpy/torch/mkl).
"""

from __future__ import annotations

import argparse
import os
import platform


def _apply_windows_openmp_guards() -> None:
    """Best-effort guards for Windows OpenMP duplication crashes.

    These env vars must be set before importing numpy/torch.
    - Limiting threads reduces chance of multiple OpenMP runtimes fighting.
    - KMP_DUPLICATE_LIB_OK avoids a hard crash if duplication still occurs.

    If you prefer not to use the KMP workaround, set:
        NURSE_OPENMP_DUPLICATE_OK=0
    in your environment.
    """

    # Thread limits (safe, helps reproducibility and avoids oversubscription)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
    os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

    # Prefer non-Intel OpenMP when possible (can prevent libiomp duplication)
    os.environ.setdefault("MKL_THREADING_LAYER", "GNU")

    if platform.system().lower() == "windows":
        dup_ok = os.environ.get("NURSE_OPENMP_DUPLICATE_OK", "1").strip().lower() not in ("0", "false", "no")
        if dup_ok:
            os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")


_apply_windows_openmp_guards()


from experiment_utils.pretty_print import print_schedule, schedule_to_string
from experiment_utils.runner_core import RunnerHooks, run_experiment
from nurse_rostering.evaluator import evaluate, print_human_interpretation_custom
from nurse_rostering.neat_interface import compute_state_features


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--config",
        default="configs/experiment.yaml",
        help="Path to YAML experiment config",
    )
    args = ap.parse_args()

    hooks = RunnerHooks(
        print_schedule=print_schedule,
        schedule_to_string=schedule_to_string,
        human_interpretation=print_human_interpretation_custom,
        run_dir_suffix="",
        summary_title="SUMMARY COMPARISON",
        plot_title="Best penalty progression by generation",
        footer_lines=(
            "",
            "Objective: weighted penalty model from nurse_rostering/evaluator.py.",
            "   Compares NEADS (Custom NEAT), NEAT and PSO on the same objective and budget.",
        ),
    )

    run_experiment(
        config_path=args.config,
        evaluate_fn=evaluate,
        compute_state_features_fn=compute_state_features,
        hooks=hooks,
        evaluator_env_module="nurse_rostering.evaluator",
        evaluator_env_fn="evaluate",
    )


if __name__ == "__main__":
    main()
