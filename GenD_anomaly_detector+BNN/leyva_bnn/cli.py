import argparse
import json

from .config import Config


def main(argv=None):
    parser = argparse.ArgumentParser(description="Fine-tuned GenD + Leyva-style Bayesian scalar head")
    commands = parser.add_subparsers(dest="command", required=True)
    describe = commands.add_parser("describe", help="Print complete configuration and reconstruction limits")
    describe.add_argument("--config", required=True)
    extract = commands.add_parser("extract", help="Extract raw frame features from the previously fine-tuned GenD")
    extract.add_argument("--manifest", required=True)
    extract.add_argument("--checkpoint", required=True)
    extract.add_argument("--expected-sha256")
    extract.add_argument("--image-root")
    extract.add_argument("--out", required=True)
    extract.add_argument("--device", default="cpu")
    extract.add_argument("--batch-size", type=int, default=32)
    extract.add_argument("--normalization", choices=("none", "l2"), default="none")
    extract.add_argument("--split", choices=("train", "validation", "test"))
    extract.add_argument("--degradation", choices=("none", "blur", "jpeg", "resize"), default="none")
    extract.add_argument("--severity", type=float)
    training = commands.add_parser("train", help="Genuine-only Pyro TraceGraph_ELBO with SGD")
    training.add_argument("--config", required=True)
    training.add_argument("--manifest", required=True)
    training.add_argument("--features")
    training.add_argument("--metadata")
    training.add_argument("--image-root")
    training.add_argument("--out", required=True)
    training.add_argument("--device", choices=("cpu", "cuda"))
    training.add_argument("--seed", type=int)
    training.add_argument("--observation-precision", type=float)
    training.add_argument("--target-value", type=float)
    training.add_argument("--experiment-mode", choices=("diagnostic", "formal"),
                          help="Diagnostic runs are explicitly ineligible as formal results")
    scoring = commands.add_parser("predict")
    scoring.add_argument("--checkpoint", required=True)
    scoring.add_argument("--manifest", required=True)
    scoring.add_argument("--features")
    scoring.add_argument("--metadata")
    scoring.add_argument("--image-root")
    scoring.add_argument("--split", choices=("validation", "test"), default="validation")
    scoring.add_argument("--device", default="cpu")
    scoring.add_argument("--out", required=True)
    scoring.add_argument("--draws", type=int)
    scoring.add_argument("--draw-seed", type=int, default=101)
    scoring.add_argument("--score-kind", choices=("mean_output", "predictive_log_density", "moment_matched_log_density"))
    voting = commands.add_parser("vote-videos", help="Strict frame majority plus separate mean-score/video ranks")
    voting.add_argument("--scores", required=True)
    voting.add_argument("--decision", required=True)
    voting.add_argument("--out", required=True)
    voting.add_argument("--expected-frames", type=int, default=32)
    voting.add_argument("--sampling-policy", choices=("consecutive", "uniform"), default="consecutive")
    averaging = commands.add_parser("aggregate-videos", help="Threshold-free mean of exactly 32 frame scores")
    averaging.add_argument("--scores", required=True)
    averaging.add_argument("--out", required=True)
    averaging.add_argument("--expected-frames", type=int, default=32)
    averaging.add_argument("--sampling-policy", choices=("consecutive", "uniform"), default="consecutive")
    threshold = commands.add_parser("set-threshold", help="Record a manually chosen validation threshold")
    threshold.add_argument("--scores", required=True)
    threshold.add_argument("--threshold", type=float, required=True)
    threshold.add_argument("--note", default="")
    threshold.add_argument("--out", required=True)
    plotting = commands.add_parser("plot-scores", help="Plot raw scores without selecting a threshold")
    plotting.add_argument("--scores", required=True)
    plotting.add_argument("--out", required=True)
    evaluation = commands.add_parser("evaluate")
    evaluation.add_argument("--scores", required=True)
    evaluation.add_argument("--decision")
    evaluation.add_argument("--out", required=True)
    evaluation.add_argument("--method-label", default="model")
    evaluation.add_argument("--train-fraction", type=float)
    evaluation.add_argument("--diagnostics", action="store_true", help="Optional AUROC/accuracy; excluded from the paper main table")
    comparison = commands.add_parser("compare-results", help="Collect measured mAP tables and postprocessing curves")
    comparison.add_argument("--results", nargs="+", required=True)
    comparison.add_argument("--out", required=True)
    selecting = commands.add_parser("select-checkpoint", help="Apply one human validation threshold to saved epoch candidates")
    selecting.add_argument("--run", required=True)
    selecting.add_argument("--threshold", type=float, required=True)
    selecting.add_argument("--note", required=True)
    args = vars(parser.parse_args(argv))
    command = args.pop("command")
    if command == "describe":
        config = Config.load(args["config"])
        print(json.dumps({"configuration": config.to_dict(), "optimizer": "SGD fixed lr" if config.lr_gamma == 1 else "SGD + explicitly configured decay",
                          "loss": "TraceGraph_ELBO, explicit Gaussian observation",
                          "temporal_model": config.temporal_model,
                          "experiment_mode": config.experiment_mode,
                          "checkpoint_selection": config.selection,
                          "selection_threshold_policy": config.selection_threshold_policy,
                          "dropout_position": "after FC1" if config.layout == "paper_table1" else "legacy before FC1",
                          "score_unit": "frame" if config.temporal_model == "none" else "clip/video",
                          "dataset_roles": ["train", "validation", "test"],
                          "threshold": "manual validation inspection; scoring can run first",
                          "report_primary_metric": "mAP with explicit macro-AP convention",
                          "status": "reconstruction with declared assumptions, not confirmed full replication"},
                         ensure_ascii=False, indent=2))
        return
    from . import workflows
    if command == "train":
        args["config"] = Config.load(args["config"])
        for name in ("device", "seed", "observation_precision", "target_value", "experiment_mode"):
            value = args.pop(name)
            if value is not None:
                setattr(args["config"], name, value)
        args["config"].validate(training=True)
    if command in ("vote-videos", "aggregate-videos"):
        from .voting import vote_videos, aggregate_videos
        result = (vote_videos if command == "vote-videos" else aggregate_videos)(**args)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    if command == "set-threshold":
        args["scores_path"] = args.pop("scores")
        args["output"] = args.pop("out")
        command = "set_threshold"
    if command == "select-checkpoint":
        from .selection import finalize_manual_selection
        result = finalize_manual_selection(**args)
    elif command == "evaluate":
        from .metrics import evaluate
        result = evaluate(**args)
    elif command in ("plot-scores", "compare-results"):
        from . import reporting
        result = getattr(reporting, command.replace("-", "_"))(**args)
    else:
        result = getattr(workflows, command)(**args)
    if command != "predict":
        print(json.dumps(result, ensure_ascii=False, indent=2))
