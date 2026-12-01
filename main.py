"""Command-line entry point for MUGAT-KD training and evaluation."""

import argparse
import json
import os
import pprint

import xlwt

from config import config, config_model
from evaluate import TestGraph
from train import TrainGraph
from utils import AvgResult


METRIC_NAMES = [
    "auc",
    "accuracy",
    "recall",
    "specificity",
    "precision",
    "f1",
]


def named_metrics(values):
    return {
        name: float(value)
        for name, value in zip(METRIC_NAMES, values)
    }


def str2bool(value):
    if isinstance(value, bool):
        return value
    value = value.lower()
    if value in ("true", "1", "yes", "y"):
        return True
    if value in ("false", "0", "no", "n"):
        return False
    raise argparse.ArgumentTypeError("Boolean value expected.")


def parse_gpu_ids(value):
    if isinstance(value, list):
        return [int(gpu_id) for gpu_id in value]
    try:
        gpu_ids = [
            int(gpu_id.strip())
            for gpu_id in str(value).split(",")
            if gpu_id.strip()
        ]
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "GPU IDs must look like 0 or 0,1."
        ) from error
    if not gpu_ids:
        raise argparse.ArgumentTypeError("At least one GPU ID is required.")
    return gpu_ids


def build_parser():
    parser = argparse.ArgumentParser(
        description="MUGAT-KD pulmonary nodule classification"
    )
    parser.add_argument(
        "--path_model",
        default="./outputs",
        type=str,
        metavar="SAVE",
        help="checkpoint and result directory",
    )
    parser.add_argument(
        "--train",
        default=True,
        type=str2bool,
        help="true for training; false for evaluation",
    )
    parser.add_argument(
        "--teacher_only",
        default=False,
        type=str2bool,
        help="train/evaluate only the multimodal teacher branch",
    )
    parser.add_argument(
        "--epochs",
        default=config["epoch"],
        type=int,
        help="maximum number of training epochs",
    )
    parser.add_argument(
        "--dataset",
        default="LIDC",
        choices=["LIDC", "lc015"],
    )
    parser.add_argument("--split", default=1, type=int)
    parser.add_argument("--model_name", type=str, default="")
    parser.add_argument(
        "--graph_model",
        default="Transformer",
        choices=["Transformer", "kmgnn"],
        help="two aliases for the released MUGAT-KD implementation",
    )
    parser.add_argument("--test_lc021", default=False, type=str2bool)
    parser.add_argument("--saveresult", default=True, type=str2bool)
    parser.add_argument("--gradcam", default=False, type=str2bool)
    parser.add_argument("--gradcam_size", default=512, type=int)
    parser.add_argument("--save_attention", default=False, type=str2bool)
    parser.add_argument(
        "--image_encoder",
        default="slice_cnn",
        choices=["slice_cnn", "residual"],
        help="slice_cnn: four-stage slice CNN; residual: two BasicBlocks",
    )
    parser.add_argument(
        "--offline_aug",
        default=False,
        type=str2bool,
        help="true disables the online augmentation pipeline",
    )
    parser.add_argument("--cross_validation", default=True, type=str2bool)
    parser.add_argument("--cross_validation_num", default=5, type=int)
    parser.add_argument(
        "--model",
        default="resnet18",
        help="legacy tag retained only in prediction filenames",
    )
    parser.add_argument(
        "--LossFunction",
        default="CrossEntropyLoss",
        choices=["CrossEntropyLoss"],
    )
    parser.add_argument(
        "--optimizer",
        default="SGD",
        choices=["SGD", "Adam"],
    )
    parser.add_argument("--lr", "--learning-rate", default=0.01, type=float)
    parser.add_argument(
        "--weightdecay",
        "--wd",
        default=0.001,
        type=float,
    )
    parser.add_argument(
        "--gpu",
        default=[0],
        type=parse_gpu_ids,
        help="CUDA device IDs, for example 0 or 0,1",
    )
    return parser


def _save_teacher_summary(args, metrics):
    if not args.teacher_only:
        return
    summary_path = os.path.join(
        args.path_model,
        "teacher_only_test_summary.json",
    )
    with open(summary_path, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)
    print("Saved teacher-only test summary:", summary_path)


def run(args):
    os.makedirs(args.path_model, exist_ok=True)
    if args.cross_validation:
        args.path_model = os.path.join(
            args.path_model,
            "cross_validation",
            "{}-{}".format(args.dataset, args.cross_validation_num),
            "split{}".format(args.split),
        )
    else:
        args.path_model = os.path.join(
            args.path_model,
            "not_cross_validation",
            args.dataset,
        )

    if args.train and not args.test_lc021:
        print("Starting MUGAT-KD training")
        if args.cross_validation:
            for fold in range(1, args.cross_validation_num + 1):
                print("fold", fold, "*" * 50)
                TrainGraph(args, fold)
        else:
            for split_index in range(1, args.split + 1):
                TrainGraph(args, split_index)
        return

    print("Starting MUGAT-KD evaluation")
    result_test = AvgResult()
    if args.cross_validation:
        print("[Training configuration]")
        for argument in vars(args):
            print(argument, getattr(args, argument))
        print("[General configuration]")
        pprint.pprint(config)
        print("[Model configuration]")
        pprint.pprint(config_model)
        indices = range(1, args.cross_validation_num + 1)
        label = "fold"
    else:
        indices = range(1, args.split + 1)
        label = "split"

    for index in indices:
        print(label, index, "*" * 50)
        workbook = xlwt.Workbook(encoding="utf-8")
        result = TestGraph(args, workbook, index)
        result_test.update(result)
        print("Result:", named_metrics(result))

    average_metrics = named_metrics(result_test.get())
    print("Average Test Result:", average_metrics)
    _save_teacher_summary(args, average_metrics)


def main(argv=None):
    args = build_parser().parse_args(argv)
    run(args)


if __name__ == "__main__":
    main()
