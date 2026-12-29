"""CLI entry point for listing and running long-document classification experiments."""

import argparse
import os
import subprocess
import sys
import yaml

CONFIG_PATH = os.path.join("src", "config", "finetune.yml")

EXPERIMENTS = {
    "longformer_vanilla": ("src/finetune/longformer/vanilla_train.py", "Longformer baseline ([CLS] global attention only)"),
    "longformer_g_section": ("src/finetune/longformer/vanilla_train_g_section.py", "Longformer fine-tuning focused on IPC Section G"),
    "longformer_first_n": ("src/finetune/longformer/train_first_n.py", "Longformer with leading-N positional global tokens"),
    "longformer_random": ("src/finetune/longformer/train_with_random_mapping.py", "Longformer with random global attention mask"),
    "longformer_tfidf": ("src/finetune/longformer/train_with_tfidf.py", "Longformer with top-k TF-IDF global attention tokens"),
    "longformer_unique_tfidf": ("src/finetune/longformer/train_with_unique_tfidf.py", "Longformer with deduplicated top TF-IDF global tokens"),
    "longformer_expanded_tfidf": ("src/finetune/longformer/train_with_expanded_tfidf.py", "Longformer with +-2 context-expanded unique TF-IDF anchors"),
    "longformer_label_tfidf": ("src/finetune/longformer/train_with_label_based_tfidf.py", "Longformer with IPC class-conditional TF-IDF global tokens"),
    "longformer_mask_tfidf": ("src/finetune/longformer/train_with_attention_mask_tfidf.py", "Longformer with TF-IDF weighted attention masking"),
    "longformer_pmi": ("src/finetune/longformer/train_with_pmi.py", "Longformer with Pointwise Mutual Information (PMI) global tokens"),
    "longformer_eval": ("src/finetune/longformer/test.py", "Evaluate a saved Longformer checkpoint on the test split"),
    "bigbird_train": ("src/finetune/bigbird/train.py", "BigBird sparse block-attention baseline"),
    "bigbird_random_blocks": ("src/finetune/bigbird/train_with_custom_random_blocks.py", "BigBird with custom random block attention config"),
    "bigbird_eval": ("src/finetune/bigbird/test.py", "Evaluate a saved BigBird checkpoint"),
    "bert_train": ("src/finetune/bert/train.py", "512-token truncated BERT baseline"),
    "bert_eval": ("src/finetune/bert/test.py", "Evaluate a saved BERT checkpoint"),
}


def load_config(path: str = CONFIG_PATH) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run or inspect custom-attention long-document patent classification experiments."
    )
    parser.add_argument("--list", action="store_true", help="List available training and evaluation scripts")
    parser.add_argument("--show-config", action="store_true", help="Print active parameters from src/config/finetune.yml")
    parser.add_argument("--run", metavar="EXPERIMENT", choices=sorted(EXPERIMENTS.keys()), help="Experiment key to execute")
    parser.add_argument("--dry-run", action="store_true", help="Print target script without launching training")

    args = parser.parse_args()

    if args.list:
        print("Available experiments:")
        for key, (script, desc) in sorted(EXPERIMENTS.items()):
            print(f"  {key:<27} {desc} ({script})")
        return 0

    if args.show_config:
        cfg = load_config()
        print(f"Active configuration ({CONFIG_PATH}):")
        print(yaml.safe_dump(cfg, sort_keys=False).rstrip())
        return 0

    if args.run:
        script, desc = EXPERIMENTS[args.run]
        print(f"[{args.run}] {desc}")
        print(f"Script: {script}")
        if args.dry_run:
            return 0
        return subprocess.call([sys.executable, script])

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
