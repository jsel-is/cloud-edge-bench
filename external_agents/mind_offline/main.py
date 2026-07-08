"""CLI for offline MIND training."""

from __future__ import annotations

import argparse
from pathlib import Path

from common.logging import configure_logging, get_logger
from external_agents.mind_offline.config import MindOfflineConfig
from external_agents.mind_offline.dataset import load_offline_dataset
from external_agents.mind_offline.trainer import MindOfflineTrainer
from telemetry.schemas.config import get_settings

logger = get_logger(__name__)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train offline MIND (Wasserstein-robust Dueling DDQN) from transition CSVs.",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help=(
            "Path to transitions CSV "
            "(default: external_agents/mind_offline/repurposed_balanced_transitions.csv)"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Checkpoint output directory (default: storage/logs/agents/mind_offline)",
    )
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--state-dim", type=int, default=32)
    parser.add_argument("--latent-dim", type=int, default=64)
    parser.add_argument("--gamma", type=float, default=0.95)
    parser.add_argument(
        "--rho",
        type=float,
        default=0.1,
        help="Wasserstein ball radius rho in latent space",
    )
    parser.add_argument("--lambda-rob", type=float, default=1.0)
    parser.add_argument("--lambda-lip", type=float, default=0.01)
    parser.add_argument("--wasserstein-pgd-steps", type=int, default=5)
    parser.add_argument("--wasserstein-pgd-step-size", type=float, default=0.25)
    parser.add_argument("--wasserstein-mc-samples", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--from-logs",
        action="store_true",
        help="Rebuild transitions from controller CSV logs instead of transitions_latest.csv",
    )
    parser.add_argument(
        "--no-dry-run",
        action="store_true",
        help="Exclude dry_run_history.csv when rebuilding from logs",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip journal-style figure export after training",
    )
    return parser


def main() -> None:
    settings = get_settings()
    configure_logging(settings.log_level)
    args = build_parser().parse_args()

    config = MindOfflineConfig(
        state_dim=args.state_dim,
        latent_dim=args.latent_dim,
        gamma=args.gamma,
        lr=args.lr,
        batch_size=args.batch_size,
        epochs=args.epochs,
        rho=args.rho,
        lambda_rob=args.lambda_rob,
        lambda_lip=args.lambda_lip,
        wasserstein_pgd_steps=args.wasserstein_pgd_steps,
        wasserstein_pgd_step_size=args.wasserstein_pgd_step_size,
        wasserstein_mc_samples=args.wasserstein_mc_samples,
        device=args.device,
        seed=args.seed,
    )
    if args.dataset is not None:
        config.dataset_path = args.dataset
    if args.output_dir is not None:
        config.output_dir = args.output_dir
    if args.no_plots:
        config.generate_plots = False

    if args.from_logs:
        dataset = load_offline_dataset(
            None,
            state_dim=config.state_dim,
            include_dry_run=not args.no_dry_run,
        )
    else:
        dataset = load_offline_dataset(config.resolve_dataset(), state_dim=config.state_dim)

    logger.info(
        "mind_offline_dataset_loaded",
        transitions=len(dataset),
        dataset=str(config.resolve_dataset()),
    )

    trainer = MindOfflineTrainer(config)
    result = trainer.train(dataset)
    logger.info("mind_offline_training_complete", **result)
    print(f"Checkpoint: {result['checkpoint']}")
    print(f"Best epoch: {result['best_epoch']} (val total={result['best_val_total']:.6f})")
    if result.get("figures"):
        print("Figures:")
        for path in result["figures"]:
            print(f"  {path}")


if __name__ == "__main__":
    main()
