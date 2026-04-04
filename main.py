#!/usr/bin/env python3
"""
GSA Agent Workflow - Main Entry Point

An agentic workflow system for autonomously replicating the
General Social Agents (GSA) paper using the 11-20 Money Request Game.

Usage:
    python main.py [--provider deepseek|siliconflow|openai]
                   [--skip-planning] [--skip-coding] [--skip-execution] [--skip-analysis]
"""

import argparse
import logging
from pathlib import Path

from workflow import run_workflow, GSAWorkflow
from core.config import get_config, load_config


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="GSA Agent Workflow - Autonomous paper replication"
    )
    parser.add_argument(
        "--provider",
        type=str,
        default="deepseek",
        choices=["deepseek", "siliconflow", "openai"],
        help="LLM provider to use",
    )
    parser.add_argument(
        "--env-file",
        type=str,
        default=None,
        help="Path to .env file (default: .env in project root)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory",
    )
    parser.add_argument(
        "--skip-planning",
        action="store_true",
        help="Skip planning stage",
    )
    parser.add_argument(
        "--skip-coding",
        action="store_true",
        help="Skip coding stage",
    )
    parser.add_argument(
        "--skip-execution",
        action="store_true",
        help="Skip execution stage",
    )
    parser.add_argument(
        "--skip-analysis",
        action="store_true",
        help="Skip analysis stage",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging",
    )

    args = parser.parse_args()

    # Setup logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    # Load configuration
    if args.env_file:
        load_config(args.env_file)
    else:
        # Try to load from project root
        env_path = Path(__file__).parent / ".env"
        if env_path.exists():
            load_config(str(env_path))

    config = get_config()

    # Override output directory if specified
    output_dir = Path(args.output_dir) if args.output_dir else config.output_dir

    print("=" * 60)
    print("GSA Agent Workflow - General Social Agents Replication")
    print("=" * 60)
    print(f"\nConfiguration:")
    print(f"  Provider: {args.provider}")
    print(f"  Output directory: {output_dir}")
    print(f"  Skip planning: {args.skip_planning}")
    print(f"  Skip coding: {args.skip_coding}")
    print(f"  Skip execution: {args.skip_execution}")
    print(f"  Skip analysis: {args.skip_analysis}")
    print()

    # Check API key
    provider_cfg = getattr(config, args.provider)
    if not provider_cfg.api_key:
        print(f"WARNING: {args.provider.upper()}_API_KEY is not set!")
        print("Please fill in your API key in the .env file.")
        print()

    # Run workflow
    try:
        results = run_workflow(
            provider=args.provider,
            skip_planning=args.skip_planning,
            skip_coding=args.skip_coding,
            skip_execution=args.skip_execution,
            skip_analysis=args.skip_analysis,
        )

        print("\n" + "=" * 60)
        print("Workflow completed!")
        print(f"Results saved to: {output_dir}")
        print("=" * 60)

        # Print summary
        if results.get("status") == "completed":
            print("\nStage Results:")
            for stage, result in results.get("stages", {}).items():
                status = "OK" if result else "SKIPPED"
                print(f"  - {stage}: {status}")
        else:
            print(f"\nWorkflow status: {results.get('status', 'unknown')}")
            if "error" in results:
                print(f"Error: {results['error']}")

    except KeyboardInterrupt:
        print("\n\nWorkflow interrupted by user")
    except Exception as e:
        print(f"\nWorkflow failed: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
