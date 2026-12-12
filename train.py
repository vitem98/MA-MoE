"""Train with an explicit YAML configuration."""
import argparse
import yaml
from ma_moe.config import load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    parser.add_argument("--dry-run", action="store_true", help="Validate and print config only")
    args = parser.parse_args()
    config = load_config(args.config, args.set)
    if args.dry_run:
        print(yaml.safe_dump(config, sort_keys=False))
        return
    from ma_moe.engine import train
    train(config)


if __name__ == "__main__":
    main()
