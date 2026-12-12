"""Evaluate one checkpoint under AV, audio-only and video-only inputs."""
import argparse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", help="Required for legacy checkpoints without an embedded config")
    parser.add_argument("--data-root", help="Relocate data without changing the checkpoint architecture")
    parser.add_argument("--source-path", help="Relocated external U-FFIA revised_mobilenet.py")
    parser.add_argument("--split", default="test")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", default="evaluation.json")
    args = parser.parse_args()
    from ma_moe.engine import evaluate_checkpoint
    evaluate_checkpoint(args)


if __name__ == "__main__":
    main()
