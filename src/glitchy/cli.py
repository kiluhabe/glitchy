import argparse
import sys
from pathlib import Path

from glitchy.errors import GlitchyError, UsageError
from glitchy.names import DETAIL_RANGE, EFFECT_NAMES, ENCODER_NAMES, MOTION_NAMES, TARGET_NAMES


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="glitchy",
        description="Detect faces in a video and apply a glitch effect to them.",
    )
    parser.add_argument("input", type=Path, help="input video (.mov / .mp4, HEVC or H.264)")
    parser.add_argument("-o", "--output", type=Path, help="default: <input>_glitched.<ext>")
    parser.add_argument(
        "--effect",
        choices=EFFECT_NAMES,
        default="block",
        help="style drawn over the mosaic that anonymises every face (default block)",
    )
    parser.add_argument(
        "--intensity", type=float, default=0.5,
        help="0.0-1.0 (default 0.5); 0 is a plain mosaic, higher is coarser and more glitched",
    )
    parser.add_argument("--target", choices=TARGET_NAMES, default="face")
    parser.add_argument("--max-faces", type=int, default=3, help="default 3")
    parser.add_argument("--motion", choices=MOTION_NAMES, default="jitter")
    parser.add_argument(
        "--detector",
        default="mediapipe",
        metavar="NAME[:MODEL]",
        help="mediapipe or yunet, optionally with a model path (default mediapipe)",
    )
    parser.add_argument(
        "--encoder",
        choices=ENCODER_NAMES,
        default="software",
        help="software (libx265/libx264, smallest files) or videotoolbox "
        "(macOS hardware, much faster, about 30%% larger files)",
    )
    lo, hi = DETAIL_RANGE
    parser.add_argument(
        "--detail", type=int, default=(lo + hi) // 2,
        help=f"{lo}-{hi} (default {(lo + hi) // 2}): pixels each mosaic block is drawn with; "
        "higher keeps finer glitch detail on large faces but is slower",
    )
    parser.add_argument("--seed", type=int, help="fix the jitter randomness")
    parser.add_argument("--force", action="store_true", help="overwrite an existing output")
    return parser


def _run(args: argparse.Namespace) -> None:
    # Heavy modules (numpy, cv2, mediapipe) load only after the dependency
    # check so that a missing one is reported instead of crashing on import.
    from glitchy.deps import check_dependencies
    from glitchy.detect import parse_detector_spec

    if not args.input.is_file():
        raise UsageError(f"input file not found: {args.input}")
    if not 0.0 <= args.intensity <= 1.0:
        raise UsageError(f"--intensity must be within 0.0-1.0, got {args.intensity}")
    if not DETAIL_RANGE[0] <= args.detail <= DETAIL_RANGE[1]:
        raise UsageError(f"--detail must be within {DETAIL_RANGE[0]}-{DETAIL_RANGE[1]}, got {args.detail}")
    if args.max_faces < 1:
        raise UsageError(f"--max-faces must be at least 1, got {args.max_faces}")
    spec = parse_detector_spec(args.detector)

    check_dependencies(spec, args.encoder)

    from glitchy.pipeline import Options, resolve_output, run
    from glitchy.probe import probe

    output = resolve_output(args.input, args.output, args.force)
    info = probe(args.input)
    opts = Options(
        input=args.input,
        output=output,
        effect=args.effect,
        intensity=args.intensity,
        target=args.target,
        max_faces=args.max_faces,
        motion=args.motion,
        detector=spec,
        seed=args.seed,
        force=args.force,
        encoder=args.encoder,
        detail=args.detail,
    )
    run(opts, info)
    print(f"wrote {output}", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        _run(args)
    except GlitchyError as e:
        print(f"glitchy: error: {e}", file=sys.stderr)
        return e.exit_code
    except KeyboardInterrupt:
        print("\nglitchy: interrupted", file=sys.stderr)
        return 130
    return 0
