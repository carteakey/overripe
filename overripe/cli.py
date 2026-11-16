"""overripe <workflow> [options]: one command for every workflow.

  images          restyle every image in one or more folders (the core; no OpenCV needed)
  batch submit    send a folder of images to the Gemini Batch API and return at once (half price)
  batch pull      collect a submitted batch's results
  grid            compare image models and prompts side by side
  trailer         restyle a video into a trailer (frames, optional director and Veo)      [video extra]
  stills          a stills-only trailer from restyled images and the source audio
  sequence        a trailer from a numbered sequence of restyled frames
  audit           audit trailer still-frame sets and build contact sheets

`overripe <workflow> --help` for its options.
"""
import importlib
import sys

WORKFLOWS = {
    "images": "overripe.workflows.images",
    "batch submit": "overripe.workflows.batch_submit",
    "batch pull": "overripe.workflows.batch_pull",
    "grid": "overripe.workflows.grid",
    "trailer": "overripe.workflows.trailer",
    "stills": "overripe.workflows.stills",
    "sequence": "overripe.workflows.sequence",
    "audit": "overripe.workflows.audit",
}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(__doc__.strip())
        return 0
    name, rest = argv[0], argv[1:]
    if name == "batch" and rest and rest[0] in ("submit", "pull"):
        name, rest = f"batch {rest[0]}", rest[1:]
    if name not in WORKFLOWS:
        sys.exit(f"unknown workflow {name!r}\n\n{__doc__.strip()}")
    try:
        module = importlib.import_module(WORKFLOWS[name])
    except ImportError as e:  # e.g. the video workflows without OpenCV
        sys.exit(f"{name} needs a package that is not installed ({e.name}): pip install 'overripe[video]'")
    result = module.main(rest)
    return result if isinstance(result, int) else 0


if __name__ == "__main__":
    sys.exit(main())
