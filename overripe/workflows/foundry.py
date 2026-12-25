"""overripe foundry <serve|bootstrap|register|queue|spend|batch>: Asset Foundry CLI."""
from __future__ import annotations

import sys

USAGE = """usage: overripe foundry <command> [options]

  serve          run the Asset Foundry Tailscale review & approval dashboard
  bootstrap      scan and register existing 18-dawns / k-squared / overripe assets
  register       register an asset variant into the Foundry manifest
  queue          show winners, revisions (with notes), and pending counts
  query          filter manifests & review state with normalized JSON output
  mark-reviewed  bulk mark pending variants (optionally by --wave) as reviewed
  tree           print hierarchical entity -> variations -> animations ID tree
  spend          print daily and cumulative CAD/USD Vertex AI credit burn
  batch          submit and collect a Vertex AI Batch 1K multi-variant spec JSON
"""


def main(argv=None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help", "help"):
        print(USAGE.strip())
        return 0
    cmd, rest = args[0], args[1:]
    if cmd == "serve":
        from overripe.foundry import server
        sys.argv = ["overripe foundry serve", *rest]
        server.main()
        return 0
    if cmd in ("bootstrap", "register", "queue", "query", "mark-reviewed", "tree"):
        from overripe.foundry import registry
        sys.argv = ["overripe foundry", cmd, *rest]
        registry.main()
        return 0
    if cmd == "spend":
        from overripe.foundry import spend
        sys.argv = ["overripe foundry spend", *rest]
        spend.main()
        return 0
    if cmd == "batch":
        from overripe.foundry import batch_variants
        sys.argv = ["overripe foundry batch", *rest]
        batch_variants.main()
        return 0
    sys.exit(f"unknown foundry command {cmd!r}\n\n{USAGE.strip()}")


if __name__ == "__main__":
    raise SystemExit(main())
