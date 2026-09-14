"""Entry point: `python -m neuro2midi` opens the GUI, `--cli` runs headless."""

import sys

if '--cli' in sys.argv or '--help' in sys.argv or '-h' in sys.argv:
    from .cli import main
else:
    from .app import main

main()
