"""Entry point.

Preferred:  python -m bubble_counter
Also works when this file is run directly (e.g. the IDE Run button).
"""

if __package__ in (None, ""):
    # Running the script directly: add the project root to sys.path so the
    # package can be imported, then dispatch to the real entry point.
    import os
    import sys

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from bubble_counter.gui import main
else:
    from .gui import main

if __name__ == "__main__":
    main()
