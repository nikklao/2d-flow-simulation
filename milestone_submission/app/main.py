"""Start the milestone image extraction component."""
# Allow both direct execution and `python -m milestone_submission.app.main`.
if __package__ in (None, ''):
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from milestone_submission.app.cli import cli
else:
    from .cli import cli


def main():
    """Open the GUI, or process an image when command-line arguments are given."""
    return cli()


if __name__ == '__main__':
    main()
