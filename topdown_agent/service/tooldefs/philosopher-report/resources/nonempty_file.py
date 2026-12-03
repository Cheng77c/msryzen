"""Exit 0 if every named file exists and is not empty, else 1 (`test -s`, which
Windows does not have). Usage: nonempty_file.py <file> [<file> ...]"""
import os
import sys

if __name__ == "__main__":
    sys.exit(0 if all(os.path.isfile(p) and os.path.getsize(p) for p in sys.argv[1:]) else 1)
