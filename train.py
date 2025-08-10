#!/usr/bin/env python3
import os
import sys


def main():
    repo_root = os.path.dirname(os.path.abspath(__file__))
    src_dir = os.path.join(repo_root, "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    from superiris.train import main as train_main

    train_main()


if __name__ == "__main__":
    main()

