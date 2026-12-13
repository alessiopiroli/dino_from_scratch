import argparse

from dino.utils.misc import load_config
from dino.visualizer.visualizer import Visualizer


def main(args):
    cfg = load_config(args.cfg)
    visualizer = Visualizer(cfg)
    visualizer.visualize()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cfg", type=str, default="dino/config/dino_config.yaml", help="cfg path")
    args = parser.parse_args()
    main(args)
