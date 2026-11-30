import argparse
from cs336_systems.profiling_attn import profiling_attn

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("conf_yaml")
    parser.add_argument("model_type")
    parser.add_argument("out_dir")
    parser.add_argument("--do_sync", action="store_true")
    parser.add_argument("--compiled", action="store_true")
    args = parser.parse_args()

    profiling_attn(args.conf_yaml, args.model_type, args.out_dir, args.do_sync, args.compiled)