import argparse
from cs336_systems.profiling import profiling_transformer_block

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("conf_yaml")
    parser.add_argument("model_type")
    parser.add_argument("out_dir")
    parser.add_argument("--do_sync", action="store_true")
    parser.add_argument("--profile_memory", action="store_true")
    args = parser.parse_args()

    profiling_transformer_block(args.conf_yaml, args.model_type, args.out_dir, args.do_sync, args.profile_memory)