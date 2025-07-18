import os
from argparse import ArgumentParser

def parse_args():
    parser = ArgumentParser()
    parser.add_argument("--model_name", type=str, default="inceptionai/jais-family-1p3b-chat")
    return parser.parse_args()


def main(args):
    # for task_name in task_names:
        os.system("lighteval vllm 'model_name=/ibex/ai/home/alyafez/torchtitan/outputs/checkpoint/step-1000-hf,dtype=bfloat16,data_parallel_size=1,max_model_length=2048,gpu_memory_utilization=0.9,generation_parameters={max_new_tokens:1024,temperature:0.6,top_p:0.95}' \
                    examples/tasks/fine_tasks/mcf/ar.txt \
                    --custom-tasks 'src/lighteval/tasks/multilingual/tasks.py'")


if __name__ == "__main__":
    args = parse_args()
    main(args)