import os
from argparse import ArgumentParser

def parse_args():
    parser = ArgumentParser()
    parser.add_argument("--model_name", type=str, default="inceptionai/jais-family-1p3b-chat")
    return parser.parse_args()


def main(args):
    datasets = ["dia2_arabic", "101_billion_word_arabic", "arabicweb24"]
    checkpoints = ["4600", "5000", "5600", "6000", "6600", "7000", "7600", "8000"]
    # checkpoints = ["4600"]
    for dataset in datasets:
        for checkpoint in checkpoints:
            print(f"Running evaluation for {checkpoint}...")
            os.system(f"VLLM_USE_V1=0 lighteval vllm 'model_name=/ibex/ai/project/c2254/helwec/checkpoints/{dataset}//step-{checkpoint}-hf,dtype=bfloat16,data_parallel_size=1,max_model_length=2048,gpu_memory_utilization=0.7,max_num_seqs=128,max_num_batched_tokens=4096,generation_parameters={{max_new_tokens:1024,temperature:0.6,top_p:0.95}}' \
                        examples/tasks/fine_tasks/cf/ar.txt \
                        --custom-tasks 'src/lighteval/tasks/multilingual/tasks.py' \
                        --output-dir ./results/{dataset}/step-{checkpoint}"
                    )


if __name__ == "__main__":
    args = parse_args()
    main(args)