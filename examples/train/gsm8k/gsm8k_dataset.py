# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Preprocess the GSM8k dataset to parquet format
"""

import argparse
import re
import os

import datasets


def extract_solution(solution_str):
    solution = re.search("#### (\\-?[0-9\\.\\,]+)", solution_str)
    assert solution is not None
    final_solution = solution.group(0)
    final_solution = final_solution.split("#### ")[1].replace(",", "")
    return final_solution


def make_map_fn(split, env_class="gsm8k"):
    instruction_following = 'Let\'s think step by step and output the final answer after "####".'
    data_source = "openai/gsm8k"

    def process_fn(example, idx):
        question_raw = example.pop("question")

        question = question_raw + " " + instruction_following

        answer_raw = example.pop("answer")
        solution = extract_solution(answer_raw)
        data = {
            "data_source": data_source,
            "prompt": [
                {
                    "role": "user",
                    "content": question,
                }
            ],
            "env_class": env_class,
            "reward_spec": {
                "method": "rule",
                "ground_truth": solution,
            },
            "extra_info": {
                "split": split,
                "index": idx,
                "answer": answer_raw,
                "question": question_raw,
            },
        }
        return data

    return process_fn


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", default="~/data/gsm8k")
    parser.add_argument(
        "--max_train_dataset_length",
        type=int,
        default=None,
        help="If set, truncate the training split to this many examples.",
    )
    parser.add_argument(
        "--env_class",
        default="gsm8k",
        help="Row-level env_class written to every example; it takes precedence over the launcher's "
        "environment.env_class. Use gsm8k_multi_reward for GDPO.",
    )

    args = parser.parse_args()

    args.output_dir = os.path.expanduser(args.output_dir)

    data_source = "openai/gsm8k"

    dataset = datasets.load_dataset(data_source, "main")

    train_dataset = dataset["train"]
    val_dataset = dataset["test"]

    if args.max_train_dataset_length is not None:
        max_len = min(args.max_train_dataset_length, len(train_dataset))
        train_dataset = train_dataset.select(range(max_len))

    train_dataset = train_dataset.map(function=make_map_fn("train", args.env_class), with_indices=True)
    val_dataset = val_dataset.map(function=make_map_fn("test", args.env_class), with_indices=True)

    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)
    train_dataset.to_parquet(os.path.join(output_dir, "train.parquet"))
    val_dataset.to_parquet(os.path.join(output_dir, "validation.parquet"))
