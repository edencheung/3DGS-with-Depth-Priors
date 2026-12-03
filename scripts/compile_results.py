#!/usr/bin/env python3
"""Takes experiment name and compiles it per scene on the LLFF dataset"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List
import pandas as pd
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def fetch_results(
    experiment_name: str,
    scenes: List[str],
    model: str,
    fetch_eval: bool,
    fetch_valid: bool,
) -> List[Dict[str, Any]]:
    """Takes input path for an experiment name and produces all the records for that experiment"""
    
    records = []

    for scene in scenes:
        train_time = fetch_opt_times(model, experiment_name, scene)

        if fetch_eval:
            eval_path = f"output/llff/{scene}/{model}_{experiment_name}/results_eval.json"
            with open(eval_path, "r") as eval_file:
                eval_results = json.load(eval_file)["ours_6000"]

            eval_results['model'] = model
            eval_results['experiment'] = experiment_name
            eval_results['scene'] = scene
            eval_results['mode'] = "test"
            eval_results['train_time'] = train_time

            records.append(eval_results)
            
        if fetch_valid:
            test_path = f"output/llff/{scene}/{model}_{experiment_name}/results_test.json"
            with open(test_path, "r") as test_file:
                test_results = json.load(test_file)["ours_6000"]
            
            test_results['model'] = model
            test_results['experiment'] = experiment_name
            test_results['scene'] = scene
            test_results['mode'] = "validation"
            test_results['train_time'] = train_time
            records.append(test_results)


    return records

def fetch_opt_times(model: str, experiment_name: str, scene: str) -> float:
    """Fetches the optimisation durations for the experiment/scene pair in a given subdirectory."""
    path = f"output/llff/{scene}/{model}_{experiment_name}"
    events = EventAccumulator(path)
    events.Reload()
    return sum(event.value for event in events.Scalars("iter_time")) / 1000

def save_results(rows: List[Dict[str, Any]], output_file: str):
    """Takes in a set of records and saves them to the output database(overwrites existing records)"""
    # NB: This function actually isn't completely true to intention, I wanted to overwrite on the compound primary key
    # {experiment, scene, model}, but have not yet done this. I think this is an easy fix...

    # For now treat and use the function as a pure write

    new_rows = pd.DataFrame.from_records(rows)
    if Path(output_file).exists():
        existing_rows = pd.read_csv(output_file)
        if not new_rows.empty:
            existing_rows = existing_rows[
                ~existing_rows["experiment"].isin(new_rows["experiment"])
            ]
        new_rows = pd.concat([existing_rows, new_rows], ignore_index=True)

    new_rows.to_csv(output_file, index=False)
    print(f"Wrote {len(new_rows)} rows to {output_file}")

def main() -> None:

    parser = argparse.ArgumentParser(
        description="Combine experiment result JSON files into a CSV."
    )
    parser.add_argument("-m", "--models", nargs= "+", action = "extend", 
            default = ["dpt"], choices = ["dpt", "dav2", "no_depth_reg"],
            help = "Model on which the experiment was run")
    parser.add_argument("-e", "--experiments", type = str, nargs = "+", action = "extend", 
            default = [],
            help = "Experiment whose results will be added to the database")
    parser.add_argument("-s", "--scenes", action = "extend", nargs = "+", 
        default=['fern', 'flower', 'fortress', 'horns', 'leaves', 'orchids', 'room', 'trex'], 
        help = "List of scene names to inspect and add to the database")
    parser.add_argument( "-o", "--output", type=Path, 
        default=Path("results.csv"), 
        help = "Destination CSV file (default: results.csv)")
    parser.add_argument("--eval", action="store_true", help="Collect evaluation (test split) results")
    parser.add_argument("--valid", action="store_true", help="Collect validation results")
    args = parser.parse_args()

    if not args.models:
        parser.error("--models is required")

    if not args.eval and not args.valid:
        parser.error("At least one of --eval or --valid is required")

    rows = []

    for model in args.models:
        for experiment_name in args.experiments:
            rows.extend(fetch_results(experiment_name, args.scenes, model, args.eval, args.valid))

    save_results(rows, args.output)
    


if __name__ == "__main__":
    main()
