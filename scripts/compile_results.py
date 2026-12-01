#!/usr/bin/env python3
"""Takes experiment name and compiles it per scene on the LLFF dataset"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List
import pandas as pd
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def fetch_results(experiment_name: str, scenes: List[str], fetch_valid, fetch_test) -> List[Dict[str, Any]]:
    """Takes input path for an experiment name and produces all the records for that experiment"""
    
    records = []

    for scene in scenes:
        train_time = fetch_opt_times(experiment_name, scene)

        if fetch_valid:
            eval_path = f"output/llff/{scene}/{experiment_name}/results_eval.json"
            eval_file = open(eval_path, 'r')
            eval_results = json.load(eval_file)['ours_6000']
        
            eval_results['experiment'] = experiment_name
            eval_results['scene'] = scene
            eval_results['mode'] = "test"
            eval_results['train_time'] = train_time

            records.append(eval_results)
            
        if fetch_test:
            test_path = f"output/llff/{scene}/{experiment_name}/results_test.json"
            test_file = open(test_path, 'r')
            test_results = json.load(test_file)['ours_6000']
            test_results['experiment'] = experiment_name
            test_results['scene'] = scene
            test_results['mode'] = "validation"
            test_results['train_time'] = train_time
            records.append(test_results)


    return records

def fetch_opt_times(experiment_name, scene) -> float:
    """Fetches the optimisation durations for the experiment/scene pair in a given subdirectory."""
    path = f"output/llff/{scene}/{experiment_name}"
    events = EventAccumulator(path)
    events.Reload()
    return sum(event.value for event in events.Scalars("iter_time")) / 1000

def save_results(rows, output_file):
    """Takes in a set of records and saves them to the output database(overwrites existing records)"""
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
    experiments = ['dpt_annealing_h_0.5_1.5', 
                    'dpt_annealing_s+h_0.5_1.5', 
                    'dpt_annealing_s+h_0.5_2.0', 
                    'dpt_annealing_s+h_1.0_2.0', 
                    'dpt_annealing_s_0.5_1.5', 
                    'dpt_annealing_s_1.0_1.5_h_0.5_1.5', 
                    'dpt_annealing_s_1.5_h_0.5_1.5', 
                    'dpt_midas_3', 
                    'dpt_midas_6', 
                    'dpt_midas_9', 
                    'no_depth_reg_3', 
                    'no_depth_reg_6', 
                    'no_depth_reg_9']


    parser = argparse.ArgumentParser(
        description="Combine experiment result JSON files into a CSV."
    )
    parser.add_argument("-e", "--experiments", type = str, nargs = "+", action = "extend", 
            default = ["dpt_midas_3"],
            help = "Experiment whose results will be added to the database")
    parser.add_argument("-s", "--scenes", action = "extend", nargs = "+", 
        default=['fern', 'flower', 'fortress', 'horns', 'leaves', 'orchids', 'room', 'trex'], 
        help = "List of scene names to inspect and add to the database")
    parser.add_argument( "-o", "--output", type=Path, 
        default=Path("results.csv"), 
        help = "Destination CSV file (default: results.csv)")
    parser.add_argument("--eval", action = "store_true", default = False, help = "Determines whether to collect test data or not")
    parser.add_argument("--valid", action = "store_true", default = False, help = "Determines whether to collect validation data or not")
    args = parser.parse_args()

    rows = []

    for experiment_name in args.experiments:
        rows.extend(fetch_results(experiment_name, scenes))

    save_results(rows, args.output)
    


if __name__ == "__main__":
    main()
