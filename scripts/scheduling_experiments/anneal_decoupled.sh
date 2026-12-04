# Anneal hard and soft depth supervision independently over paired regimes.
# Didn't get to run this experiment but would've given the time.

nviews=3
export CUDA_VISIBLE_DEVICES=0

# The grid of orthogonal hard and soft annealing ranges.

hard_mins=(1.0 1.0 0.5)
hard_maxs=(2.0 2.0 2.0)
soft_mins=(2.0 2.0 1.0)
soft_maxs=(2.0 1.0 2.0)

# Training over the grid

for model in dpt dav2; do
    model_args=()
    if [[ "$model" == "dav2" ]]; then
        model_args=(--dav2)
    fi

    for ((regime = 0; regime < ${#hard_mins[@]}; regime++)); do
        hard_min="${hard_mins[regime]}"
        hard_max="${hard_maxs[regime]}"
        soft_min="${soft_mins[regime]}"
        soft_max="${soft_maxs[regime]}"
        experiment_name="${model}_annealing_s_${soft_min}_${soft_max}_h_${hard_min}_${hard_max}"

        for scene in fern flower fortress horns leaves orchids room trex; do
            dataset="data/llff/$scene"
            workspace="output/llff/$scene/"
            model_path="$workspace/$experiment_name"

            python train_llff.py -s "$dataset" --model_path "$model_path" -r 8 --eval --n_sparse "$nviews" --rand_pcd --iterations 6000 --lambda_dssim 0.2 \
                --densify_grad_threshold 0.0013 --prune_threshold 0.01 --densify_until_iter 6000 --percent_dense 0.01 \
                --position_lr_init 0.016 --position_lr_final 0.00016 --position_lr_max_steps 5500 --position_lr_start 500 \
                --split_opacity_thresh 0.1 --error_tolerance 0.00025 \
                --scaling_lr 0.003 \
                --shape_pena 0.002 --opa_pena 0.001 \
                --near 10 "${@:4}" \
                --soft_annealing --soft_eta_min "$soft_min" --soft_eta_max "$soft_max" \
                --hard_annealing --hard_eta_min "$hard_min" --hard_eta_max "$hard_max" \
                "${model_args[@]}"

            python render.py -s "$dataset" --model_path "$model_path" -r 8 --near 10
            python spiral.py -s "$dataset" --model_path "$model_path" -r 8 --near 10
            python metrics.py --model_paths "$model_path" --valid --test
        done
    done
done
