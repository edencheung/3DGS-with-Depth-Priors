# Annealing Experiments - Initial
# See whether cosine annealing is any useful by seeing if scheduling the depth supervision under that regime has any effect on output performance.

nviews=3
export CUDA_VISIBLE_DEVICES=0

# Experiment- Hyperparameter search for joint annealing for both hard and soft depth supervision. 
# Try for both DPT and DAV2

test_pairs=("0.5:1.5" "0.5:2.0" "1.0:2.0")
for pair in "${test_pairs[@]}"; do
    first="${pair%%:*}"   
    second="${pair#*:}" 
    dpt_name="dpt_annealing_s+h_${first}_${second}"

    for scene in fern flower fortress horns leaves orchids room trex; do
        dataset="data/llff/$scene"
        workspace="output/llff/$scene/$dpt_name"

        python train_llff.py  -s $dataset --model_path $workspace -r 8 --eval --n_sparse $nviews  --rand_pcd --iterations 6000 --lambda_dssim 0.2 \
                --densify_grad_threshold 0.0013 --prune_threshold 0.01 --densify_until_iter 6000 --percent_dense 0.01 \
                --position_lr_init 0.016 --position_lr_final 0.00016 --position_lr_max_steps 5500 --position_lr_start 500 \
                --split_opacity_thresh 0.1 --error_tolerance 0.00025 \
                --scaling_lr 0.003 \
                --shape_pena 0.002 --opa_pena 0.001 \
                --near 10 "${@:4}" \
                --save_iterations 1000 2000 3000 4000 5000 \
                --checkpoint_iterations 1000 2000 3000 4000 5000 \
                --soft_annealing \
                --soft_eta_min $first --soft_eta_max $second \
                --hard_annealing \
                --hard_eta_min $first --hard_eta_max $second

        python render.py -s $dataset --model_path $workspace -r 8 --near 10  
        python spiral.py -s $dataset --model_path $workspace -r 8 --near 10 

        python metrics.py --model_paths $workspace --validation --test

    done
done

# Experiment 2 - Repeat for DAV2

for pair in "${test_pairs[@]}"; do
    first="${pair%%:*}"   
    second="${pair#*:}"
    dav2_name="dav2t_annealing_s+h_${first}_${second}"

    for scene in fern flower fortress horns leaves orchids room trex; do
        dataset="data/llff/$scene"
        workspace="output/llff/$scene/$dav2_name"

        python train_llff.py  -s $dataset --model_path $workspace -r 8 --eval --n_sparse $nviews  --rand_pcd --iterations 6000 --lambda_dssim 0.2 \
                --densify_grad_threshold 0.0013 --prune_threshold 0.01 --densify_until_iter 6000 --percent_dense 0.01 \
                --position_lr_init 0.016 --position_lr_final 0.00016 --position_lr_max_steps 5500 --position_lr_start 500 \
                --split_opacity_thresh 0.1 --error_tolerance 0.00025 \
                --scaling_lr 0.003 \
                --shape_pena 0.002 --opa_pena 0.001 \
                --near 10 "${@:4}" \
                --save_iterations 1000 2000 3000 4000 5000 \
                --checkpoint_iterations 1000 2000 3000 4000 5000 \
                --soft_annealing \
                --soft_eta_min $first --soft_eta_max $second \
                --hard_annealing \
                --hard_eta_min $first --hard_eta_max $second \
                --dav2

        python render.py -s $dataset --model_path $workspace -r 8 --near 10  
        python spiral.py -s $dataset --model_path $workspace -r 8 --near 10 

        python metrics.py --model_paths $workspace --validation --test

    done
done