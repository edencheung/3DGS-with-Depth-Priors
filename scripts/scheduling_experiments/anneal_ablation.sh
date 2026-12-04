# Annealing Ablation
# Checking to see whether annealing both hard and soft was necessary

nviews=3
export CUDA_VISIBLE_DEVICES=0

# Scheduling hyperparameters chosen by hyperparameter search.

min=1.0
max=2.0
experiment_soft="annealing_s_${min}_${max}"
experiment_hard="annealing_h_${min}_${max}"

# Ablates for DPT and DAV2 depth predictors, running ablations over all scenes.

for model in dpt dav2; do

        for scene in fern flower fortress horns leaves orchids room trex; do
                dataset="data/llff/$scene"
                workspace="output/llff/$scene/"

                soft_path="${model}_$experiment_soft"
                hard_path="${model}_$experiment_hard"

                # Ablate away hard depth, keep soft depth

                python train_llff.py  -s $dataset --model_path "$workspace/$soft_path" -r 8 --eval --n_sparse $nviews  --rand_pcd --iterations 6000 --lambda_dssim 0.2 \
                        --densify_grad_threshold 0.0013 --prune_threshold 0.01 --densify_until_iter 6000 --percent_dense 0.01 \
                        --position_lr_init 0.016 --position_lr_final 0.00016 --position_lr_max_steps 5500 --position_lr_start 500 \
                        --split_opacity_thresh 0.1 --error_tolerance 0.00025 \
                        --scaling_lr 0.003 \
                        --shape_pena 0.002 --opa_pena 0.001 \
                        --near 10 "${@:4}" \
                        --hard_depth_start 6001 \
                        --soft_annealing \
                        --soft_eta_min "$min" --soft_eta_max "$max" \
                        $model_args

                python render.py -s $dataset --model_path "$workspace/$soft_path" -r 8 --near 10  
                python spiral.py -s $dataset --model_path "$workspace/$soft_path" -r 8 --near 10 

                python metrics.py --model_paths "$workspace/$soft_path" 

                # Ablate away soft depth, keep hard depth

                python train_llff.py  -s $dataset --model_path "$workspace/$hard_path" -r 8 --eval --n_sparse $nviews  --rand_pcd --iterations 6000 --lambda_dssim 0.2 \
                        --densify_grad_threshold 0.0013 --prune_threshold 0.01 --densify_until_iter 6000 --percent_dense 0.01 \
                        --position_lr_init 0.016 --position_lr_final 0.00016 --position_lr_max_steps 5500 --position_lr_start 500 \
                        --split_opacity_thresh 0.1 --error_tolerance 0.00025 \
                        --scaling_lr 0.003 \
                        --shape_pena 0.002 --opa_pena 0.001 \
                        --near 10 "${@:4}" \
                        --soft_depth_start 6001 \
                        --hard_annealing \
                        --hard_eta_min "$min" --hard_eta_max "$max" \
                        $model_args

                python render.py -s $dataset --model_path "$workspace/$hard_path" -r 8 --near 10  
                python spiral.py -s $dataset --model_path "$workspace/$hard_path" -r 8 --near 10 

                python metrics.py --model_paths "$workspace/$hard_path" 
        done
done
