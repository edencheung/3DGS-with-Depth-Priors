
for model in dav2 dpt; do
    model_args=""
    if [[ "$model" == "dav2" ]]; then 
        model_args="--dav2" 
    fi
    
    for view in 6 9; do
        for scene in fern flower fortress horns leaves orchids room trex; do
            experiment="${model}_anneal_sh_1.0_2.0_${view}"

            dataset="data/llff/$scene"
            workspace="output/llff/$scene/"

            python train_llff.py  -s $dataset --model_path "$workspace/$experiment" -r 8 --eval --n_sparse $view  --rand_pcd --iterations 6000 --lambda_dssim 0.2 \
                        --densify_grad_threshold 0.0013 --prune_threshold 0.01 --densify_until_iter 6000 --percent_dense 0.01 \
                        --position_lr_init 0.016 --position_lr_final 0.00016 --position_lr_max_steps 5500 --position_lr_start 500 \
                        --split_opacity_thresh 0.1 --error_tolerance 0.00025 \
                        --scaling_lr 0.003 \
                        --shape_pena 0.002 --opa_pena 0.001 \
                        --near 10 "${@:4}" \
                        --hard_annealing \
                        --hard_eta_min 1.0 --hard_eta_max 2.0 \
                        --soft_annealing \
                        --soft_eta_min 1.0 --soft_eta_max 2.0 \
                        $model_args

            python render.py -s $dataset --model_path "$workspace/$experiment" -r 8 --near 10  
            python spiral.py -s $dataset --model_path "$workspace/$experiment" -r 8 --near 10 

        done
    done
done

for model in dav2 dpt; do
    model_args=""
    if [[ "$model" == "dav2" ]]; then 
        model_args="--dav2" 
    fi
    
    for view in 6 9; do
        for scene in fern flower fortress horns leaves orchids room trex; do
            experiment="${model}_anneal_sh_1.0_2.0_${view}"
            dataset="data/llff/$scene"
            workspace="output/llff/$scene/"


            python metrics.py --model_paths "$workspace/$experiment" --test

        done
    done
done