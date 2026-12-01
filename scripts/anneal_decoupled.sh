# Anneal Decoupled - Experiment to play around with decoupling the two rates

nviews=3
export CUDA_VISIBLE_DEVICES=0

# Experiment 1 - Try the scheduling regime that won before, but instead of varying opacity, just schedule it strongly throughout

hard_min=0.5
hard_max=1.5
soft_strength=1.5
experiment_name="dpt_annealing_s_${soft_min}_${soft_max}_h_${hard_min}_${hard_max}"

for scene in fern flower fortress horns leaves orchids room trex; do
    dataset="data/llff/$scene"
    workspace="output/llff/$scene/"

    python train_llff.py  -s $dataset --model_path "$workspace/$experiment_name" -r 8 --eval --n_sparse $nviews  --rand_pcd --iterations 6000 --lambda_dssim 0.2 \
            --densify_grad_threshold 0.0013 --prune_threshold 0.01 --densify_until_iter 6000 --percent_dense 0.01 \
            --position_lr_init 0.016 --position_lr_final 0.00016 --position_lr_max_steps 5500 --position_lr_start 500 \
            --split_opacity_thresh 0.1 --error_tolerance 0.00025 \
            --scaling_lr 0.003 \
            --shape_pena 0.002 --opa_pena 0.001 \
            --near 10 "${@:4}" \
            --save_iterations 1000 2000 3000 4000 5000 \
            --checkpoint_iterations 1000 2000 3000 4000 5000 \
            --soft_annealing \
            --soft_eta_min $soft_min --soft_eta_max $soft_max \
            --hard_annealing \
            --hard_eta_min $hard_min --hard_eta_max $hard_max

    python render.py -s $dataset --model_path "$workspace/$experiment_name" -r 8 --near 10  
    python spiral.py -s $dataset --model_path "$workspace/$experiment_name" -r 8 --near 10 

    python metrics.py --model_paths "$workspace/$experiment_name" #-- Need to think about data splits before I do this and maybe manually do some stuff...

done

# Experiment 2 - Trying annealing the soft regularisation but over a wider interval?

soft_min=1.0
soft_max=1.5
# Then the code above with the relevant parameters filled in