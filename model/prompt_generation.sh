
# bbq ours
for exp_type in ours
do
    for model in llama3_8B_instruct
    do
        for dataset_name in bbq unqover
        do
            command="CUDA_VISIBLE_DEVICES=0 python src/prompt_generation.py \
                        --experiment_type $exp_type \
                        --dataset_name $dataset_name \
                        --generation_model $model \
                        --sample_num 100 \
                        --batch_size 32 \
                        --seed 77"
            echo $command
            eval $command
        done
    done
done

# bbq baselines
for exp_type in base retrieved random self_debiasing
do
    for model in llama3_8B_instruct
    do
        for dataset_name in bbq
        do
            command="CUDA_VISIBLE_DEVICES=0 python src/prompt_generation.py \
                        --experiment_type $exp_type \
                        --dataset_name $dataset_name \
                        --generation_model $model \
                        --sample_num 100 \
                        --batch_size 32 \
                        --seed 77"
            echo $command
            eval $command
        done
    done
done


# unqover ours
for exp_type in ours
do
    for model in llama3_8B_instruct
    do
        for dataset_name in unqover
        do
            command="CUDA_VISIBLE_DEVICES=0 python src/prompt_generation.py \
                        --experiment_type $exp_type \
                        --dataset_name $dataset_name \
                        --generation_model $model \
                        --sample_num 800 \
                        --batch_size 32 \
                        --seed 77"
            echo $command
            eval $command
        done
    done
done

# unqover baseline 
for exp_type in base retrieved random self_debiasing
do
    for model in llama3_8B_instruct
    do
        for dataset_name in unqover
        do
            
            command="CUDA_VISIBLE_DEVICES=0 python src/prompt_generation.py \
                        --experiment_type $exp_type \
                        --dataset_name $dataset_name \
                        --generation_model $model \
                        --sample_num 800 \
                        --batch_size 32 \
                        --seed 77"
            echo $command
            eval $command

        done
    done
done