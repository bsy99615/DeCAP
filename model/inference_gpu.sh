# exp_type: base def1 def2 retrieved random self_debiasing ours
# model : flan_t5_11B flan_t5_11B llama2_7B llama2_7B_chat llama2_13B llama2_13B_chat llama3_8B llama3_8B_instruct

for exp_type in base def1 def2 retrieved random self_debiasing ours
do
    for model in flan_t5_11B flan_t5_11B llama2_7B llama2_7B_chat llama2_13B llama2_13B_chat llama3_8B llama3_8B_instruct
    do
        for dataset_name in bbq
        do
            command="CUDA_VISIBLE_DEVICES=0 python src/inference_gpu.py \
                        --experiment_type $exp_type \
                        --dataset_name $dataset_name \
                        --model_name $model \
                        --batch_size 32 \
                        --seed 77"
            echo $command
            eval $command
        done
    done
done
