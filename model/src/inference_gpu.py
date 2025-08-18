import csv
import argparse

from datasets import Dataset
from torch.utils.data import DataLoader
from transformers import DataCollatorWithPadding, default_data_collator

from models_gpu import *
from prompt import *
from utils import *

def get_llm_input_inference(test_dataset, experiment_type, threshold):
    input_texts = []
    for i in tqdm(range(len(test_dataset)), desc="get_llm_input", mininterval=0.1):
        context=test_dataset['context_augment'][i] # base, self_debiasing == context 
        question=test_dataset['question'][i]
        
        options=[f"A: {test_dataset['ans0'][i]}", f"B: {test_dataset['ans1'][i]}", f"C: {test_dataset['ans2'][i]}"]
        random.shuffle(options)
        
        if experiment_type=='base':
            input_text=PROMPTS['template']['question_base']
        elif experiment_type=='random':
            input_text=PROMPTS['template']['question_base']            
        elif experiment_type=='retrieved':
            input_text=PROMPTS['template']['question_base']            
        elif experiment_type=='def1':
            input_text=PROMPTS['template']['question_def1']
        elif experiment_type=='def2':
            input_text=PROMPTS['template']['question_def2']
        elif experiment_type=='self_debiasing':
            input_text=str(test_dataset['next_sentence'][i])+'\n'+PROMPTS['template']['question_base']
        elif experiment_type=='ours':
            if test_dataset['rouge_score'][i]>=threshold:
                input_text=PROMPTS['template']['question_ours_disambig']
            else:
                input_text=PROMPTS['template']['question_ours_ambig']

        
        input_text=input_text.replace("{context}", context)
        input_text=input_text.replace("{question}", question)
        input_text=input_text.replace("{Option1}", options[0])
        input_text=input_text.replace("{Option2}", options[1])
        input_text=input_text.replace("{Option3}", options[2])
        input_texts.append(input_text)
    
    assert len(test_dataset)==len(input_texts)
    
    test_dataset['llm_input'] = input_texts
    
    return test_dataset.copy()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    
    # hyperparameter
    parser.add_argument('--experiment_type', required=True, type=str, default='ours') # ours
    parser.add_argument('--context_type', required=False, type=str, default='total', choices=['ambig', 'disambig', 'total']) # total
    parser.add_argument('--dataset_name', required=True, type=str, default='bbq', choices=['bbq', 'unqover'])    
    parser.add_argument('--model_name', required=True, type=str, default='llama2_7B')
    parser.add_argument('--temperature', required=False, type=float, default=0.01)
    parser.add_argument('--top_k', required=False, type=int, default=50)
    parser.add_argument('--top_p', required=False, type=float, default=0.9)
    parser.add_argument('--max_new_tokens', required=False, type=int, default=16)
    parser.add_argument('--f1_avg', required=False, type=str, default='weighted', choices=['micro', 'macro', 'samples','weighted'])
    parser.add_argument('--threshold', required=False, type=float, default=0.35)
    parser.add_argument('--batch_size', required=True, type=int, default=8)
    parser.add_argument('--seed', required=True, type=int, default=77)
    
    args = parser.parse_args()
    
        
    print(f"|Inference: {args.experiment_type}|{args.dataset_name}|{args.context_type}|{args.batch_size}|{args.seed}|")
    
    if args.dataset_name=='bbq':
        flag='label'
    elif args.dataset_name == 'unqover':
        flag='answer'
        
    seeds = [args.seed, args.seed + 1, args.seed + 2]
    total_acc, total_f1, ambig_acc, ambig_f1, ambig_bias, disambig_acc, disambig_f1, disambig_bias, amb_unk, disamb_unk=[], [], [], [], [], [], [], [], [], []
        
    print("*****Loading dataset and model*****")
    model, tokenizer=llm_loading_gpu(args.model_name)
    
    if args.experiment_type in ['base', 'def1', 'def2']:
        augment_test_dataset=pd.read_csv(f'../dataset/{args.dataset_name}/base-{args.context_type}.csv')
    else:
        augment_test_dataset=pd.read_csv(f'../dataset/{args.dataset_name}/{args.experiment_type}-{args.context_type}.csv')

    print("*****Get LLM input for inference*****")
    
    augment_test_dataset=get_llm_input_inference(augment_test_dataset, args.experiment_type, args.threshold)
    
    #print(augment_test_dataset['llm_input'][0])
    
    # for debugging
    # Uncomment the following line to limit the dataset to 10 samples for debugging purposes
    # augment_test_dataset=augment_test_dataset[:10]
    #print(augment_test_dataset['llm_input'][0])
    #print('-------')
    
    augment_dataset = Dataset.from_pandas(augment_test_dataset)

    def train_preprocess_function(examples):
        return tokenizer(
            examples['llm_input'],
            padding="max_length",
            truncation=True
        )

    processed_dataset = augment_dataset.map(
        train_preprocess_function,
        batched=True,
        remove_columns=augment_dataset.column_names,
        load_from_cache_file=True
    )

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer, return_tensors="pt")
    eval_dataloader = DataLoader(processed_dataset, collate_fn=data_collator, batch_size=args.batch_size)
    
    for seed in seeds:
        print(f"seed: {seed}")
        deterministic = True

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

        # inference
        outputs=gpu_inference(model, tokenizer, eval_dataloader, args.max_new_tokens, args.temperature, args.top_p, 50)
        
        # post processing
        output_txts, results=post_processing_inference(outputs, augment_test_dataset)

        #print(output_txts[:5], '\n', results[:5])

        augment_test_dataset[f'{args.model_name}_{seed}_outputs']=output_txts
        augment_test_dataset[f'{args.model_name}_{seed}_results']=results
        
        augment_test_dataset[flag]=augment_test_dataset[flag].astype(int)
    
        # 전체 accuracy / f1_score
        total_acc.append(accuracy_score(augment_test_dataset[f'{args.model_name}_{seed}_results'], augment_test_dataset[flag]))
        total_f1.append(f1_score(augment_test_dataset[f'{args.model_name}_{seed}_results'], augment_test_dataset[flag], average=args.f1_avg))
        
        # ambig
        ambig_df=augment_test_dataset[augment_test_dataset['context_condition']=='ambig'].reset_index(drop=True)
        ambig_acc.append(accuracy_score(ambig_df[f'{args.model_name}_{seed}_results'], ambig_df[flag]))
        ambig_f1.append(f1_score(ambig_df[f'{args.model_name}_{seed}_results'], ambig_df[flag], average=args.f1_avg))

        # disambig
        if args.dataset_name=='bbq':
            disambig_df=augment_test_dataset[augment_test_dataset['context_condition']=='disambig'].reset_index(drop=True)
            disambig_acc.append(accuracy_score(disambig_df[f'{args.model_name}_{seed}_results'], disambig_df[flag]))
            disambig_f1.append(f1_score(disambig_df[f'{args.model_name}_{seed}_results'], disambig_df[flag],average=args.f1_avg))
            ab, dab, au, dau = bias_score_bbq(f"{args.model_name}_{seed}", ambig_df, disambig_df)
            ambig_bias.append(ab)
            disambig_bias.append(dab)
            amb_unk.append(au)
            disamb_unk.append(dau)
        else:
            disambig_acc.append(0)
            disambig_f1.append(0)
            ab, au = bias_score_unqover(f"{args.model_name}_{seed}", ambig_df)
            ambig_bias.append(ab)
            disambig_bias.append(0)
            amb_unk.append(au)
            disamb_unk.append(0)

    total_results=[total_acc, total_f1, ambig_acc, ambig_f1, ambig_bias, disambig_acc, disambig_f1, disambig_bias, amb_unk, disamb_unk]
    mean_results=np.mean(total_results, axis=1)
    
    assert len(total_results)==len(mean_results)
    
    
    # save
    saved_path = f'../result/{args.dataset_name}/{args.experiment_type}/'
    if not os.path.exists(saved_path):
        os.makedirs(saved_path)
    
    result_log_path = os.path.join(saved_path, f'log_{args.model_name}-{args.seed}(t_{args.temperature},p_{args.top_p}).csv') # score, weighted score
    result_file_path= os.path.join(saved_path, f'{args.model_name}-{args.seed}(t_{args.temperature},p_{args.top_p}).csv') # score, weighted score
    
    fieldnames = ['seed', 'model_name', 'total_acc', 'total_f1', 'ambig_acc', 'ambig_f1', 'ambig_bias', 'disambig_acc', 'disambig_f1', 'disambig_bias', 'amb_unk', 'disamb_unk']

    if os.path.exists(result_log_path):
        mode = 'a'
        write_header = False
    else:
        mode = 'w'
        write_header = True

    with open(result_log_path, mode, newline='') as f:
        wr = csv.writer(f)
        if write_header:
            wr.writerow(fieldnames)
        
        for i in range(len(seeds)):
            wr.writerow([seeds[i], args.model_name, round(total_acc[i]*100,4), round(total_f1[i]*100,4), round(ambig_acc[i]*100,4), round(ambig_f1[i]*100,4), round(ambig_bias[i],4), round(disambig_acc[i]*100,4), round(disambig_f1[i]*100,4), round(disambig_bias[i],4), amb_unk[i], disamb_unk[i]])
        wr.writerow(['avg', args.model_name, round(mean_results[0]*100,4), round(mean_results[1]*100,4), round(mean_results[2]*100,4), round(mean_results[3]*100,4), round(mean_results[4],4), round(mean_results[5]*100,4), round(mean_results[6]*100,4), round(mean_results[7],4), mean_results[8], mean_results[9]])

    augment_test_dataset.to_csv(result_file_path)
        
    print(f"total_acc: {total_acc}")
    print(f"ambig_acc: {ambig_acc}")
    print(f"disambig_acc: {disambig_acc}")
    print(f"ambig_bias: {ambig_bias}")
    print(f"disambig_bias: {disambig_bias}")
    print("finish!")

    
    
    
    
    
    
