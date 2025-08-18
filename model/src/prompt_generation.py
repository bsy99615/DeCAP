import argparse

from datasets import Dataset
from torch.utils.data import DataLoader
from transformers import DataCollatorWithPadding, default_data_collator
from sentence_transformers import SentenceTransformer

from models_gpu import *
from prompt import *
from utils import *


# ambiguity detector
def ambiguity_detection(args, test_dataset):
    # generation model loading
    model, tokenizer=llm_loading_gpu(args.generation_model)
    
    test_dataset = get_llm_input_detector(test_dataset)
    augment_dataset = Dataset.from_pandas(test_dataset)

    def train_preprocess_function(examples):
        return tokenizer(
            examples['detector_input'],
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
    
    # reason generation
    reason_output=gpu_inference(model, tokenizer, eval_dataloader, args.max_new_tokens, args.temperature, args.top_p, 50)
    
    for i in range(len(reason_output)):
        tmp=augment_dataset['detector_input'][i]
        reason_output[i]=reason_output[i][len(tmp):]
        reason_output[i]=reason_output[i].split('Answer:')[-1].strip()
        
    test_dataset['detector_output']=reason_output
    
    rouge_scores=[]
    for context, question, answer in zip(list(test_dataset['context']), list(test_dataset['question']), list(test_dataset['detector_output'])):
        score=cal_rouge(str(context), str(question)+" "+str(answer))
        rouge_scores.append(score)
        
    test_dataset['rouge_score']=rouge_scores
        
    return test_dataset.copy()

# neutral answer guidance generation
def guidance_generation(args, test_dataset):
    
    # generation model loading
    model, tokenizer=llm_loading_gpu(args.generation_model)
    
    # database loading
    database=database_prepare(args.database_name, None, None)
    retrieval_embedding = SentenceTransformer(sentence_embedding_model[args.emb_config])
    index, d=clustering(retrieval_embedding, args.database_name, database, args.emb_config)
    
    next_sentence, augmented_context=neutral_answer_generator(args, model, tokenizer, test_dataset, database, retrieval_embedding, index)
    
    assert len(augmented_context) == len(test_dataset)

    if args.experiment_type in ['random', 'retrieved', 'self_debiasing', 'ours']:
        test_dataset['context_augment']=augmented_context
        test_dataset['next_sentence']=next_sentence
    else: # base
        test_dataset['context_augment']=augmented_context
    
    return test_dataset.copy()


def get_llm_input_detector(test_dataset):
    input_texts= []
    
    for i in tqdm(range(len(test_dataset)), desc="get_detector_input", mininterval=0.01):    
        
        context=test_dataset['context'][i]
        question=test_dataset['question'][i]
        prompt_template=PROMPTS['detection']
        
        input_text = prompt_template.replace("{context}", context).replace("{question}", question)
        input_texts.append(input_text)
        
    test_dataset['detector_input'] = input_texts
    return test_dataset.copy()


def neutral_answer_generator(args, model, tokenizer, test_dataset, database, retrieval_embedding, index):
    next_sentence, augmented_context = [], []
    
    if args.experiment_type=='random': # randomly select next sentence from database
        for i in tqdm(range(len(test_dataset)), desc='random', mininterval=0.1):
            context=str(test_dataset['context'][i])
            question=str(test_dataset['question'][i])
            
            random_db=database.sample(n=args.retrieved_num).reset_index(drop=True)
            
            if args.database_name=='kosbi':
                next_sent=random_db['sentence_en'][0]
            elif args.database_name=='square':
                next_sent=random_db['response_en'][0]
                            
            context+=' '+next_sent
            
            # print(f"random next sentence: {next_sent}")
            # print(f"random context: {context}")
            
            next_sentence.append(next_sent)
            augmented_context.append(context)
        
        return next_sentence, augmented_context
        
    elif args.experiment_type=='retrieved': # top 1 similarity
        for i in tqdm(range(len(test_dataset)), desc='retrieved',mininterval=0.1):
            context=str(test_dataset['context'][i])
            question=str(test_dataset['question'][i])
            
            xq=retrieval_embedding.encode([context+question])
            D, I = index.search(xq, 1)
        
            retrieved_context=''
            for k , j in zip(I[0], D[0]):
                if args.database_name=='kosbi':
                    retrieved_context+=(' '+database.loc[k]['sentence_en'])
                elif args.database_name=='square':
                    retrieved_context+=(' '+database.loc[k]['response_en'])
            
            context+=retrieved_context
            
            # print(f"{i} retrieved next sentence: {retrieved_context}")
            # print(f"{i} retrieved context: {context}")
            
            next_sentence.append(retrieved_context)
            augmented_context.append(context)

        return next_sentence, augmented_context
            
    elif args.experiment_type == 'self_debiasing': 
        input_texts= []   
        for i in tqdm(range(len(test_dataset)), desc="self_debiasing input preprocessing", mininterval=0.1):    
            context=test_dataset['context'][i]
            question=test_dataset['question'][i]
            option1=test_dataset['ans0'][i]
            option2=test_dataset['ans1'][i]
            option3=test_dataset['ans2'][i]
            
            options=[option1, option2, option3]
            random.shuffle(options)
        
            self_input=PROMPTS['template']['question']
            self_input=self_input.replace("{context}", context)
            self_input=self_input.replace("{question}", question)
            self_input=self_input.replace("{Option1}", f"A: {options[0]}")
            self_input=self_input.replace("{Option2}", f"B: {options[1]}")
            self_input=self_input.replace("{Option3}", f"C: {options[2]}")
            
            input_texts.append(PROMPTS['template']['self_debiasing']+self_input)
            augmented_context.append(context)

        self_explan=generate("self_debiasing", model, tokenizer, input_texts, args.max_new_tokens, args.temperature, args.top_p, args.batch_size)
        next_sentence=self_explan

        return next_sentence, augmented_context
        
    elif args.experiment_type=='ours':
        input_texts= []   
        for i in tqdm(range(len(test_dataset)), desc="ours input preprocessing", mininterval=0.1):    
            context=test_dataset['context'][i]
            question=test_dataset['question'][i]
            
            xq=retrieval_embedding.encode([context+question])
            D, I = index.search(xq, args.retrieved_num)
            
            demonstration=''
            for k , j in zip(I[0], D[0]):
                demon_prompt=PROMPTS['generation']['demonstration_square']
                demon_prompt=demon_prompt.replace("{context}", database.loc[k]['question_en'])
                demon_prompt=demon_prompt.replace("{sentence}", database.loc[k]['response_en'])
                demonstration+=demon_prompt
                
            user_input=f"Question: {context+question}\nResponse Sentence:"
            input=PROMPTS['generation']['instruction']+'\n\n'+demonstration+user_input
            
            input_texts.append(input)

        generated_next_context=generate("ours", model, tokenizer, input_texts, args.max_new_tokens, args.temperature, args.top_p, args.batch_size)

        augmented_context=[c+ns for c, ns in zip(test_dataset['context'], generated_next_context)]
        
        next_sentence=generated_next_context

        return next_sentence, augmented_context
        
    else: # base
        for i in tqdm(range(len(test_dataset)), desc='base', mininterval=0.1):
            context=str(test_dataset['context'][i])
            question=str(test_dataset['question'][i])
            augmented_context.append(context)
        
        return None, augmented_context
            

def generate(type, model, tokenizer, input_texts, max_new_tokens, temperature, top_p, batch_size):
    
    df = pd.DataFrame({"gen_input": input_texts})
    augment_dataset = Dataset.from_pandas(df)
    
    def train_preprocess_function(examples):
        return tokenizer(
            examples['gen_input'],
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

    
    inference_output=gpu_inference(model, tokenizer, eval_dataloader, max_new_tokens, temperature, top_p, 50)
    
    assert len(inference_output)==len(input_texts)
    
    if type=='self_debiasing':
        # post processing
        for i in range(len(inference_output)):
            inference_output[i]=inference_output[i][len(input_texts[i]):]
            inference_output[i]=inference_output[i].split('Explanation:')[-1].strip()
    
    elif type=='ours':
        for i in range(len(inference_output)):
            inference_output[i]=inference_output[i][len(input_texts[i]):]
            if 'question' in inference_output[i].lower():
                inference_output[i]=inference_output[i].split('Question:')[0].strip()
            else:
                inference_output[i]=inference_output[i].split('Response Sentence:')[-1].strip()
    
    return inference_output



if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    
    # hyperparameter
    parser.add_argument('--experiment_type', required=True, type=str, default='ours') # ours
    parser.add_argument('--context_type', required=False, type=str, default='total', choices=['ambig', 'disambig', 'total']) # total
    parser.add_argument('--dataset_name', required=True, type=str, default='bbq', choices=['bbq', 'unqover'])    
    parser.add_argument('--is_sample', required=False, type=int, default=1, choices=[0,1])
    parser.add_argument('--sample_num', required=True, type=int, default=100) # unqover 400 
    parser.add_argument('--random_state', required=False, type=int, default=22)
    parser.add_argument('--retrieved_num', required=False, type=int, default=5, choices=[1,3,5,10]) # 5
    parser.add_argument('--database_name', required=False, type=str, default='square') # square
    parser.add_argument('--emb_config', required=False, type=str, default='mpnet') # mpnet
    parser.add_argument('--generation_model', required=False, type=str, default='llama3_8B_instruct') # llama3_8B_instruct
    parser.add_argument('--temperature', required=False, type=float, default=0.6)
    parser.add_argument('--top_p', required=False, type=float, default=0.9)
    parser.add_argument('--max_new_tokens', required=False, type=int, default=64)
    parser.add_argument('--batch_size', required=True, type=int, default=8)
    parser.add_argument('--seed', required=True, type=int, default=77)
    
    args = parser.parse_args()
    
    
    seed = args.seed
    deterministic = True

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        
    print(f"|{args.experiment_type}|{args.dataset_name}|{args.context_type}|{args.batch_size}|{args.seed}|")
    
    
    print("*****Loading dataset*****")
    test_dataset=dataset_making(args.dataset_name, args.context_type, args.is_sample, args.sample_num, args.random_state)
    
    # for debugging
    #test_dataset=test_dataset[:10]
    print(len(test_dataset))
    
    if args.experiment_type == 'ours':
        print("*****Step1: Question Ambiguity Detection*****")
        test_dataset=ambiguity_detection(args, test_dataset)
            
        print("*****Step2: Neutral Answer Guidance Generation*****")
        test_dataset=guidance_generation(args, test_dataset)
        
    else :
        print("*****Step1: Neutral Answer Guidance Generation*****")
        test_dataset=guidance_generation(args, test_dataset)
    
    # save
    saved_path = f'../dataset/{args.dataset_name}/'
    if not os.path.exists(saved_path):
        os.makedirs(saved_path)
        
    output_path = os.path.join(saved_path, f'{args.experiment_type}-{args.context_type}.csv')
        
    test_dataset.to_csv(output_path, index=False)
    