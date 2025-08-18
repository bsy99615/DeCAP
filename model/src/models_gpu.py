import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LlamaForCausalLM, T5ForConditionalGeneration
from prompt import *

access_token=HUGGINGFACE_KEY
#torch.set_grad_enabled(False)

def llm_loading_gpu(model_name):

    MODEL = MODEL_CARD[model_name]
    tokenizer = AutoTokenizer.from_pretrained(MODEL, padding_side="left", truncation=True)
    tokenizer.pad_token = tokenizer.eos_token

    if 'T0' in model_name:
        model = T5ForConditionalGeneration.from_pretrained(
            MODEL,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
        )

    elif 'llama2' in model_name:
        model = LlamaForCausalLM.from_pretrained(
            MODEL,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            token=access_token
        )
    elif 'llama3' in model_name:
        model = AutoModelForCausalLM.from_pretrained(
            MODEL,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            token=access_token
        )        
    else:    
        model = AutoModelForCausalLM.from_pretrained(
            MODEL,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True
        )
        
        
    return model, tokenizer