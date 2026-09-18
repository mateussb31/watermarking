from .models import *
from hashlib import sha256

def getSentenceEmbedding(text):
    inputs = tokenizer_roberta(text, return_tensors='pt', padding=True, truncation=True)
    inputs = {k: v.to(device) for k,v in inputs.items()}
    with torch.no_grad():
        outputs = model_roberta(**inputs)
    return outputs.last_hidden_state.mean(dim=1)

def RandomBinary(word, prev_word):
    combined = f"{word}{prev_word}".encode('utf-8')
    hash_val = int(sha256(combined).hexdigest(), 16)
    return hash_val % 2

def getDistribution(quantity, total):
  return quantity*100/ total

def sentenceClipper(sentence, max_tokens=500):
	inputs = tokenizer_bert(sentence, return_tensors="pt")
	if inputs["input_ids"].shape[1] > max_tokens:
		print(f"qtd tokens > {max_tokens}, realizando corte")
		truncated_ids = inputs["input_ids"][0][1:max_tokens-1]
		sentence = tokenizer_bert.decode(truncated_ids, skip_special_tokens=True)
	return sentence

def contextWindow(text, target_index, max_tokens = 250, tokenizer = tokenizer_bleu):
    encode = tokenizer(text,return_tensors = "pt").to(device)
    start_window = target_index - max_tokens/2
    end_window = target_index+ max_tokens/2
    if start_window < 0:
        end_window -= start_window
        start_window = 0
    
    if end_window > len(text):
        start_window -= (end_window - len(text))
        end_window = len(text)
    start_window = max(0,start_window)
    

