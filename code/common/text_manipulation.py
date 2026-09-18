

from .models import pos_tagger, tokenizer_bert

def POSFilter(text):
    inclusion_list = ["NN","VBN","NNS","JJ","VBG","VB","RB"]
    filtered_list = pos_tagger(text)
    
    for word in filtered_list:
        #print(word["word"], "->", word["entity_group"])
        if(word["entity_group"] in inclusion_list):
            return 1
        else:
            return 0

def sentenceClipper(sentence, max_tokens=500):
	inputs = tokenizer_bert(sentence, return_tensors="pt")
	if inputs["input_ids"].shape[1] > max_tokens:
		print(f"qtd tokens > {max_tokens}, realizando corte")
		truncated_ids = inputs["input_ids"][0][1:max_tokens-1]
		sentence = tokenizer_bert.decode(truncated_ids, skip_special_tokens=True)
	return sentence


