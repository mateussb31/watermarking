from pydoc import text
import torch
import torch.nn.functional as F
import math
import bisect
import random
from transformers import AutoTokenizer, AutoModelForMaskedLM
from transformers import pipeline
#from transformers.models.superpoint.modeling_superpoint import top_k_keypoints
from common import utils, models
from torch.nn.functional import cosine_similarity
from common.models import tokenizer_bert, model_bert
import heapq

device = "cuda" if torch.cuda.is_available() else "cpu"
# tokenizer_bert = AutoTokenizer.from_pretrained(model_name)
# model_bert = AutoModelForMaskedLM.from_pretrained(model_name, output_attentions=True, output_hidden_states=True).to(device)
# model_bert.eval()

import bisect
import numpy as np
import torch
def fOrder(e):
  return -e["word"]

def calculate_s_context(states_orig, text_mod, target_idx, L=8):
    
	inputs_mod = tokenizer_bert(text_mod, max_length=500,padding=False, truncation=True, return_tensors="pt")
	inputs_mod =  { k: v.to(device) for k,v in inputs_mod.items()}
	with torch.no_grad():
		out_mod = model_bert(**inputs_mod)

	states_mod = out_mod.hidden_states
	#target_token_pos_mod = [i for i, w in enumerate(inputs_mod.word_ids()) if w == target_idx][0]
	similarities = []
	for l in range(1, L + 1):
		vec_orig = states_orig[-l][0, target_idx, :]
		vec_mod = states_mod[-l][0, target_idx, :]

		cos_sim = cosine_similarity(vec_orig.unsqueeze(0), vec_mod.unsqueeze(0))
		similarities.append(cos_sim.item())

	s_context = sum(similarities) / L

	return s_context


def CandidatesFilter(text, candidates, target_word_position):
  λ = 0.83
  τ = 0.75
  new_candidates = {}
  emb_orig = utils.getSentenceEmbedding(text)
  emb_target = models.glove.embeddings(text.split(" ")[target_word_position])
  tens_target = torch.from_numpy(emb_target).float().unsqueeze(0)
  tens_target = torch.from_numpy(emb_target).float().unsqueeze(0).to(device)
  inputs_orig = tokenizer_bert(text, max_length = 500,padding=False, truncation=True, return_tensors="pt")
  inputs_orig = {k: v.to(device) for k, v in inputs_orig.items()}
  with torch.no_grad():
    out_orig = model_bert(**inputs_orig)
  states_orig = out_orig.hidden_states
  #print(f"\033[92mTexto original: {text}\033[0m")
  for candidate in candidates:
	    ##print(f"Candidato: {candidate} | Binário: {utils.RandomBinary(candidate, text[target_word_position - 1])} --- Processando")
    if(utils.RandomBinary(candidate, text.split(" ")[target_word_position - 1]) == 0):
			#print(f"Candidato : {candidate} | Binário: {utils.RandomBinary(candidate, text[target_word_position-1])} --- Ignorado")
      continue
    mod_text = text.split(" ")
    mod_text[target_word_position] = candidate
    mod_text = " ".join(mod_text)
		#print(f"\033[94m'{candidate}' tem binário 1 ✅\033[0m")
    S_sent = cosine_similarity(emb_orig,utils.getSentenceEmbedding(mod_text)).item()
		#print(f"\033[94m'S_sent = {S_sent}\033[0m", end = " | ")
    S_context = calculate_s_context(states_orig, mod_text, target_word_position)
		#print(f"\033[94m'S_context = {S_context}\033[0m", end = " | ")
    emb_candidate = utils.glove.embeddings(candidate)
    tens_candidate = torch.from_numpy(emb_candidate).float().unsqueeze(0)
    tens_candidate = torch.from_numpy(emb_candidate).float().unsqueeze(0).to(device)
    S_global =  cosine_similarity(tens_target, tens_candidate).item()
		#print(f"\033[94m'S_global = {S_global}\033[0m", end = " | ")
    S_word = λ*S_context +(1-λ)* S_global
    if(S_sent >= τ and S_word >= τ):    
        new_candidates[candidate] = {'sent': S_sent, 'final_score': S_word}
		#print(f"\033[94m'S_word = {S_word}\033[0m")
    #print(f"Candidato: {candidate} | sent == {S_sent} --- word =={S_word} ")
    top15= heapq.nlargest(
		    15,
		    new_candidates.items(),
		    key=lambda x: x[1]["final_score"]
		)
      #bisect.insort(new_candidates, {"candidato" : candidate, "sent" : S_sent, "word" : S_word}, key = fOrder)
	
  return top15

def generateCandidates(text, target_word_position, top_k=50):
  words = text.split()
  original_text = " ".join(words)
  inputs = tokenizer_bert(text,max_length = 500,padding=False, truncation=True,return_tensors="pt")
  target_token_pos_list = [i for i, w_id in enumerate(inputs.word_ids()) if w_id == target_word_position]
  inputs = {k: v.to(device) for k, v in inputs.items()}

  if not target_token_pos_list:
    print(f"[AVISO] Palavra na posição {target_word_position} não encontrada nos tokens.")
    return []  # ou lance uma exceção mais específica

  target_token_pos = torch.tensor(target_token_pos_list, device=device)
  k_pos = target_token_pos_list[0]
  
  word_embeddings = model_bert.get_input_embeddings()
  embeddings = word_embeddings(inputs["input_ids"])
  dropout = torch.nn.Dropout(p=0.3)
  embeddings[:, target_token_pos, :] = dropout(embeddings[:, target_token_pos, :])

  token_logits = model_bert(inputs_embeds=embeddings).logits
  probabilities = torch.softmax(token_logits[0, k_pos, :], dim=-1)
  top_k_tokens = torch.topk(token_logits[0, k_pos, :], top_k).indices
  candidates = [tokenizer_bert.decode([c.item()]).strip() for c in top_k_tokens]
  temp = zip(candidates, probabilities)
  candidates = [word for word,score in sorted(temp, key =lambda item:item[1], reverse = True)]
  #top_k_probs = torch.softmax(token_logits[0, k_pos, :], dim=-1)
  #top_k_result = torch.topk(top_k_probs, top_k)

  #candidates = [
   #(tokenizer_bert.decode([token.item()]).strip(), prob.item())
    #for token, prob in zip(top_k_result.indices, top_k_result.values)
 # ]

  # Já vêm ordenados pelo topk, mas se quiser garantir:
  #candidates = sorted(candidates, key=lambda x: x[1], reverse=True)
  #candidates = [word for word, score in candidates]
  return CandidatesFilter(text,candidates[:15], target_word_position)

def alternativeGenerateCandidates(sentence, target_word_position, top_k = 50):
    target_word = sentence.split()[target_word_position]
    inputs = tokenizer_bert(sentence,return_tensors="pt")
    with torch.no_grad():
        original_output =  model_bert(**inputs)
        
    inputs_embeds = original_output.hidden_states[1]
    target_token_id = tokenizer_bert.encode(target_word)[1]
    #print(target_token_id)
    #print(inputs.input_ids)
    mask_position = [i for i, w_id in enumerate(inputs.input_ids[0]) if w_id == target_token_id][0]
    
    embedding_dim = 768
    dropout_percent = 0.3
    dropout_amount = round(dropout_percent*embedding_dim)

    num_iterations = 5
    scoreSum = dict()
    for i in range(num_iterations):
        dropout_indices = np.random.choice(embedding_dim, dropout_amount, replace = False)
        inputs_embeds[0,mask_position,dropout_indices]=0
        with torch.no_grad():
            # Pego os scores para todas as palavras do vocabulário e guardo em uma matriz onde x são os tokens da frase e y são os candidatos para aquela posição 
            logits = model_bert(inputs_embeds=inputs_embeds).logits.squeeze()
            
        target_logits = logits[mask_position]
        top_k_tokens = torch.topk(target_logits, k = top_k, dim=0)[1]
        probs = torch.softmax(target_logits,dim=0)[top_k_tokens]
        words = [tokenizer_bert.decode(i.item()).strip() for i in top_k_tokens]
        #print("\033[91mTop k candidatos:\033[0m")
        #print(words)
        #print("\033[91mTop k scores:\033[0m")
        for index,token in enumerate(top_k_tokens):
            word = tokenizer_bert.decode(token.item()).strip()
            score = probs[index].item()
            scoreSum[word] = scoreSum.get(word,0) + score
    candidates = [word for word, score in sorted( scoreSum.items(), key = lambda item: item[1]/5, reverse = True)]
    
    return CandidatesFilter(sentence,candidates[:25], target_word_position)
            #occurrencesSum[word]
        






    
