from common import Encoder
import torch
from sentence_transformers import util
from .utils import (
	mark_target,
	swap_candidate,
	mark_target
)
from nltk.corpus import wordnet
import torch.nn.functional as F
	
def ssimilarity_score(self, orig_text, mods_text):
	if self.encoder_type == Encoder.BINARY:
		orig_tens = self.encoder.encode(orig_text, convert_to_tensor=True)
		mods_tens = self.encoder.encode(mods_text, convert_to_tensor=True)

		b_scores = util.cos_sim(orig_tens, mods_tens)[0].tolist()
		return b_scores 
	else:
		pairs = [(orig_text,mod_text) for mod_text in mods_text]
		c_scores = self.encoder.predict(pairs)
		return c_scores

@torch.no_grad()
def validation_score(self, text, candidates, target_position, batch_size=16):
	self.model_bert.eval()
	
	orig_inputs = self.tokenizer_bert(text, return_tensors="pt", truncation=True)
	orig_inputs = {k: v.to(self.device) for k, v in orig_inputs.items()}
	
	orig_outputs = self.model_bert(**orig_inputs, output_hidden_states=True, output_attentions=True)
	
	h_orig = torch.cat(orig_outputs.hidden_states[-4:], dim=-1) 
	seq_len = h_orig.size(1)
	
	if target_position >= seq_len:
		target_position = seq_len - 1
	
	num_candidates = len(candidates)
	v_scores = torch.empty(num_candidates, device=self.device)
	
	# Processar os candidatos em BATCHES
	for start in range(0, num_candidates, batch_size):
		end = min(start + batch_size, num_candidates)
		batch_cands = candidates[start:end]
		
		cand_inputs = self.tokenizer_bert(batch_cands, return_tensors="pt", padding="max_length", max_length=seq_len, truncation=True)
		cand_inputs = {k: v.to(self.device) for k, v in cand_inputs.items()}
		
		cand_outputs = self.model_bert(**cand_inputs, output_hidden_states=True, output_attentions=True)
		h_cands = torch.cat(cand_outputs.hidden_states[-4:], dim=-1)
		
		# Vetorização da Atenção
		att_stack = torch.stack(cand_outputs.attentions, dim=0)
		w_ik = att_stack[:, :, :, :seq_len, target_position].mean(dim=(0, 2))
		
		# Vetorização do Cosseno
		h_orig_expanded = h_orig.expand(end - start, -1, -1)
		cs = F.cosine_similarity(h_orig_expanded, h_cands, dim=-1)
		
		v_scores[start:end] = (w_ik * cs).sum(dim=1)
		
	# Retorna o tensor que já nasceu e permaneceu na GPU
	return v_scores.tolist()
# @torch.no_grad()
# def validation_score(self,text,candidates,target_position):
#     # o que vou ter que fazer aqui?
#     # 1- receber texto e textos modificados com candidatos
#     # 2- a partir disso calcular a similaridade entre cada par original - modificado
#     # 3- para calcular similaridade do par: 
#         # Somatório de 1 até len(text) de atenção entre token i e token alvo  * similaridade por cosseno(rep_cont(xi), rep_cont(x'i)
# 	self.model_bert.eval()
# 	inputs = self.tokenizer_bert([text] + candidates, return_tensors="pt", padding=True,truncation =True )
# 	inputs = {k:v.to(self.device) for k,v in inputs.items()}
    
# 	outputs = self.model_bert(**inputs)
# 	hidden_states = outputs.hidden_states[-4:]
# 	h = torch.cat(hidden_states,dim=-1)
# 	h_orig = h[0].unsqueeze(0)     
# 	h_cands = h[1:] 
	
# 	att_stack = torch.stack(outputs.attentions, dim=0)
# 	v_score = [0] * len(candidates)
#     #iterando sobre cada um dos candidatos a substituto
# 	for cand in range (len(candidates)):
#         # iterando sobre cada palavra de cada um dos candidatos
# 		for i in range (len(h[0,:])):
# 			a_ik = att_stack[:,cand,:,i, target_position]
# 			w_ik = a_ik.mean().item()
# 			cs = F.cosine_similarity(h[0,i], h[cand+1,i], dim=0)
# 			v_score[cand]+=w_ik*cs
# 	return v_score
	

def gloss_selector(self, text, candidate):
    
    # Pego os sets de sinônimos de um candidato
	synsets = wordnet.synsets(candidate)
	if len(synsets) == 0:
		return ""
	glosses = [ f"'{candidate}': {s.definition()}" for s in synsets]
	
	inputs = self.tokenizer_gloss( [text] * len(glosses), glosses, return_tensors = "pt", padding=True, truncation=True, max_length = 510)

	
	inputs = {
		k: v.to(self.device)
		for k, v in inputs.items()
	}
	
	with torch.inference_mode():
		outputs = self.model_classification(**inputs)

	
	logits = outputs.logits

	probs = torch.softmax(logits, dim=-1)
	
    # pega probabilidade da classe YES
	yes_probs = probs[:, 1]
	best_idx = torch.argmax(yes_probs).item()
	
	return synsets[best_idx].definition()


def gloss_selector_batch( 
	self,
	texts_per_candidate: list[str],
	candidates: list[str]
):
	all_texts = []
	all_glosses = []
	candidate_ranges = []
	for text, candidate in zip(texts_per_candidate, candidates):
		synsets = wordnet.synsets(candidate)
		if not synsets:
			candidate_ranges.append((len(all_texts), len(all_texts),[]))  # range vazio
			continue

		glosses = [f"'{candidate}': {s.definition()}" for s in synsets]
		start = len(all_texts)
		all_texts.extend([text] * len(glosses))
		all_glosses.extend(glosses)
		candidate_ranges.append((start, start + len(glosses), synsets))
	
	inputs = self.tokenizer_gloss(
		all_texts, all_glosses,
		return_tensors="pt", padding=True, truncation=True, max_length = 510
	)
	inputs = {k: v.to(self.device) for k, v in inputs.items()}
	batch_size = 32
	
	all_yes_probs = []
	
	with torch.inference_mode():
	
		for start in range(0, len(all_texts), batch_size):
	
			end = start + batch_size
			
			batch_inputs = {
				k: v[start:end]
				for k, v in inputs.items()
			}
			
			outputs = self.model_classification(**batch_inputs)
			
			probs = torch.softmax(outputs.logits, dim=-1)
			
			all_yes_probs.append(
				probs[:, 1]
			)
			del outputs
			del probs
	
	yes_probs = torch.cat(all_yes_probs)	
	
	# with torch.inference_mode():
	# 	outputs = self.model_classification(**inputs)

	# probs = torch.softmax(outputs.logits, dim=-1)
	# yes_probs = probs[:, 1]

	results = []
	for start, end, synsets in candidate_ranges:
		if not synsets:
			results.append("")  
			continue

		best_idx = torch.argmax(yes_probs[start:end]).item()
		results.append(synsets[best_idx].definition())

	return results

def gloss_score(self,text,target_position,candidates):
    
    #print("Score_gloss de um candidato é calculado como: cos_sim( gloss_contextualizado(palavra original), gloss_contextualizado(candidato))")
    #print("\033[94m--\033[m"*80)
	original_word, marked_text = mark_target(text, target_position, return_target_word=True)
	orig_gloss = gloss_selector(self, marked_text,original_word)
	candidates_gloss=[]
	mod_texts = [
		mark_target(swap_candidate(text,c, target_position), target_position)
		for c in candidates
	]
	candidates_gloss = gloss_selector_batch(self, mod_texts, candidates)
	if self.encoder_type == Encoder.BINARY:
		orig_emb = self.encoder.encode(orig_gloss,convert_to_tensor=True)
		bi_scores = []
		candidates_emb = self.encoder.encode(candidates_gloss ,convert_to_tensor=True)
		bi_scores = util.cos_sim(orig_emb, candidates_emb)[0].tolist()
		return bi_scores
	else:
		pairs = [(orig_gloss, c) for c in candidates_gloss]
		cross_scores = self.encoder.predict(pairs)
		return cross_scores
	
	
	#print(f"alvo: {original_word}")
	#print(f"candidatos: {candidates}")
	
		
	#for c,score in zip(candidates, cross_scores):
	#    print(f"S_g({c}) = {score}")




