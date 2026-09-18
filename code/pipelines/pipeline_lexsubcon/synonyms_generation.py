import torch
import heapq
from common.enums import Encoder

from .candidates import (
    synonym_gen
)
from .scoring import (
    ssimilarity_score,
    validation_score,
	gloss_score
)

from .utils import (
    mark_target,
    position_handler,
    swap_candidate
)

from common.models import load_models


class LexSubPipeline:

	def __init__(self, encoder_type, threshold,top_k):
		self.encoder_type = Encoder(encoder_type)
		self.threshold = threshold
		self.top_k = top_k
		(
			self.tokenizer_bert,
			self.model_bert,
			self.encoder,
			self.model_classification,
			self.tokenizer_gloss,
			self.device
		) = load_models(encoder_type)

	def generate_synonyms(self, word):

		return synonym_gen(word)

	def interpolate_candidates(self,input_ids,target_position,synonyms,top_k=None, weight = 0.25):
		top_k = top_k or self.top_k
		input_emb = self.model_bert.get_input_embeddings()(input_ids['input_ids'].to(self.device))
		
		synonym_ids = []
		if synonyms:
			for s in synonyms:
				input_s = self.tokenizer_bert(s)['input_ids']
				if len(input_s) != 3 or input_s[0] == '[UNK]':
					continue
				synonym_ids.append(input_s)
			if synonym_ids:
				synonym_ids = torch.tensor(synonym_ids,dtype=torch.long, device=self.device)
				emb_synonyms = self.model_bert.get_input_embeddings()(synonym_ids)
				emb_mean = emb_synonyms.mean(dim=(0,1))
				input_emb[0][target_position] = ( input_emb[0][target_position] + emb_mean)/2
		elif not synonyms or not synonym_ids :
			sigma = 0.01
			gausian_noise = torch.randn_like(input_emb[0][target_position]) * sigma
			input_emb[0][target_position] += gausian_noise
			
		
		token_logits = self.model_bert(inputs_embeds=input_emb).logits
		token_probs = torch.softmax(token_logits[0,target_position,:], dim = -1)
		top_k_probs, top_k_tokens = torch.topk(token_probs, top_k)
		tokens = self.tokenizer_bert.convert_ids_to_tokens(top_k_tokens)
		return tokens, top_k_probs
		
	## Mix up Embeddings
	def generate_candidates(
		self,
		text,
		target_index,
		top_k=None
	):
	
		top_k = top_k or self.top_k
	
		inputs, target_token_position = position_handler(self, text,target_index)
		synonyms = self.generate_synonyms(text.split(' ')[target_index])
	
		tokens, probs = self.interpolate_candidates(inputs,target_token_position ,synonyms, top_k)
		
		candidates_dict = {}
	
		for (token,prob) in zip(tokens,probs):
			if token == text.split(" ")[target_index]:
				continue
			score = prob.item()
			candidates_dict[token] = {
				'proposed_score': score,
				'final_score': 0.05*score,
			}
		return candidates_dict
	
	
	##################################################
	# Scoring
	##################################################
	
	def gloss_similarity(
		self,
		original_sentence,
		target_word_position,
		candidates
	):
		
		return gloss_score(
			self,
			original_sentence,
			target_word_position,
			candidates,
		)
	
	def semantic_similarity(
		self,
		original_sentence,
		candidate_sentences
	):
		
		return ssimilarity_score(
			self,
			original_sentence,
			candidate_sentences,
		)
	
	def validate_candidate(
		self,
		original_sentence,
		candidates_sentence,
		target_position
	):
	
		return validation_score(
			self,
			original_sentence,
			candidates_sentence,
			target_position
		)
	
	##################################################
	# Main Pipeline
	##################################################
	
	def rank(
		self,
		text,
		target_index,
		top_k=None
	):
		
		candidates = self.generate_candidates(
			text,
			target_index,
			top_k
		)
		#print(text)
		#print(target_index)
		gloss_score = self.gloss_similarity(text, target_index, candidates.keys())
		for score,candidate in zip(gloss_score,candidates.keys()):
			candidates[candidate]["gloss"] = score 
			candidates[candidate]["final_score"] += score * 0.05
		
		m_text = [swap_candidate(text,c,target_index) for c in candidates.keys()]
		ssimilarity_score = self.semantic_similarity(text,m_text)
		for score,candidate in zip(ssimilarity_score,candidates.keys()):
			candidates[candidate]["ssimilarity"] = score
			candidates[candidate]["final_score"] += score 		

		v_score = self.validate_candidate(text,m_text,target_index)
		
		for  score, candidate in zip(v_score,candidates.keys()):
			candidates[candidate]["v-score"] = score
			candidates[candidate]["final_score"] += 0.5 * score
		
		top10 = heapq.nlargest(
		    10,
		    candidates.items(),
		    key=lambda x: x[1]["final_score"]
		)

		top10_b = [item for item in top10 if item[1]["final_score"] > self.threshold]
		
		return (top10_b)
