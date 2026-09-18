from .paraphrase_generation import lexical_substitute
import numpy as np
import torch
import heapq
from common.models import model_bart, tokenizer_bart, bart_scorer, model_bleu, tokenizer_bleu, device
def generateCandidates(text, position, top_k = 30):
    mod_sentences = []
    sentence_words = text.split()
    mod_sentences = np.array([sentence_words]*top_k, dtype=object)
    with torch.no_grad():
        candidates = lexical_substitute(model_bart, tokenizer_bart, sentence_words, target_index=position, beam_size=20, max_aheads=5)
        print("pos lexical")
        candidates = candidates[:top_k]
        mod_sentences[:,position] = [c.word for c in candidates[:top_k]]
        mod_sentences = [" ".join(m) for m in mod_sentences]
        print("pre bleu")
        scores_bleu = model_bleu(**tokenizer_bleu([text]*top_k, mod_sentences[:top_k], padding=True, return_tensors='pt').to(device))[0].squeeze()
        print("pre bart")
        scores_bart = bart_scorer.score([text]*top_k, mod_sentences[:top_k])
        print("pre atribuicao")
    for c,b,ba in zip(candidates, scores_bleu, scores_bart):
        c.score_bleu = b
        c.score_bart = ba
        print(f"{c.word} | {c.final_score} ")
    top_candidates = heapq.nlargest(
		20,
		candidates,
		key=lambda x: x.final_score
	)
    return [(c.word, {"final_score" : float(c.final_score)}) for c in top_candidates]	

