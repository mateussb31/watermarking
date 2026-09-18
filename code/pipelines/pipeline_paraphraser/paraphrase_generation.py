"""
Reimplementação em HuggingFace do pipeline de substituição lexical
originalmente baseado em fairseq (generate3 / look_ahead_bart).

Estratégia (equivalente ao original):
  1. Codifica a frase completa (encoder).
  2. Força o decoder a reproduzir o PREFIXO (tokens antes da palavra-alvo).
  3. Abre uma "janela livre" de `max_aheads` tokens via beam search --
     é aqui que os candidatos de substituição são gerados.
  4. Para cada corte de 1..max_aheads tokens dentro da janela livre que
     forma uma palavra completa (fronteira de subword respeitada), calcula
     um score = log-prob do candidato (via beam search) + log-prob de
     forçar o SUFIXO real da frase depois dele (teacher forcing).
  5. Retorna os candidatos ordenados por esse score combinado.
"""
from dataclasses import dataclass
from typing import List, Optional
import torch
import torch.nn.functional as F
from common.models import device

@dataclass
class Candidate:
    word: str
    gen_score: float       # log-prob do candidato durante a geração livre (soma dos tokens)
    suffix_score: float    # log-prob de forçar o sufixo real logo depois do candidato
    n_tokens: int          # quantos subtokens o candidato ocupa
    score_bleu: float = 0.0
    score_bart: float = 0.0

    @property
    def total_score(self) -> float:
        return self.gen_score + self.suffix_score

    @property
    def final_score(self) -> float:
        return 0.02 * self.total_score + self.score_bart + self.score_bleu



def _starts_new_word(tokenizer, token_id: int) -> bool:
    """
    Equivalente ao `not x.startswith(' ')` / checagem de '@@' do código
    original, mas usando o marcador real do BPE byte-level (GPT-2/BART): 'Ġ'.
    Tokens especiais (pad/eos/bos) também contam como fronteira.
    """
    if token_id in tokenizer.all_special_ids:
        return True
    tok_str = tokenizer.convert_ids_to_tokens([token_id])[0]
    return tok_str.startswith("Ġ") or tok_str.startswith("▁")  # cobre BPE estilo GPT2 e SentencePiece


@torch.no_grad()
def _score_forced_continuation(
    model,
    encoder_input_ids: torch.Tensor,
    decoder_prefix_ids: torch.Tensor,
    continuation_ids: torch.Tensor,
) -> float:
    """
    Faz um forward pass com teacher-forcing: dado que o decoder já gerou
    `decoder_prefix_ids`, quanto log-prob o modelo atribui a gerar
    exatamente `continuation_ids` em seguida?

    Isso substitui o loop manual token-a-token do `look_ahead_bart`
    original -- aqui é uma única passada em vez de um loop com
    `forward_decoder` chamado repetidamente.
    """
    if continuation_ids is None or continuation_ids.numel() == 0:
        return 0.0

    full_decoder_input = torch.cat([decoder_prefix_ids, continuation_ids], dim=-1)
    out = model(
        input_ids=encoder_input_ids,
        decoder_input_ids=full_decoder_input[:, :-1],
    )
    # logits[:, i, :] prevê o token em full_decoder_input[:, i+1]
    start = decoder_prefix_ids.shape[1] - 1
    logits = out.logits[:, start:, :]
    log_probs = F.log_softmax(logits.float(), dim=-1)
    target = continuation_ids
    token_log_probs = log_probs.gather(-1, target.unsqueeze(-1)).squeeze(-1)
    return token_log_probs.sum(dim=-1).squeeze().item()


@torch.no_grad()
def generate_candidates(
    model,
    tokenizer,
    sentence: str,
    prefix: str,
    suffix: str,
    beam_size: int = 10,
    max_aheads: int = 5,
    num_return_sequences: Optional[int] = None,
) -> List[Candidate]:
    """
    Gera candidatos de substituição lexical na posição entre `prefix` e
    `suffix`, dentro de `sentence`.

    Args:
        sentence: frase completa original (vai para o encoder).
        prefix: texto antes da palavra-alvo (força o início do decoder).
        suffix: texto depois da palavra-alvo (usado para rerankear).
        beam_size: largura do beam search.
        max_aheads: quantos tokens livres gerar após o prefixo (a "janela").
        num_return_sequences: quantas hipóteses de beam manter (default=beam_size).
    """
    # device = next(model.parameters()).device
    num_return_sequences = num_return_sequences or beam_size
    print("antes da tokenização")
    encoder_input_ids = tokenizer(sentence, return_tensors="pt").input_ids.to(device)

    prefix_ids = tokenizer(prefix, add_special_tokens=False, return_tensors="pt").input_ids.to(device) \
        if prefix.strip() else torch.empty((1, 0), dtype=torch.long, device=device)

    suffix_ids = tokenizer(" " + suffix.strip(), add_special_tokens=False, return_tensors="pt").input_ids.to(device) \
        if suffix.strip() else None
    print("pós tokenização")
    decoder_start = torch.tensor([[model.config.decoder_start_token_id]], device=device)
    forced_decoder_prefix = torch.cat([decoder_start, prefix_ids], dim=-1)
    prefix_len = forced_decoder_prefix.shape[1]  # inclui o decoder_start token
    print("antes da geração")
    # --- Fase 1+2+3 do original: prefixo forçado + janela livre via beam search ---
    gen_out = model.generate(
        input_ids=encoder_input_ids,
        decoder_input_ids=forced_decoder_prefix,
        max_new_tokens=max_aheads,
        min_new_tokens=1,
        num_beams=beam_size,
        num_return_sequences=min(num_return_sequences, beam_size),
        length_penalty=0.0,        # não normalizamos aqui, fazemos nosso próprio scoring
        early_stopping=False,
        output_scores=True,
        return_dict_in_generate=True,
    )
    print("pós geracao")
    sequences = gen_out.sequences  # (n_seq, prefix_len + n_generated)

    # transition_scores[i, t] = log-prob do token gerado na posição t (dentro
    # da parte gerada) para a sequência i -- já resolvido corretamente através
    # do rastreamento de beams (troca o `combined_predicted_scores` manual do
    # código original por uma chamada de API documentada).
    print("compute trnasitions")
    transition_scores = model.compute_transition_scores(
        sequences, gen_out.scores, gen_out.beam_indices, normalize_logits=True
    )  # (n_seq, n_generated), com -inf em posições de padding se sequências tiverem tamanhos diferentes

    n_generated = transition_scores.shape[1]

    candidates: List[Candidate] = []
    seen = set()
    print("for maluco")
    for seq_idx in range(sequences.shape[0]):
        seq = sequences[seq_idx]
        generated_part = seq[prefix_len:]
        cum_log_prob = 0.0

        for cut in range(1, n_generated + 1):
            token_at_cut = generated_part[cut - 1].item()
            if token_at_cut in (tokenizer.eos_token_id, tokenizer.pad_token_id):
                break  # sequência terminou antes desse corte -- nada mais a extrair

            step_score = transition_scores[seq_idx, cut - 1].item()
            if step_score == float("-inf"):
                break
            cum_log_prob += step_score

            # fronteira de palavra: só aceita este corte se o PRÓXIMO token
            # (se existir) começa nova palavra, OU se é o fim da janela livre.
            is_last_in_window = cut == n_generated
            next_token_starts_new_word = (
                is_last_in_window
                or cut >= generated_part.shape[0]
                or _starts_new_word(tokenizer, generated_part[cut].item())
            )
            if not next_token_starts_new_word:
                continue

            candidate_ids = generated_part[:cut].unsqueeze(0)
            word = tokenizer.decode(candidate_ids[0], skip_special_tokens=True).strip()
            if not word or word in seen:
                continue

            decoder_prefix_plus_candidate = torch.cat(
                [forced_decoder_prefix, candidate_ids], dim=-1
            )
            suffix_score = _score_forced_continuation(
                model, encoder_input_ids, decoder_prefix_plus_candidate, suffix_ids
            )

            candidates.append(
                Candidate(
                    word=word,
                    gen_score=cum_log_prob,
                    suffix_score=suffix_score,
                    n_tokens=cut,
                )
            )
            seen.add(word)

    candidates.sort(key=lambda c: c.total_score, reverse=True)
    return candidates


def lexical_substitute(
    model,
    tokenizer,
    sentence_words: List[str],
    target_index: int,
    beam_size: int = 10,
    max_aheads: int = 5,
    max_suffix_words: Optional[int] = None,
) -> List[Candidate]:
    """
    Wrapper de alto nível equivalente a `lexicalSubstitute(...)` do script
    original, mas assumindo dataset já higienizado (tokenização limpa).
    """
    prefix = " ".join(sentence_words[:target_index])
    suffix_words = sentence_words[target_index + 1:]
    if max_suffix_words is not None:
        suffix_words = suffix_words[:max_suffix_words]
    suffix = " ".join(suffix_words)
    sentence = " ".join(sentence_words)
    print(f"texto passado para o modelo: {sentence}")
    target_word = sentence_words[target_index]
    candidates = generate_candidates(
        model, tokenizer, sentence, prefix, suffix,
        beam_size=beam_size, max_aheads=max_aheads,
    )
    print("pós generate candidates")
    # remove a própria palavra-alvo (equivalente ao filtro `not_candi` do original)
    return [c for c in candidates if c.word.lower() != target_word.lower()]
