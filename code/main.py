from itertools import batched
import sys
import linecache
from datasets import load_dataset
import time
import torch
from common import Logger, sentenceClipper, POSFilter, RandomBinary, Pipeline, Encoder
from common.models import tokenizer_mini, mean_pooling, model_analyzer
from pipelines.pipeline_orig import generateCandidates
from pipelines.pipeline_lexsubcon import LexSubPipeline
from pipelines.pipeline_paraphraser import generateCandidatesParaphrase
import traceback
import torch.nn.functional as F
from dataclasses import dataclass 

THRESHOLD_LSC = 1.26
TOP_K = 20


def watermark_loop(text_list, pipeline, logger):
    x=[]
    y=[]
    s=[]
    index_amostras = -1
    qtd_amostras= len(text_list["text"])
    start = time.time()
    time_iter = time.time()
    if pipeline == Pipeline.LexSubCon:
        encoder_type = Encoder(sys.argv[2]) if (sys.argv[2]) else Encoder("bi")
        LSC = LexSubPipeline(encoder_type, THRESHOLD_LSC, TOP_K) 

    print(f"\033[95mIniciando marcação de {qtd_amostras} exemplares\033[0m")
    for text in text_list['text']:
        index_amostras+=1
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"\033[34mAmostras processadas: {index_amostras} / {qtd_amostras} | tempo total (segundos): {(time.time() - start):.2f} | tempo isolado (segundos): {(time.time() - time_iter):.2f} | Device: {device}\033[0m")

        logger.log(f" | INFO - Amostras processadas: {index_amostras} / {qtd_amostras} | tempo total (segundos): {(time.time() - start):.2f} | tempo isolado (segundos): {(time.time() - time_iter):.2f}",)
        time_iter = time.time()
        #if(index_amostras not in [3,5,6]):
        #continue
        text = sentenceClipper(text)
        qtd_trocas = 0
        similaridade = 0
        contador_erros = 0
        words =  text.split(" ")
        tam_amostra = len(words)
        modified_text = []

        # I- itera por cada palavra do texto
        for index, PC in enumerate(zip(words, words[1:])):

            if contador_erros >= 5:
                print("5+ erros nessa amostra, sera desconsiderada")
                break
            previousWord = PC[0]
            currentWord = PC[1]
            best_candidate = None
            # if currentWord != 'tactile' and currentWord != 'choice':
            #      continue
            # II- Calcula o binC!rio para a palavra atual
            # BinaryArr.append(RandomBinary(currentWord,previousWord))
            try:

                if(POSFilter(currentWord) and RandomBinary(currentWord, previousWord) == 0):
                    if pipeline == Pipeline.Original:
                        candidates = generateCandidates(text,index+1)
                    elif pipeline == Pipeline.LexSubCon:            
                        candidates = LSC.rank(text, index+1)
                    else:
                        candidates = generateCandidatesParaphrase(text,index+1)
                    if candidates: 
                        for c in candidates:
                            c_word =  c[0]
                            if RandomBinary(c_word, previousWord) == 1:
                                best_candidate = c    # string do candidato
                                break
                        if best_candidate:
                            print(best_candidate)
                            modified_text.append(best_candidate[0])
                            qtd_trocas+=1
                            logger.log(f" | TROCA - {currentWord} =====> {best_candidate[0]} - {best_candidate[1]['final_score']}")
                        else:
                            logger.log(f" | MANTEVE - Sem candidato para {currentWord}")
                            modified_text.append(currentWord)
                    else:
                        logger.log(f" | MANTEVE - Sem candidato para {currentWord}")
                        logger.log("INFO - Não foi possível achar candidato que passou no limiar")
                        modified_text.append(currentWord)
                    #print(f"\033[92mSinC4nimos processados!\nTop 3 candidatos para {currentWord}:\033[0m")
                    #print(candidates)
                    #for c in candidates[:3]:
                    #print(f"\033[92m- {c['candidato']} (S_sent: {c['sent']}, S_word: {c['word']})\033[0m")
                    #print(f"\033[92m{candidates[0]["candidato"]}\033[0m",end=" ")
                    #elif(not POSFilter(currentWord) and RandomBinary(currentWord,previousWord) == 0):
                    #rint(f"\033[95m{currentWord}\033[0m", end = " ")
                    #modified_text.append(currentWord)
                else:
                    #print(currentWord, end = " ")
                    modified_text.append(currentWord)
            except Exception as e:
                contador_erros+=1
                tb = traceback.extract_tb(sys.exc_info()[2])
                frame = tb[-1]
                print(f"Erro {contador_erros}/5 na amostra {index_amostras}: {e} - {frame.lineno}")
                print(f"Linha do erro:{linecache.getline(frame.filename,frame.lineno).strip()}") 
                logger.log(f" | ERRO - Erro {contador_erros}/5 na amostra {index_amostras} ({currentWord}): {e} - {frame.lineno}")
        result_text = " ".join(modified_text)
        sentences = [text, result_text]
        encoded_input = tokenizer_mini(sentences, max_length =500,  padding=True, truncation=True, return_tensors='pt')
        encoded_input = { k: v.to(device) for k,v in encoded_input.items()}
        # Compute token embeddings
        with torch.no_grad():
            model_output = model_analyzer(**encoded_input)

        # Perform pooling
        sentence_embeddings = mean_pooling(model_output, encoded_input['attention_mask'])

        # Normalize embeddings
        sentence_embeddings = F.normalize(sentence_embeddings, p=2, dim=1)

        similaridade = F.cosine_similarity(sentence_embeddings[0].unsqueeze(0), sentence_embeddings[1].unsqueeze(0)).item()
        print(f"\033[92mSimilaridade amostra {index_amostras}: {similaridade}\033[0m")
        b1_prev = b1_post = 0
        for p,c in zip(words, words[1:]):
            if RandomBinary(c, p) == 1:
                b1_prev+=1
        for p,c in zip(modified_text, modified_text[1:]):
            if RandomBinary(c, p) == 1:
                b1_post+=1

        break
        logger.salvar_dados(tam_amostra,similaridade ,qtd_trocas,b1_prev,b1_post, contador_erros, (time.time() - time_iter), text, result_text)

        x.append(tam_amostra)
        y.append(similaridade)
        s.append(qtd_trocas)

    return {"x": x, "y":y, "s":s}

if __name__ == "__main__":
    
    dataset = load_dataset("andythetechnerd03/AI-human-text", split = "train")
    subset = dataset.shuffle(seed=10).select(range(2000))

    pipeline_target = Pipeline(sys.argv[1] if len(sys.argv) > 1 else "orig")     
    print(f"Pipeline utilizada: {pipeline_target}")
    
    logger = Logger(log_name = pipeline_target, csv_name = pipeline_target)
    result = subset.map(
        watermark_loop, 
        batched=True,
        fn_kwargs = {"pipeline": pipeline_target, "logger": logger}
    )



