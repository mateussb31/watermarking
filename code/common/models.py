from pyexpat import model

import torch
from .bart_score import BARTScorer
from transformers import (
    BertForMaskedLM, 
    BertForSequenceClassification,
    BertTokenizer,
    AutoModel, 
    AutoTokenizer,
    AutoModelForSequenceClassification,
    BartForConditionalGeneration,
)
from torch.nn.functional import cosine_similarity
from transformers import pipeline
from sentence_transformers import (
        SentenceTransformer,
        CrossEncoder,
        util
)
from staticvectors import StaticVectors
from .enums import Encoder
device = torch.device(
	    "cuda" if torch.cuda.is_available() else "cpu"
	)


tokenizer_bert = BertTokenizer.from_pretrained('bert-base-uncased')
model_bert = BertForMaskedLM.from_pretrained('bert-base-uncased', output_hidden_states = True, output_attentions = True)
model_bert.to(device)

tokenizer_roberta = AutoTokenizer.from_pretrained('sentence-transformers/all-distilroberta-v1')
model_roberta = AutoModel.from_pretrained('sentence-transformers/all-distilroberta-v1')
model_roberta.to(device)

pos_tagger = pipeline(
    "token-classification",
    model="QCRI/bert-base-multilingual-cased-pos-english",
    aggregation_strategy="simple"
)

tokenizer_mini = AutoTokenizer.from_pretrained('sentence-transformers/all-MiniLM-L6-v2')
model_analyzer = AutoModel.from_pretrained('sentence-transformers/all-MiniLM-L6-v2')
model_analyzer.to(device)

def mean_pooling(model_output, attention_mask):
    token_embeddings = model_output[0] #First element of model_output contains all token embeddings
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)

glove = StaticVectors("neuml/glove-6B")


def load_models(encoder_type):
		
	tokenizer_bert = BertTokenizer.from_pretrained('bert-base-uncased')
	model_bert = BertForMaskedLM.from_pretrained('bert-base-uncased', output_hidden_states = True, output_attentions = True)
	model_bert.to(device)
	
	cross_encoder_roberta = CrossEncoder('cross-encoder/stsb-distilroberta-base')
	cross_encoder_roberta.to(device)
	bi_encoder_roberta = SentenceTransformer('sentence-transformers/stsb-distilroberta-base-v2')
	bi_encoder_roberta.to(device)
	final_encoder = bi_encoder_roberta if encoder_type == Encoder.BINARY else cross_encoder_roberta 
	checkpoint = "./pipelines/pipeline_lexsubcon/checkpoint"
	model_classification =  BertForSequenceClassification.from_pretrained(checkpoint)
	tokenizer_gloss =  BertTokenizer.from_pretrained(checkpoint)
	model_classification.to(device)

	
	return (tokenizer_bert, model_bert, final_encoder, model_classification, tokenizer_gloss, device)

model_bart = BartForConditionalGeneration.from_pretrained("facebook/bart-large").eval()
tokenizer_bart = AutoTokenizer.from_pretrained("facebook/bart-large")
model_bart.to(device)
model_bleu = AutoModelForSequenceClassification.from_pretrained("Elron/bleurt-large-512").eval()
tokenizer_bleu = AutoTokenizer.from_pretrained("Elron/bleurt-large-512")
model_bleu.to(device)
bart_scorer = BARTScorer(device= device, checkpoint='facebook/bart-large-cnn')
