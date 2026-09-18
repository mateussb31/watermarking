import nltk
nltk.download('wordnet')
nltk.download('omw-1.4')  
from nltk.corpus import wordnet

def synonym_gen(word):
	synonyms = []
	for syn in wordnet.synsets(word):
		for lemma in syn.lemmas():
			synonyms.append(lemma.name())
    # TODO: colocar a injeção de ruído gausiano em caso de não serem encontrados sinônimos
	return(list(synonyms))    
