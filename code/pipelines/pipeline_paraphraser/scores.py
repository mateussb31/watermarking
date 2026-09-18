# # import torch
# from bart_score import BARTScorer
#
# # device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
# device = 'cuda'
# bart_scorer = BARTScorer(device= device, checkpoint='facebook/bart-large-cnn')
# bart_scorer.load(path='~/Downloads/bart_score.pth')
#
# bart_scorer.score(['This is interesting.'], ['This is fun.'], batch_size=4)
