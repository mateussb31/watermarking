from enum import Enum

class Pipeline(Enum):
  LexSubCon = "lsc"
  Original = "orig"
  Paraphraser = "pr"

class Encoder(Enum):
  CROSS = "cr"
  BINARY = "bi"
