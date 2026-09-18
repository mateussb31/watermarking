
def position_handler(self, text, target_word_position):

    words = text.split(' ')

    char_pos = 0
    for i, w in enumerate(words):
        if i == target_word_position:
            target_word_start = char_pos
            target_word_end = char_pos + len(w)
            break
        char_pos += len(w) + 1

    inputs = self.tokenizer_bert(
        text,
        return_tensors="pt",
        return_offsets_mapping=True
    )

    target_word_tokens_position = [
        index
        for index, element in enumerate(inputs.offset_mapping[0].tolist())
        if element[0] >= target_word_start
        and element[1] <= target_word_end
    ]

    if not target_word_tokens_position:
        raise ValueError(
            f"Nenhum token encontrado para palavra '{words[target_word_position]}'"
        )

    return inputs, target_word_tokens_position[0]
	
def swap_candidate(text,candidate, position):
    words = text.split(' ')
    words[position] = candidate
    return ' '.join(words)

def mark_target(text, position, return_target_word =False):
    words = text.split(' ')
    original_word = words[position]
    words[position] = '"' + words[position]+'"'
    if return_target_word:
        return  original_word,' '.join(words)
    return ' '.join(words)
