"""A chat-format prompt must tokenise to what the model's own template gives: one start token, not two."""
from truth_common import SESSION, ids, load


def test_a_chat_prompt_has_one_start_token():
    load()
    from tokenizers import processors
    from intr_wrkbnch.core.gen import format_prompt
    tok = SESSION.tok                                    # made to behave like Llama 3 / Gemma
    bos = "<|endoftext|>"
    old = tok.chat_template, tok.bos_token, tok.backend_tokenizer.post_processor
    try:
        tok.bos_token = bos
        tok.backend_tokenizer.post_processor = processors.TemplateProcessing(
            single=f"{bos} $A", special_tokens=[(bos, tok.bos_token_id)])
        tok.chat_template = "{{ bos_token }}{% for m in messages %}user: {{ m['content'] }}\n{% endfor %}assistant:"
        want = tok.apply_chat_template([{"role": "user", "content": "Hi"}], add_generation_prompt=True, tokenize=True,
                                       return_dict=False)
        assert want.count(tok.bos_token_id) == 1
        assert SESSION.encode(format_prompt("Hi", True))["input_ids"][0].tolist() == want
        assert SESSION.ids(format_prompt("Hi", True)) == want
        assert SESSION.ids("Hi")[0] == tok.bos_token_id          # plain text keeps the tokenizer's own start token
    finally:
        tok.chat_template, tok.bos_token, tok.backend_tokenizer.post_processor = old
