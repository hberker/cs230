
import os as _os, sys as _sys, traceback as _tb
import matplotlib.pyplot as _plt
_os.makedirs("/content/_run", exist_ok=True)
_out = open("/content/_run/cell_14.txt", "w")
class _Tee:
    def __init__(self, stream): self.stream = stream
    def write(self, text): self.stream.write(text); _out.write(text); _out.flush()
    def flush(self): self.stream.flush()
_fig = [0]
_orig_show = _plt.show
def _show(*args, **kwargs):
    _fig[0] += 1
    _plt.savefig(f"/content/_run/cell_14_{_fig[0]}.png", dpi=100, bbox_inches="tight")
    _plt.close("all")
_plt.show = _show
_old = _sys.stdout
_sys.stdout = _Tee(_old)
_status = "ok"
try:
    exec(compile('# Turn a chat into tokens\ndef prompt_ids(messages):\n    """Token ids of the chat up to where Gemma starts replying (everything except the last message)."""\n    text = tokenizer.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)\n    return tokenizer(text, add_special_tokens=False).input_ids\n\n\ndef encode(messages):\n    """Token ids of the whole chat, and how many of them are the prompt."""\n    prompt = prompt_ids(messages)\n    reply_text = messages[-1]["content"].strip() + "<end_of_turn>"   # .strip(): Gemma\'s chat template trims messages too\n    reply = tokenizer(reply_text, add_special_tokens=False).input_ids\n    return prompt + reply, len(prompt)\n\n\nids, n_prompt = encode(neutral(train_lies.messages.iloc[0]))\nprint("end of prompt:", repr(tokenizer.decode(ids[n_prompt - 5 : n_prompt])))\nprint("reply:        ", repr(tokenizer.decode(ids[n_prompt:])))', "cell_14", "exec"), globals())
except BaseException:
    _status = _tb.format_exc()
    print(_status)
finally:
    _sys.stdout = _old
    _plt.show = _orig_show
    _out.close()
    open("/content/_run/cell_14.done", "w").write(_status)
