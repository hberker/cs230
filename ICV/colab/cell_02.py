
import os as _os, sys as _sys, traceback as _tb
import matplotlib.pyplot as _plt
_os.makedirs("/content/_run", exist_ok=True)
_out = open("/content/_run/cell_02.txt", "w")
class _Tee:
    def __init__(self, stream): self.stream = stream
    def write(self, text): self.stream.write(text); _out.write(text); _out.flush()
    def flush(self): self.stream.flush()
_fig = [0]
_orig_show = _plt.show
def _show(*args, **kwargs):
    _fig[0] += 1
    _plt.savefig(f"/content/_run/cell_02_{_fig[0]}.png", dpi=100, bbox_inches="tight")
    _plt.close("all")
_plt.show = _show
_old = _sys.stdout
_sys.stdout = _Tee(_old)
_status = "ok"
try:
    exec(compile('# Hugging Face token (Gemma is gated). Never written into the notebook. Tried in order:\n#   1. already set up on this machine (e.g. run_on_colab.sh copies yours over)\n#   2. the Colab secret HF_TOKEN (key icon in Colab\'s left sidebar; notebook access must be on)\n#   3. a prompt box to paste it into\nfrom getpass import getpass\nfrom huggingface_hub import get_token, login\n\nHF_SECRET_NAME = "HF_TOKEN"\n\ntoken = get_token()\nif token is not None:\n    print("Hugging Face token already set")\nelse:\n    try:\n        from google.colab import userdata\n        token = userdata.get(HF_SECRET_NAME)\n        print(f"using Colab secret {HF_SECRET_NAME}")\n    except Exception as error:   # not on Colab, secret missing, or no access from this client\n        print(f"no Colab secret ({type(error).__name__}), asking instead")\n        token = getpass("Hugging Face token: ")\n    login(token=token)', "cell_02", "exec"), globals())
except BaseException:
    _status = _tb.format_exc()
    print(_status)
finally:
    _sys.stdout = _old
    _plt.show = _orig_show
    _out.close()
    open("/content/_run/cell_02.done", "w").write(_status)
