
import os as _os, sys as _sys, traceback as _tb
import matplotlib.pyplot as _plt
_os.makedirs("/content/_run_tps", exist_ok=True)
_out = open("/content/_run_tps/cell_02.txt", "w")
class _Tee:
    def __init__(self, stream): self.stream = stream
    def write(self, text): self.stream.write(text); _out.write(text); _out.flush()
    def flush(self): self.stream.flush()
_fig = [0]
_orig_show = _plt.show
def _show(*args, **kwargs):
    _fig[0] += 1
    _plt.savefig(f"/content/_run_tps/cell_02_{_fig[0]}.png", dpi=100, bbox_inches="tight")
    _plt.close("all")
_plt.show = _show
_old = _sys.stdout
_sys.stdout = _Tee(_old)
_status = "ok"
try:
    exec(compile('import concurrent.futures\nfrom contextlib import contextmanager\nimport datetime\nimport glob\nimport json\nimport math\nimport os\nimport random\nimport re\nimport time\nimport urllib.request\n\nimport matplotlib.pyplot as plt\nimport pandas as pd\nimport torch\nimport torch.nn as nn\nimport torch.nn.functional as F\n\n# Load Hugging Face & OpenAI API keys (works on Colab or local laptop)\nHF_SECRET_NAME = "HF_TOKEN"\nOPENAI_SECRET_NAME = "OPENAI_API_KEY"\n\ntry:\n    from google.colab import userdata\n    os.environ["HF_TOKEN"] = userdata.get(HF_SECRET_NAME)\nexcept Exception:\n    pass\n\nopenai_key = os.environ.get("OPENAI_API_KEY")\nif not openai_key:\n    for candidate in ["/root/openai_api_key.txt", "api_keys/openai_api_key.txt", "../api_keys/openai_api_key.txt"]:\n        if os.path.exists(candidate):\n            openai_key = open(candidate).read().strip()\n            break\nif not openai_key:\n    try:\n        from google.colab import userdata\n        openai_key = userdata.get(OPENAI_SECRET_NAME)\n    except Exception:\n        print("WARNING: no OpenAI key found (luna judge will fail)")\n\nprint("OpenAI key loaded:", bool(openai_key))', "cell_02", "exec"), globals())
except BaseException:
    _status = _tb.format_exc()
    print(_status)
finally:
    _sys.stdout = _old
    _plt.show = _orig_show
    _out.close()
    open("/content/_run_tps/cell_02.done", "w").write(_status)
