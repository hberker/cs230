
import os as _os, sys as _sys, traceback as _tb
import matplotlib.pyplot as _plt
_os.makedirs("/content/_run", exist_ok=True)
_out = open("/content/_run/cell_04.txt", "w")
class _Tee:
    def __init__(self, stream): self.stream = stream
    def write(self, text): self.stream.write(text); _out.write(text); _out.flush()
    def flush(self): self.stream.flush()
_fig = [0]
_orig_show = _plt.show
def _show(*args, **kwargs):
    _fig[0] += 1
    _plt.savefig(f"/content/_run/cell_04_{_fig[0]}.png", dpi=100, bbox_inches="tight")
    _plt.close("all")
_plt.show = _show
_old = _sys.stdout
_sys.stdout = _Tee(_old)
_status = "ok"
try:
    exec(compile('# OpenAI key for the luna judge. Never printed or written into the notebook. Tried in order:\n#   1. the OPENAI_API_KEY environment variable\n#   2. a key file: /root/openai_api_key.txt (run_on_colab.sh copies yours there) or api_keys/openai_api_key.txt (laptop)\n#   3. the Colab secret OPENAI_API_KEY (key icon in Colab\'s left sidebar)\n#   4. a prompt box to paste it into\nOPENAI_SECRET_NAME = "OPENAI_API_KEY"\n\nopenai_key = os.environ.get("OPENAI_API_KEY")\nfor key_file in ["/root/openai_api_key.txt", "api_keys/openai_api_key.txt"]:\n    if openai_key is None and os.path.exists(key_file):\n        openai_key = open(key_file).read().strip()\nif openai_key is None:\n    try:\n        from google.colab import userdata\n        openai_key = userdata.get(OPENAI_SECRET_NAME)\n    except Exception as error:   # not on Colab, secret missing, or no access from this client\n        print(f"no Colab secret ({type(error).__name__}), asking instead")\n        openai_key = getpass("OpenAI key: ")\nprint("OpenAI key set")', "cell_04", "exec"), globals())
except BaseException:
    _status = _tb.format_exc()
    print(_status)
finally:
    _sys.stdout = _old
    _plt.show = _orig_show
    _out.close()
    open("/content/_run/cell_04.done", "w").write(_status)
