"""Turn the training checkpoint (ck2.pkl) into a .tbin model: python3 export.py"""
import pickle
from ev import md
from scripts.export_gguf import write_gguf
from scripts.tbin_io import convert_gguf_to_tbin_v11
from tbin.spec import Codec

step, params = pickle.load(open("ck2.pkl", "rb"))[:2]
meta = {k: v for k, v in md.items() if not k.startswith(("tbin.", "ci."))}
meta.update({"general.name": "Kaden Mini", "ci.vocab_size": 1536, "ci.variant": "upgraded",
             "ci.params": 9295392, "ci.steps": int(step)})
write_gguf("kaden.gguf", meta, params)
print(convert_gguf_to_tbin_v11("kaden.gguf", "kaden-mini-new.tbin", quant="q4_0", codec=Codec.ZLIB_BLOCK))
