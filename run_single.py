import os, sys

ROOT = os.path.dirname(os.path.abspath(__file__))
# 先加 root，讓 utils3d / 其他頂層 package 可被 import
sys.path.insert(0, ROOT)
# 再加 notebook，讓 inference.py 可被 import
sys.path.insert(0, os.path.join(ROOT, "notebook"))

from inference import Inference, load_image, load_single_mask

config_path = os.path.join(ROOT, "checkpoints/hf/pipeline.yaml")
inference = Inference(config_path, compile=False)

image = load_image(os.path.join(ROOT, "notebook/images/shutterstock_stylish_kidsroom_1640806567/image.png"))
mask  = load_single_mask(os.path.join(ROOT, "notebook/images/shutterstock_stylish_kidsroom_1640806567"), index=14)

output = inference(image, mask, seed=42)
output["gs"].save_ply(os.path.join(ROOT, "splat.ply"))
print("saved: splat.ply")
