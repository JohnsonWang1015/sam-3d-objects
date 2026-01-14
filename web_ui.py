import os
import uuid
import subprocess
from pathlib import Path

import gradio as gr
import numpy as np
from PIL import Image
import cv2
import datetime

# 專案目前推論是透過 notebook/inference.py 的 Inference wrapper
from inference import Inference, load_image, load_single_mask

# ====== Inference Config ======
# 你必須提供一個 config_file 給 Inference(config_file=...)
# 這裡先自動搜尋常見位置；若你有確定路徑，直接改 CONFIG_FILE = "xxx"
def _guess_config_file():
    cands = []
    for pat in [
        "configs/*.yml", "configs/*.yaml",
        "config/*.yml", "config/*.yaml",
        "**/*infer*.yml", "**/*infer*.yaml",
        "**/*inference*.yml", "**/*inference*.yaml",
        "**/*pointmap*.yml", "**/*pointmap*.yaml",
        "checkpoints/hf/*.yml", "checkpoints/hf/*.yaml",
        "**/pipeline.yml", "**/pipeline.yaml",
    ]:
        cands += list(Path(".").glob(pat))
    # 依路徑長度與關鍵字粗略排序，優先挑最像 inference/pointmap 的
    def score(x: Path):
        name = str(x).lower()
        sc = 0
        for k, w in [("pointmap", 50), ("inference", 40), ("infer", 30), ("pipeline", 10), ("tdfy", 5)]:
            if k in name: sc += w
        sc -= len(str(x)) * 0.01
        return sc
    cands = sorted(set(cands), key=score, reverse=True)
    return str(cands[0]) if cands else None

CONFIG_FILE = os.environ.get("SAM3D_CONFIG_FILE") or _guess_config_file()
if not CONFIG_FILE:
    raise RuntimeError(
        "找不到 Inference 的 config 檔。請先用 `find . -name \"*.y*ml\"` 找到後，"
        "設定環境變數 SAM3D_CONFIG_FILE=/path/to/config.yaml 再啟動 web_ui.py"
    )

print("[web_ui] Using CONFIG_FILE =", CONFIG_FILE)

# 全域初始化（避免每次點擊都重載權重）
_GLOBAL_INFERENCE = Inference(CONFIG_FILE)

WORKDIR = Path("web_runs")
WORKDIR.mkdir(exist_ok=True)

def _save_upload(img_pil, mask_pil=None):
    """
    將輸入影像與 mask 存到固定結構：
      web_runs/<run_id>/input.png
      web_runs/<run_id>/masks/0.png
    並回傳 (run_dir, img_path, mask_dir, mask_file)

    注意：load_single_mask() 需要的是「資料夾」，它會自己去讀 masks/0.png
    """
    from pathlib import Path
    import numpy as np
    from PIL import Image
    import os

    base = Path("web_runs")
    base.mkdir(parents=True, exist_ok=True)
    run_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8]
    run_dir = base / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    img_path = run_dir / "input.png"
    img_pil.save(img_path)

    mask_dir = run_dir / "masks"
    mask_dir.mkdir(parents=True, exist_ok=True)
    mask_file = mask_dir / "0.png"

    if mask_pil is not None:
        # 直接用使用者上傳的 mask（確保是單通道 0/255）
        m = np.array(mask_pil.convert("L"))
        m = (m > 0).astype(np.uint8) * 255
        Image.fromarray(m).save(mask_file)
        return run_dir, img_path, mask_dir, mask_file

    # ---- 沒有 mask：嘗試 grabCut 自動前景 ----
    img = np.array(img_pil.convert("RGB"))
    h, w = img.shape[:2]

    try:
        import cv2
        # grabCut 初始化
        mask = np.zeros((h, w), np.uint8)
        bgModel = np.zeros((1, 65), np.float64)
        fgModel = np.zeros((1, 65), np.float64)

        # 用中央大矩形當初始前景框
        x1 = int(w * 0.10); y1 = int(h * 0.10)
        x2 = int(w * 0.90); y2 = int(h * 0.90)
        rect = (x1, y1, x2 - x1, y2 - y1)

        cv2.grabCut(img, mask, rect, bgModel, fgModel, 5, cv2.GC_INIT_WITH_RECT)
        # 取前景：GC_FGD(1) / GC_PR_FGD(3)
        m = np.where((mask == 1) | (mask == 3), 255, 0).astype("uint8")
    except Exception:
        # 沒有 cv2 或 grabCut 失敗：退化成中央矩形 mask（至少不會 crash）
        m = np.zeros((h, w), dtype=np.uint8)
        x1 = int(w * 0.10); y1 = int(h * 0.10)
        x2 = int(w * 0.90); y2 = int(h * 0.90)
        m[y1:y2, x1:x2] = 255

    Image.fromarray(m).save(mask_file)
    return run_dir, img_path, mask_dir, mask_file

# 掃描 output['mesh'] / output['gaussian'] 內部結構
def deep_keys(obj, prefix="", max_depth=3, depth=0):
    if depth > max_depth:
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            print(prefix + str(k), type(v))
            deep_keys(v, prefix + str(k) + ".", max_depth, depth + 1)
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj[:5]):
            print(prefix + f"[{i}]", type(v))
            deep_keys(v, prefix + f"[{i}].", max_depth, depth + 1)

def run_3d(img_pil, mask_pil, seed=42):
    import time, traceback
    from pathlib import Path
    from PIL import Image

    run_dir, img_path, mask_dir, mask_file = _save_upload(img_pil, mask_pil)

    img_path  = Path(img_path).resolve()
    mask_dir  = Path(mask_dir).resolve()
    mask_file = Path(mask_file).resolve()
    run_dir   = Path(run_dir).resolve()

    t0 = time.time()
    try:
        image = load_image(str(img_path))
        mask  = load_single_mask(str(mask_dir))

        # 推論（回傳 dict）
        output = _GLOBAL_INFERENCE(
            image, mask, 
            seed=int(seed),
        )

        print("=== mesh deep scan ===")
        deep_keys(output.get("mesh"), "mesh.", max_depth=4)

        summary = []
        for k, v in output.items():
            if isinstance(v, (str, int, float, bool, type(None))):
                summary.append(f"{k}: {v}")
            else:
                summary.append(f"{k}: {type(v)}")
        print("\n".join(summary))

        # 1) 存 Gaussian splat
        out_ply = run_dir / "splat.ply"
        output["gs"].save_ply(str(out_ply))  # :contentReference[oaicite:1]{index=1}

        # 2) 存 Mesh GLB
        out_glb = run_dir / "mesh.glb"
        glb_mesh = output["glb"]  # trimesh.Trimesh

        # trimesh 直接 export 到 .glb
        glb_mesh.export(str(out_glb))

        # 鐵證：列出 run_dir 檔案
        files = "\n".join(sorted([p.name for p in run_dir.glob("*")]))

        mask_preview = Image.open(mask_file)
        return mask_preview, str(out_ply), str(out_glb), f"完成：{run_dir}\nPLY：{out_ply.name}\nGLB：{out_glb.name}\n---\nrun_dir 檔案：\n{files}"
    except Exception:
        mask_preview = Image.open(mask_file)
        return mask_preview, None, None, "推論失敗：\n" + traceback.format_exc()

# ====== UI ======
with gr.Blocks(title="SAM-3D-Objects Web UI") as demo:
    gr.Markdown("## SAM-3D-Objects：2D → 3D（Headless Server 版）\n上傳圖片（可選 mask），生成 3D `.ply` 供下載。")

    with gr.Row():
        img_in = gr.Image(type="pil", label="輸入影像（必填）")
        mask_in = gr.Image(type="pil", label="Mask（選填，白=前景；不填就用 GrabCut）")

    seed = gr.Number(value=42, precision=0, label="seed")

    btn = gr.Button("生成 3D")
    mask_out = gr.Image(type="pil", label="實際使用的 mask（預覽）")
    ply_out = gr.File(label="輸出 3D（PLY 下載）")
    glb_out = gr.File(label="輸出 3D（GLB 下載）")
    log = gr.Textbox(label="Log", lines=3)

    btn.click(run_3d, inputs=[img_in, mask_in, seed], outputs=[mask_out, ply_out, glb_out, log])

demo.queue().launch(server_name="0.0.0.0", server_port=7860)
