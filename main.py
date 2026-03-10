# from fastapi import FastAPI, UploadFile, File, Query
# from fastapi.responses import FileResponse
# import cv2
# import numpy as np
# import os
# import uuid

# from basicsr.archs.rrdbnet_arch import RRDBNet
# from realesrgan.archs.srvgg_arch import SRVGGNetCompact
# from realesrgan import RealESRGANer

# app = FastAPI(title="Image Enhancement API")

# # Create folders
# os.makedirs("uploads", exist_ok=True)
# os.makedirs("results", exist_ok=True)

# # -----------------------------
# # Model configuration
# # -----------------------------
# MODEL_CONFIG = {
#     "RealESRGAN_x4plus": {"arch": RRDBNet, "args": {"num_in_ch":3,"num_out_ch":3,"num_feat":64,"num_block":23,"num_grow_ch":32,"scale":4}, "scale":4, "pth":"weights/RealESRGAN_x4plus.pth"},
#     "RealESRNet_x4plus": {"arch": RRDBNet, "args": {"num_in_ch":3,"num_out_ch":3,"num_feat":64,"num_block":23,"num_grow_ch":32,"scale":4}, "scale":4, "pth":"weights/RealESRNet_x4plus.pth"},
#     "RealESRGAN_x4plus_anime_6B": {"arch": RRDBNet, "args": {"num_in_ch":3,"num_out_ch":3,"num_feat":64,"num_block":6,"num_grow_ch":32,"scale":4}, "scale":4, "pth":"weights/RealESRGAN_x4plus_anime_6B.pth"},
#     "RealESRGAN_x2plus": {"arch": RRDBNet, "args": {"num_in_ch":3,"num_out_ch":3,"num_feat":64,"num_block":23,"num_grow_ch":32,"scale":2}, "scale":2, "pth":"weights/RealESRGAN_x2plus.pth"},
#     "realesr-general-x4v3": {"arch": SRVGGNetCompact, "args": {"num_in_ch":3,"num_out_ch":3,"num_feat":64,"num_conv":32,"upscale":4,"act_type":"prelu"}, "scale":4, "pth":"weights/realesr-general-x4v3.pth"}
# }

# # -----------------------------
# # Load all models once
# # -----------------------------
# def load_upsampler(config):
#     model = config["arch"](**config["args"])
#     upsampler = RealESRGANer(
#         scale=config["scale"],
#         model_path=config["pth"],
#         model=model,
#         tile=0,
#         tile_pad=10,
#         pre_pad=0,
#         half=False  # use True if your GPU supports fp16
#     )
#     return upsampler

# # Preload models
# MODELS = {name: load_upsampler(cfg) for name, cfg in MODEL_CONFIG.items()}

# # -----------------------------
# # API Endpoint
# # -----------------------------
# @app.post("/enhance")
# async def enhance_image(
#     file: UploadFile = File(...),
#     model: str = Query("RealESRGAN_x4plus")
# ):
#     if model not in MODELS:
#         return {"error": "Invalid model name. Choose one of: " + ", ".join(MODELS.keys())}

#     # Read uploaded image
#     contents = await file.read()
#     npimg = np.frombuffer(contents, np.uint8)
#     img = cv2.imdecode(npimg, cv2.IMREAD_COLOR)
#     if img is None:
#         return {"error": "Cannot read image. Make sure it's a valid image file."}

#     # Enhance image
#     upsampler = MODELS[model]
#     try:
#         output, _ = upsampler.enhance(img, outscale=MODEL_CONFIG[model]["scale"])
#     except RuntimeError as e:
#         return {"error": f"Enhancement failed: {e}. Try reducing tile size if GPU memory is low."}

#     # Save result
#     filename = f"{uuid.uuid4()}.png"
#     output_path = os.path.join("results", filename)
#     cv2.imwrite(output_path, output)

#     # Return enhanced image
#     return FileResponse(output_path)

from fastapi import FastAPI, UploadFile, File, Query
from fastapi.responses import FileResponse
import cv2
import numpy as np
import os
import uuid
from typing import Literal

from basicsr.archs.rrdbnet_arch import RRDBNet
from realesrgan.archs.srvgg_arch import SRVGGNetCompact
from realesrgan import RealESRGANer

app = FastAPI(title="Image Enhancement API")

os.makedirs("uploads", exist_ok=True)
os.makedirs("results", exist_ok=True)

# -----------------------------
# Function to load a specific model dynamically
# -----------------------------
def load_model(model_name: str):
    if model_name == "RealESRGAN_x4plus":
        model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4)
        scale = 4
        model_path = "weights/RealESRGAN_x4plus.pth"
    elif model_name == "RealESRNet_x4plus":
        model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4)
        scale = 4
        model_path = "weights/RealESRNet_x4plus.pth"
    elif model_name == "RealESRGAN_x4plus_anime_6B":
        model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=6, num_grow_ch=32, scale=4)
        scale = 4
        model_path = "weights/RealESRGAN_x4plus_anime_6B.pth"
    elif model_name == "RealESRGAN_x2plus":
        model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=2)
        scale = 2
        model_path = "weights/RealESRGAN_x2plus.pth"
    elif model_name == "realesr-general-x4v3":
        model = SRVGGNetCompact(num_in_ch=3, num_out_ch=3, num_feat=64, num_conv=32, upscale=4, act_type="prelu")
        scale = 4
        model_path = "weights/realesr-general-x4v3.pth"
    else:
        raise ValueError("Unsupported model")

    upsampler = RealESRGANer(
        scale=scale,
        model_path=model_path,
        model=model,
        tile=0,
        tile_pad=10,
        pre_pad=0,
        half=False
    )

    return upsampler, scale


# -----------------------------
# API Endpoint
# -----------------------------
@app.post("/enhance")
async def enhance_image(
    file: UploadFile = File(...),
    model: Literal[
        "RealESRGAN_x4plus",
        "RealESRNet_x4plus",
        "RealESRGAN_x4plus_anime_6B",
        "RealESRGAN_x2plus",
        "realesr-general-x4v3"
    ] = Query("RealESRGAN_x4plus", description="Select model for enhancement")
):
    # Read uploaded image
    contents = await file.read()
    npimg = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(npimg, cv2.IMREAD_COLOR)

    # Load the selected model dynamically
    upsampler, scale = load_model(model)

    # Enhance image
    output, _ = upsampler.enhance(img, outscale=scale)

    # Save output
    filename = f"{uuid.uuid4()}.png"
    output_path = os.path.join("results", filename)
    cv2.imwrite(output_path, output)

    # Return the enhanced image
    return FileResponse(output_path)