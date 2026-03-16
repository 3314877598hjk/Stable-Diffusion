import os

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["NO_PROXY"] = "localhost, 127.0.0.1, ::1"
os.environ["no_proxy"] = "localhost, 127.0.0.1, ::1"
os.environ["HTTP_PROXY"] = "http://127.0.0.1:7890"
os.environ["HTTPS_PROXY"] = "http://127.0.0.1:7890"
import cv2
import torch
import numpy as np
import gradio as gr
from PIL import Image
from diffusers import StableDiffusionControlNetPipeline, ControlNetModel

# =====================================================
# 1️⃣ 模型初始化 (利用 diffusers 加载)
# =====================================================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32

print("[INFO] 正在加载 ControlNet 和基础模型，初次运行会自动下载权重...")

# 加载 Canny 边缘检测 ControlNet
controlnet = ControlNetModel.from_pretrained(
    "lllyasviel/control_v11p_sd15_canny",
    torch_dtype=DTYPE
)

# 加载基础 SD 1.5 模型
pipe = StableDiffusionControlNetPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    controlnet=controlnet,
    torch_dtype=DTYPE,
    safety_checker=None
).to(DEVICE)

# 🚀 核心：加载 IP-Adapter (用于风格迁移)
# 这里加载官方的 SD1.5 IP-Adapter 权重
pipe.load_ip_adapter("h94/IP-Adapter", subfolder="models", weight_name="ip-adapter_sd15.bin")

# 显存优化：关闭 attention_slicing 以防止和 IP-Adapter 冲突
# pipe.enable_attention_slicing()  # <-- 注释掉或者删掉这一行

# 启用 xformers (如果已安装) 或默认的缩放点积注意力，这是更现代的优化方式
pipe.enable_xformers_memory_efficient_attention()
pipe.enable_model_cpu_offload()


# =====================================================
# 2️⃣ 图像后处理引擎
# =====================================================
def process_and_compress_output(img: Image.Image) -> str:
    """
    将生成的图像强制规范化，并动态压缩。
    """
    # 强制将尺寸统一处理为 295x413 像素
    img_resized = img.resize((295, 413), Image.LANCZOS)

    output_path = "final_output.jpg"
    quality = 95

    # 动态压缩机制：确保文件大小严格在 100KB 以下
    while quality > 10:
        img_resized.save(output_path, format="JPEG", quality=quality, optimize=True)
        size_kb = os.path.getsize(output_path) / 1024
        if size_kb <= 100:
            print(f"[INFO] 图像处理完成: 尺寸 295x413, 大小 {size_kb:.2f} KB (质量: {quality})")
            break
        quality -= 5

    return output_path


# =====================================================
# 3️⃣ 核心推理函数
# =====================================================
def style_transfer(content_img, style_img, prompt_text):
    if content_img is None or style_img is None:
        return None

    # 1. 提取内容图的 Canny 线稿 (保留结构)
    content_cv = np.array(content_img.convert("RGB"))
    low_threshold = 100
    high_threshold = 200
    canny_image = cv2.Canny(content_cv, low_threshold, high_threshold)
    canny_image = canny_image[:, :, None]
    canny_image = np.concatenate([canny_image, canny_image, canny_image], axis=2)
    canny_image = Image.fromarray(canny_image)

    # 2. 设置 IP-Adapter 的风格强度 (scale 控制风格侵入的程度)
    pipe.set_ip_adapter_scale(0.8)

    # 3. 联合生成
    print("[INFO] 开始进行潜空间融合生成...")
    generator = torch.manual_seed(42)  # 固定种子方便复现

    # 将风格图作为 ip_adapter_image 传入
    result_img = pipe(
        prompt=prompt_text,
        negative_prompt="low quality, bad anatomy, worst quality, deformed",
        image=canny_image,  # ControlNet 接收线稿
        ip_adapter_image=style_img,  # IP-Adapter 接收风格图
        num_inference_steps=25,
        guidance_scale=7.5,
        generator=generator
    ).images[0]

    # 4. 后处理与导出
    final_output_path = process_and_compress_output(result_img)
    return final_output_path


# =====================================================
# 4️⃣ Gradio 交互界面
# =====================================================
with gr.Blocks(title="🎓 零样本任意图像风格迁移系统") as demo:
    gr.Markdown("## 基于 Stable Diffusion + IP-Adapter 的任意图像风格迁移 Demo")
    gr.Markdown("上传一张**内容原图**和一张**风格参考图**，系统将提取原图的结构与参考图的风格进行完美融合。")

    with gr.Row():
        with gr.Column():
            content_input = gr.Image(type="pil", label="1️⃣ 上传内容原图 (决定人物/物体结构)")
            style_input = gr.Image(type="pil", label="2️⃣ 上传风格参考图 (决定色彩/笔触/画风)")
            prompt_input = gr.Textbox(
                label="附加文本提示词 (可选)",
                placeholder="例如: 1girl, ancient chinese style, masterpiece",
                value="masterpiece, best quality, highres"
            )
            run_btn = gr.Button("🚀 开始风格迁移", variant="primary")

        with gr.Column():
            output_image = gr.Image(type="filepath", label="最终结果 (规范化尺寸: 295x413, 大小 <100KB)")

    run_btn.click(
        fn=style_transfer,
        inputs=[content_input, style_input, prompt_input],
        outputs=output_image
    )

if __name__ == "__main__":
    demo.launch(share=False)