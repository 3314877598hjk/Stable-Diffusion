# 零样本任意图像风格迁移系统

基于 **Stable Diffusion v1.5 + ControlNet + IP-Adapter** 的任意图像风格迁移 Demo，无需训练即可将任意参考图的艺术风格迁移到内容图像上。

---

## 项目主体

本项目实现了一个**零样本（Zero-Shot）图像风格迁移**系统，核心思路：

1. **ControlNet (Canny)** — 提取内容原图的边缘线稿，保留原图的结构与轮廓
2. **IP-Adapter** — 将风格参考图的色彩、笔触、画风注入扩散模型
3. **Stable Diffusion v1.5** — 作为基础生成模型，在潜空间中融合结构与风格
4. **Gradio Web UI** — 提供简洁的浏览器交互界面，无需编写代码

**效果：** 上传一张内容原图 + 一张风格参考图，即可生成保留原图结构、具有参考图画风的新图像。输出图像统一规范化为 295×413 像素，文件大小压缩至 100KB 以内。

---

## 项目结构

```
Stable Diffusion/
├── app_sd.py          # 主程序入口（模型加载 + 推理 + Web UI）
├── requirement.txt    # Python 依赖列表
├── datasets/          # 示例测试图片
│   ├── 001.jpg
│   ├── 002.png
│   ├── 003.png
│   └── 004.png
└── README.md
```

---

## 环境要求

| 组件 | 要求 |
|------|------|
| Python | 3.8 ~ 3.11 |
| CUDA | 11.8+ （推荐，无 GPU 也可 CPU 运行，速度较慢） |
| 显存 | 6GB+ VRAM（CUDA 模式）|
| 内存 | 16GB+ RAM（CPU 模式需更多）|
| 磁盘 | 首次运行自动下载模型约 **7~10 GB** |

---

## 部署方式

### 1. 克隆项目

```bash
git clone https://github.com/3314877598hjk/Stable-Diffusion.git
cd Stable-Diffusion
```

### 2. 创建虚拟环境（推荐）

```bash
# 使用 conda
conda create -n sd python=3.10
conda activate sd

# 或使用 venv
python -m venv sd
source sd/bin/activate        # Linux/macOS
sd\Scripts\activate           # Windows
```

### 3. 安装 PyTorch（根据你的 CUDA 版本）

```bash
# CUDA 11.8
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# CUDA 12.1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# CPU 仅（无 GPU）
pip install torch torchvision
```

### 4. 安装其余依赖

```bash
pip install -r requirement.txt
```

> **国内用户加速提示：** 可添加清华镜像源
> ```bash
> pip install -r requirement.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
> ```

---

## 启动项目

```bash
python app_sd.py
```

**首次运行**会自动从 Hugging Face 下载以下模型权重（共约 7~10 GB）：
- `runwayml/stable-diffusion-v1-5`
- `lllyasviel/control_v11p_sd15_canny`
- `h94/IP-Adapter`

> 国内网络可能访问 Hugging Face 较慢，项目已内置使用 `hf-mirror.com` 镜像加速。若使用代理，请确保本地代理端口为 `7890`，否则请修改 `app_sd.py` 第 6-7 行的代理配置。

启动成功后，终端会输出访问地址：

```
Running on local URL:  http://127.0.0.1:7860
```

在浏览器中打开 `http://127.0.0.1:7860` 即可使用。

---

## 使用说明

1. **上传内容原图** — 提供结构（人物、物体的轮廓）
2. **上传风格参考图** — 提供画风（色彩、笔触、艺术风格）
3. **附加文本提示词**（可选）— 例如 `1girl, ancient chinese style, masterpiece`
4. 点击 **"🚀 开始风格迁移"**，等待生成（GPU 约 20~60 秒，CPU 更长）
5. 右侧显示最终结果图像（295×413 px，< 100KB）

---

## 技术栈

- [Diffusers](https://github.com/huggingface/diffusers) — 扩散模型框架
- [ControlNet](https://github.com/lllyasviel/ControlNet) — 结构控制
- [IP-Adapter](https://github.com/tencent-ailab/IP-Adapter) — 风格注入
- [Gradio](https://gradio.app/) — Web 交互界面
- [OpenCV](https://opencv.org/) — Canny 边缘检测

---

## License

MIT License
