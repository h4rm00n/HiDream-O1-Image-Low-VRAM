# HiDream-O1-Image ONNX 推理指南

## 概述

`inference_onnx.py` 使用预导出的 ONNX 模型在 CPU 上运行 HiDream-O1-Image 推理。所有计算通过 ONNX Runtime CPUExecutionProvider 完成，无需 GPU。

与标准推理和低显存推理不同，ONNX 推理绕过了 PyTorch 的 attention 算子调度，直接使用标准 4D attention mask 路径。这使得它可以在**没有 GPU** 的环境中运行（例如 CI 服务器、仅 CPU 的云实例），同时也是解决 AMD ROCm GPU hang 问题的替代方案。

---

## 前置条件

### 1. 依赖安装

```bash
pip install onnxruntime transformers pillow torch einops
```

> ONNX 推理不需要 `onnxruntime-gpu` 或 CUDA。仅 `onnxruntime`（CPU 包）即可。

### 2. 导出 ONNX 模型

ONNX 模型文件需要预先生成。使用 `scripts/export_all.py` 一次性导出所有模块：

```bash
# 导出全部模块（基础模块 + 36 层 decoder layers）
python scripts/export_all.py --model_path /path/to/HiDream-O1-Image-Dev

# 自定义输出目录（与推理脚本参数名统一为 --onnx_dir）
python scripts/export_all.py --model_path /path/to/HiDream-O1-Image-Dev --onnx_dir /path/to/custom_output

# 仅导出基础模块（不包含 decoder layers）
python scripts/export_all.py --model_path /path/to/HiDream-O1-Image-Dev --skip_decoders

# 仅导出 decoder layers
python scripts/export_all.py --model_path /path/to/HiDream-O1-Image-Dev --skip_modules

# 导出特定范围的 decoder layers
python scripts/export_all.py --model_path /path/to/HiDream-O1-Image-Dev --layer_range 0 18

# 验证数值对齐（可选）
python scripts/verify_onnx.py --model_path /path/to/HiDream-O1-Image-Dev
```

> **参数说明**：导出、推理、验证脚本统一使用 `--onnx_dir` 指定输出/输入目录。

导出的文件默认存放在 `onnx_models/` 目录，共计 77 个文件（~15 GB）：

```
onnx_models/
├── embed_tokens.onnx / .onnx.data          # 1.2 GB, Embedding 查找
├── t_embedder.onnx / .onnx.data            # 69 MB, 时间步嵌入
├── x_embedder.onnx / .onnx.data            # 15 MB, 视觉 patch 嵌入
├── rms_norm.onnx / .onnx.data              # 8 KB, RMS 归一化
├── final_layer.onnx / .onnx.data           # 25 MB, 输出投影
├── decoder_layer_0.onnx / .onnx.data       # 368 MB
├── decoder_layer_1.onnx / .onnx.data       # 368 MB
├── ...
└── decoder_layer_35.onnx / .onnx.data      # 368 MB
```

---

## 参数说明

| 参数 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `--model_path` | str | **必填** | HF 模型目录路径（用于加载 tokenizer/config） |
| `--onnx_dir` | str | `onnx_models` | 预导出 ONNX 模型文件目录 |
| `--prompt` | str | (长文本) | 生成图像的描述文本 |
| `--ref_images` | list | `[]` | 参考图像路径（**I2I 暂不支持**） |
| `--output_image` | str | `output_onnx.png` | 输出图像保存路径 |
| `--height` | int | `2048` | 目标图像高度（会被 snap 到预定义分辨率） |
| `--width` | int | `2048` | 目标图像宽度（会被 snap 到预定义分辨率） |
| `--model_type` | str | `dev` | 推理模式：`full`（50 步）/ `dev`（28 步） |
| `--seed` | int | `32` | 随机种子 |
| `--guidance_scale` | float | `5.0` | 无分类器引导强度 |
| `--noise_scale_start` | float | `7.5` | 首步噪声缩放（`dev` 模式） |
| `--noise_scale_end` | float | `7.5` | 末步噪声缩放（`dev` 模式） |
| `--noise_clip_std` | float | `2.5` | 噪声裁剪标准差（`dev` 模式） |
| `--sleep` | float | `0` | 每层 decoder 后延迟秒数（节流/降温） |
| `--dtype` | str | `float16` | 模型精度：`float16` / `float32` |
| `--scheduler` | str | `default` | 调度器：`default`（UniPC）/ `flow_match`（Euler） |
| `--keep_original_aspect` | flag | `False` | 配合单张参考图，用参考图宽高比替代预定义分辨率 |

### 与 inference_low_vram.py 的参数差异

ONNX 推理脚本相对于低显存版**移除**了以下参数，因为它们不适用于纯 CPU + ONNX 场景：

| 移除的参数 | 原因 |
|---|---|
| `--device` | 固定为 CPU |
| `--use_flash_attn` / `--no_flash_attn` | ONNX 走标准 4D mask，不涉及 Flash Attention dispatch |
| `--layer_shards_path` | ONNX 使用预导出文件，无需拆分 |
| `--prefetch_layers` | ONNX 逐层加载/卸载已在单进程中同步完成 |
| `--dtype bfloat16` | Vulkan / ONNX CPU EP 不支持 BF16，仅 float16/float32 |

---

## 用法示例

```bash
# 文生图（dev 模式，28 步，2048×2048）
python inference_onnx.py \
    --model_path /path/to/HiDream-O1-Image-Dev \
    --onnx_dir onnx_models \
    --prompt "A mountain landscape at sunset, oil painting" \
    --output_image mountain.png

# 高质量模式（full，50 步，CFG 5.0）
python inference_onnx.py \
    --model_path /path/to/HiDream-O1-Image-Dev \
    --model_type full \
    --guidance_scale 5.0 \
    --prompt "A cat sitting on a chair" \
    --output_image cat.png

# 使用 float32 精度（更高数值精度，更慢）
python inference_onnx.py \
    --model_path /path/to/HiDream-O1-Image-Dev \
    --dtype float32 \
    --prompt "A futuristic city skyline" \
    --output_image city.png

# 调整随机种子
python inference_onnx.py \
    --model_path /path/to/HiDream-O1-Image-Dev \
    --seed 999 \
    --prompt "A bowl of fruit on a wooden table" \
    --output_image fruit.png
```

---

## 性能数据

以下数据在 2048×2048、float16、CPU (Intel Xeon/AMD EPYC) 环境下测得：

### 单次前向传播（36 层 decoder）

| 指标 | ONNX (CPU) | PyTorch Low-VRAM (GPU, bf16) | PyTorch 标准 (GPU, bf16) |
|---|---|---|---|
| 单次 forward | ~74s | ~9.3s | ~0.9s |
| 28 步 (dev) | ~35 分钟 | ~4 分 19 秒 | ~26 秒 |
| 50 步 (full) | ~62 分钟 | ~7 分 45 秒 | ~45 秒 |
| 峰值内存 | ~400 MB | ~3–5 GB VRAM | ~15–20 GB VRAM |

### 数值精度

| 对比 | 余弦相似度 |
|---|---|
| ONNX vs PyTorch Wrapper (Layer 0-17) | > 0.9999 |
| ONNX vs PyTorch Wrapper (Layer 35) | ~0.9907 |
| ONNX vs PyTorch Wrapper (vision x_pred) | ~0.9783 |

---

## 限制

### 当前不支持

- **图像条件生成（I2I）**：需要视觉编码器 ONNX 导出（`Conv3d`、变长 attention 等算子尚未导出）
- **Flash Attention**：ONNX 走标准 4D attention mask 路径，不支持 Flash Attention 双通道加速
- **GPU 后端**：当前仅 CPU EP。Vulkan EP 需从源码编译 `onnxruntime`（`-Donnxruntime_USE_VULKAN=ON`），且算子覆盖率待验证
- **动态分辨率**：虽然 ONNX 模型支持 dynamic axes，但去噪循环中的分辨率变化会导致 patch/prompt 重建，需重新设计调度器

### float16 注意事项

- HiDream-O1 深层（L34-L35）的 RMSNorm 权重极大（max 17-28），ONNX 调度器内置了 `np.clip(hidden_states, -5000, 5000)` 安全网防止 NaN 传播
- 深层输出与 PyTorch 有轻微漂移（余弦相似度 ~0.99），但对最终图像质量影响在可接受范围内
- 如果遇到大量 NaN/Inf，可尝试使用 `--dtype float32`

---

## 架构说明

### ONNX 模型推理调度

```
ONNXImageGenerationModel
├── 常驻会话（始终加载）
│   ├── embed_tokens.onnx           ← 文本 token → embedding
│   ├── t_embedder.onnx             ← 时间步 → 时间嵌入
│   ├── x_embedder.onnx             ← 视觉 patch → embedding
│   ├── rms_norm.onnx               ← 最终输出归一化
│   └── final_layer.onnx            ← hidden → pixel 投影
│
└── 按需加载（每次仅 1 层）
    ├── decoder_layer_0.onnx        ← 加载 → 推理 → 释放
    ├── decoder_layer_1.onnx        ← 加载 → 推理 → 释放
    ├── ...
    └── decoder_layer_35.onnx       ← 加载 → 推理 → 释放
```

### 单步去噪流程

```
1. 构建文本样本 (tokenizer + prompt builder)
2. 初始化噪声 z ~ N(0, noise_scale²)
3. for t in scheduler.timesteps:
   a. 有引导：z → ONNX forward(cond_prompt, z, t) → x_cond
        z → ONNX forward(uncond_prompt, z, t) → x_uncond
        v_guided = v_uncond + guidance_scale * (v_cond - v_uncond)
   b. 无引导：z → ONNX forward(prompt, z, t) → x → v
   c. z = scheduler.step(model_output, t, z)
4. 解码：z → 重排 → 归一化 → PIL Image
```

### ONNX 前向传播细节

```
forward(input_ids, position_ids, vinputs, timestep, token_types)
│
├── embed_tokens: input_ids → inputs_embeds [1, txt_len, 4096]
├── t_embedder: timestep → t_emb [1, 4096]
├── 注入 timestep token（TMS_TOKEN_ID 位置）
├── x_embedder: vinputs → vinputs_embeddings
├── concat: [text | t_emb | vision]
├── MRoPE: position_ids → cos/sin (numpy)
├── Attention Mask: token_types → 4D mask (numpy)
│
├── for layer in 0..35:
│      加载 decoder_layer_N.onnx
│      hidden = decoder_layer_N(hidden, mask, cos, sin)
│      hidden = clip(hidden, -5000, 5000)  ← float16 安全网
│      释放 session
│
├── rms_norm: hidden → normalized
└── final_layer: normalized → x_pred [1, seq_len, 3072]
```

---

## 与现有推理方案的对比

| | `inference.py` | `inference_low_vram.py` | `inference_onnx.py` |
|---|---|---|---|
| 后端 | PyTorch CUDA | PyTorch CUDA | ONNX Runtime CPU |
| 显存需求 | 15-20 GB | 3-5 GB | 0 GB（无需 GPU） |
| 单步速度 | ~0.9s | ~9.3s | ~74s |
| Flash Attn | 支持 | 支持（可选） | 不支持 |
| I2I | 支持 | 支持 | 不支持 |
| 跨平台 | NVIDIA GPU | NVIDIA GPU | 任意 CPU |

---

## 相关文件

| 文件 | 用途 |
|---|---|
| `inference_onnx.py` | ONNX 推理入口脚本 |
| `models/onnx_model.py` | ONNX 推理调度器（逐层加载/释放） |
| `models/onnx_pipeline.py` | ONNX 去噪循环 / T2I 生成函数 |
| `models/onnx_utils.py` | numpy MRoPE + Attention Mask 实现 |
| `scripts/export_all.py` | ONNX 模型导出（基础模块 + decoder layers） |
| `scripts/verify_onnx.py` | ONNX vs PyTorch 数值对齐验证 |
| `docs/onnx_vulkan_inference_plan.md` | 完整实现方案与进度文档 |
