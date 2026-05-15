# HiDream-O1-Image ONNX + Vulkan 推理实现方案

## 目标

将 HiDream-O1-Image 的 PyTorch 推理流程转换为 ONNX 格式，使用 ONNX Runtime Vulkan 后端运行，解决 AMD ROCm GPU hang 问题。

## 前置约束

- 不使用 Flash Attention，走标准 4D attention mask 路径
- BFloat16 → Float16（Vulkan 不支持 BF16）
- 模型需逐层拆分导出（超出 ONNX 2GB protobuf 限制）
- 优先支持固定分辨率（先 1024×1024，后续扩展）

---

## 阶段一：验证可行性（预估 2-3 天）✅ 已完成 (2026-05-13)

### 步骤 1.1：单层 Decoder Layer ONNX 导出验证 ✅

**目标**：确认核心 attention 计算在 ONNX 下能跑通。

**实现**：`scripts/export_decoder_layer.py`

使用 `DecoderLayerONNXWrapper` 将 decoder layer 的 forward 扁平化：
- 内联标准 SDPA（不依赖 Flash Attention dispatch）
- 手动处理 GQA KV expand（`num_kv_heads=8`, `num_key_value_groups=4`）
- 手动内联 `rotate_half` + `apply_rotary_pos_emb`
- position_embeddings 从 tuple 拆为独立的 cos/sin 张量

**实测结果（HiDream-O1-Image-Dev, Layer 0, seq_len=128, float16）**：

| 指标 | 结果 |
|------|------|
| ONNX 导出 | 成功，opset 18（PyTorch 2.12 最低支持 opset 18） |
| 权重规模 | 193M 参数 / 368 MB fp16（外部数据 `*.onnx.data`） |
| ORT CPU EP 余弦相似度 | **0.99999976** |
| 最大绝对误差 | 0.047 |
| 平均绝对误差 | 0.00055 |

**验收标准**：
- [x] ONNX 导出无报错
- [x] ONNX Runtime 加载成功，推理正确
- [x] 输出数值与 PyTorch 对齐（余弦相似度 > 0.99）
- [ ] Vulkan EP 加载成功 — **未达成**（见下方说明）

### 步骤 1.2：RMSNorm / RoPE / TimestepEmbedder 独立导出验证 ✅

**实现**：`scripts/export_modules.py`

| 模块 | 导出 | 余弦相似度 |
|------|------|-----------|
| `Qwen3VLTextRMSNorm` | OK | 1.00000000 |
| `apply_rotary_pos_emb` | OK | 0.99999994 |
| `TimestepEmbedder` | OK | 0.99999990 |
| `BottleneckPatchEmbed` | OK | 0.99999995 |
| `FinalLayer` | OK | 1.00000000 |

### 阶段一发现的关键信息

**模型架构（实际 vs 计划假设）**：
| 参数 | 计划假设 | 实际值 |
|------|---------|--------|
| `num_hidden_layers` | 32 | **36** |
| `num_key_value_heads` | 32 | **8** |
| `intermediate_size` | 22016 | **12288** |
| `num_key_value_groups` | 1 | **4**（需要 GQA KV expand） |

**Vulkan EP 可用性**：
- `onnxruntime` (pip): 仅 CPUExecutionProvider
- `onnxruntime-gpu` (pip): CUDAExecutionProvider + TensorrtExecutionProvider（不支持 ROCm）
- `onnxruntime-vulkan`: 仅 Android 预编译包
- **结论**：Linux ROCm 环境需从源码编译 onnxruntime (`-Donnxruntime_USE_VULKAN=ON`)，或使用 DirectML EP（Windows）

**ONNX 导出技术要点**：
- PyTorch 2.12 使用新导出器（基于 `torch.export`），需安装 `onnxscript`
- Opset 自动升级到 18（不支持降级到 17）
- 大权重自动存储为外部数据文件（`*.onnx.data`），无需手动指定 `external_data_format`
- `Qwen3VLTextRMSNorm` 上的 `@use_kernel_forward_from_hub("RMSNorm")` 装饰器在导出时自动 fallback 到标准实现，无需特殊处理

**后续阶段建议**：
- 阶段二/三可先基于 CPU EP 开发完整 pipeline，数值验证无误后再切换 GPU EP
- Vulkan EP 的获取和算子覆盖率验证移至阶段五（优化阶段）处理
- 需更新阶段二/三中的 `num_layers=36`、`num_kv_heads=8`、`intermediate_size=12288` 等参数

---

## 阶段二：子模块逐个导出（预估 3-5 天）

### 步骤 2.1：导出 Embed 模块

**文件**：`scripts/export_modules.py`

导出以下模块为独立 ONNX 文件：

#### 2.1.1 `embed_tokens.onnx`

- 来源：`Qwen3VLTextModel.embed_tokens`（`nn.Embedding`）
- 输入：`input_ids [1, txt_seq_len]`
- 输出：`inputs_embeds [1, txt_seq_len, hidden_size]`

#### 2.1.2 `t_embedder.onnx`

- 来源：`TimestepEmbedder`（`qwen3_vl_transformers.py:983`）
- 输入：`timestep [1]`
- 输出：`t_emb [1, hidden_size]`
- 注意：需将 `timestep_embedding` 静态方法内联到 forward

#### 2.1.3 `x_embedder.onnx`

- 来源：`BottleneckPatchEmbed`（`qwen3_vl_transformers.py:947`）
- 输入：`vinputs [1, num_patches, 3072]`
- 输出：`vinputs_embedded [1, num_patches, hidden_size]`

#### 2.1.4 `final_layer.onnx`

- 来源：`FinalLayer`（`qwen3_vl_transformers.py:965`）
- 输入：`hidden_states [1, total_seq_len, hidden_size]`
- 输出：`x_pred [1, total_seq_len, 3072]`

#### 2.1.5 `rms_norm.onnx`

- 来源：`Qwen3VLTextRMSNorm`（`qwen3_vl_transformers.py:358`）
- 输入：`hidden_states [1, total_seq_len, hidden_size]`
- 输出：`normalized [1, total_seq_len, hidden_size]`

### 步骤 2.2：导出 Decoder Layer（×N 层）

**文件**：`scripts/export_decoder_layers.py`

每层导出为独立 ONNX 文件：`decoder_layer_{i}.onnx`

**关键：需要写一个 Wrapper 将 decoder layer 的调用扁平化**：

```python
class DecoderLayerONNXWrapper(nn.Module):
    def __init__(self, layer: Qwen3VLTextDecoderLayer):
        super().__init__()
        self.input_layernorm = layer.input_layernorm
        self.post_attention_layernorm = layer.post_attention_layernorm
        self.self_attn = layer.self_attn
        self.mlp = layer.mlp

    def forward(self, hidden_states, attention_mask, cos, sin):
        # 1. Self Attention
        residual = hidden_states
        normed = self.input_layernorm(hidden_states)

        input_shape = normed.shape[:-1]
        head_dim = self.self_attn.head_dim
        hidden_shape = (*input_shape, -1, head_dim)

        q = self.self_attn.q_norm(
            self.self_attn.q_proj(normed).view(hidden_shape)
        ).transpose(1, 2)
        k = self.self_attn.k_norm(
            self.self_attn.k_proj(normed).view(hidden_shape)
        ).transpose(1, 2)
        v = self.self_attn.v_proj(normed).view(hidden_shape).transpose(1, 2)

        # apply_rotary_pos_emb
        cos_u = cos.unsqueeze(1)
        sin_u = sin.unsqueeze(1)
        q_rot = (q * cos_u) + (rotate_half(q) * sin_u)
        k_rot = (k * cos_u) + (rotate_half(k) * sin_u)

        # GQA repeat kv
        n_rep = self.self_attn.num_key_value_groups
        k_expanded = k_rot[:, :, None, :, :].expand(
            1, -1, n_rep, -1, -1
        ).reshape(1, -1, q_rot.shape[2], head_dim)
        v_expanded = v[:, :, None, :, :].expand(
            1, -1, n_rep, -1, -1
        ).reshape(1, -1, v.shape[2], head_dim)

        # Scaled dot-product attention
        scale = head_dim ** -0.5
        attn_weights = torch.matmul(q_rot, k_expanded.transpose(2, 3)) * scale
        attn_weights = attn_weights + attention_mask
        attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(q.dtype)
        attn_output = torch.matmul(attn_weights, v_expanded)
        attn_output = attn_output.transpose(1, 2).contiguous().reshape(
            *input_shape, -1
        )
        attn_output = self.self_attn.o_proj(attn_output)

        hidden_states = residual + attn_output

        # 2. MLP
        residual = hidden_states
        normed = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(normed)
        hidden_states = residual + hidden_states

        return hidden_states
```

**导出参数**：
```python
torch.onnx.export(
    wrapper,
    (hidden_states, attention_mask, cos, sin),
    f"onnx_models/decoder_layer_{i}.onnx",
    input_names=["hidden_states", "attention_mask", "cos", "sin"],
    output_names=["output"],
    opset_version=17,
    do_constant_folding=True,
    external_data_format=True,  # 大权重存外部文件
)
```

**验收**：
- [ ] 每层导出成功
- [ ] `onnxruntime` 加载无报错
- [ ] 逐层对比 PyTorch 输出，余弦相似度 > 0.99

### 步骤 2.3：导出 Vision Encoder（可选，仅 i2i 需要）

**文件**：`scripts/export_vision_encoder.py`

**难点**：
- `Conv3d` 用于 patch embedding（`qwen3_vl_transformers.py:83`）
- `fast_pos_embed_interpolate` 复杂插值（`qwen3_vl_transformers.py:667-726`）
- `rot_pos_emb` 变长 rotary embedding（`qwen3_vl_transformers.py:628-665`）
- `cu_seqlens` 变长 attention

**建议**：如果是纯 text-to-image 场景，可跳过此步骤。Vision encoder 只在 image-conditioned generation 时使用。

---

## 阶段三：Python 调度器实现（预估 3-5 天）

### 步骤 3.1：实现 ONNX 推理调度器

**文件**：`models/onnx_model.py`

模仿 `models/low_vram_model.py` 的 `LowVRAMImageGenerationModel` 接口：

```python
class ONNXImageGenerationModel:
    """ONNX + Vulkan 推理，逐层加载调度。"""

    def __init__(self, onnx_dir, device="vulkan", num_layers=None):
        self.onnx_dir = Path(onnx_dir)
        self.sess_options = ort.SessionOptions()
        self.sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        # 永驻模块（体积小，常驻内存）
        self.embed_session = self._load("embed_tokens.onnx")
        self.t_embedder_session = self._load("t_embedder.onnx")
        self.x_embedder_session = self._load("x_embedder.onnx")
        self.norm_session = self._load("rms_norm.onnx")
        self.final_layer_session = self._load("final_layer.onnx")

        # Decoder layers：按需加载/卸载
        self.num_layers = num_layers
        self._decoder_sessions = {}

    def _load(self, name):
        path = self.onnx_dir / name
        return ort.InferenceSession(
            str(path),
            sess_options=self.sess_options,
            providers=["VulkanExecutionProvider", "CPUExecutionProvider"],
        )

    def _load_decoder_layer(self, idx):
        if idx not in self._decoder_sessions:
            self._decoder_sessions[idx] = self._load(f"decoder_layer_{idx}.onnx")
        return self._decoder_sessions[idx]

    def _unload_decoder_layer(self, idx):
        if idx in self._decoder_sessions:
            del self._decoder_sessions[idx]

    def forward(self, input_ids, position_ids, vinputs, timestep,
                token_types, pixel_values=None, image_grid_thw=None,
                use_flash_attn=False, **kwargs):
        # 1. Text embeddings
        inputs_embeds = self.embed_session.run(
            None, {"input_ids": input_ids.numpy()}
        )[0]

        # 2. Timestep embedding
        t_emb = self.t_embedder_session.run(
            None, {"timestep": timestep.numpy()}
        )[0]

        # 3. 注入 timestep 到 tms_token 位置
        # ... (用 numpy where 操作)

        # 4. Vinputs embedding
        vinputs_embedded = self.x_embedder_session.run(
            None, {"vinputs": vinputs.numpy()}
        )[0]

        # 5. Concat
        inputs_embeds = np.concatenate([inputs_embeds, vinputs_embedded], axis=1)

        # 6. 构建 4D attention mask
        attention_mask = self._build_attention_mask(token_types, total_seq_len)

        # 7. 计算 RoPE cos/sin
        cos, sin = self._compute_rope(position_ids)

        # 8. 逐层 decoder
        hidden_states = inputs_embeds
        for i in range(self.num_layers):
            sess = self._load_decoder_layer(i)
            hidden_states = sess.run(
                None,
                {
                    "hidden_states": hidden_states,
                    "attention_mask": attention_mask,
                    "cos": cos,
                    "sin": sin,
                },
            )[0]
            self._unload_decoder_layer(i)

        # 9. Norm
        hidden_states = self.norm_session.run(
            None, {"hidden_states": hidden_states}
        )[0]

        # 10. Final layer → x_pred
        x_pred = self.final_layer_session.run(
            None, {"hidden_states": hidden_states}
        )[0]

        return x_pred
```

### 步骤 3.2：实现 MRoPE 计算（numpy）

```python
def _compute_rope(self, position_ids):
    """复现 Qwen3VLTextRotaryEmbedding.forward 的 MRoPE 计算。

    参考: qwen3_vl_transformers.py:293-354
    """
    # inv_freq: [head_dim // 2]
    # position_ids: [3, 1, seq_len]

    # 1. freqs = inv_freq @ position_ids → [3, 1, head_dim//2, seq_len]
    # 2. apply_interleaved_mrope 重排频率
    # 3. cat(freqs, freqs) → cos/sin
    pass
```

需要用 numpy 实现的关键逻辑：
- `apply_interleaved_mrope`（`qwen3_vl_transformers.py:315-330`）
- `rotate_half`（`qwen3_vl_transformers.py:124-128`）

### 步骤 3.3：实现 Attention Mask 构建（numpy）

```python
def _build_attention_mask(self, token_types, seq_len):
    """复现 low_vram_model.py:422-429 的 4D mask 构造。

    - 上三角填充 -inf（causal）
    - gen token 对应行全部置 0（bidirectional）
    """
    min_val = np.finfo(np.float16).min
    mask = np.full((seq_len, seq_len), min_val, dtype=np.float16)
    mask = np.triu(mask, k=1)  # 上三角
    gen_positions = token_types[0].astype(bool)
    mask[gen_positions, :] = 0  # gen tokens 可见所有位置
    return mask[np.newaxis, np.newaxis, :, :]  # [1, 1, S, S]
```

### 步骤 3.4：对接 pipeline.py 的去噪循环

修改 `models/pipeline.py` 的 `generate_image` 函数（或写一个新版本），将 `forward_once` 中的 `model(**kwargs)` 替换为 `onnx_model.forward(...)` 的 numpy 调用。

调度器需要的 numpy 化操作清单：

| 原始操作 | numpy 替代 | 位置 |
|----------|-----------|------|
| `torch.where(mask_3d, t_emb, embeds)` | `np.where()` | timestep 注入 |
| `inputs_embeds.masked_scatter(mask, embeds)` | `np.put_along_axis` / 手动 index | vision embed 注入 |
| `torch.cat([a, b], dim=1)` | `np.concatenate([a, b], axis=1)` | embed 拼接 |
| `einops.rearrange(...)` | `reshape` + `transpose` | patchify/unpatchify |
| `scheduler.step(...)` | 直接复用 diffusers scheduler（仍用 torch） | 去噪步 |
| `(x_pred - z) / sigma` | numpy 算术 | velocity 计算 |

---

## 阶段四：端到端集成测试（预估 2-3 天）

### 步骤 4.1：推理脚本

**文件**：`inference_onnx.py`

```python
# 对标 inference_low_vram.py 的接口
# --model_path → --onnx_dir
# --device → 固定 vulkan
# 其余参数（prompt, size, seed 等）保持一致
```

### 步骤 4.2：数值对齐测试

对比 PyTorch 推理和 ONNX 推理的输出：
- 单步去噪的 `x_pred` 余弦相似度
- 最终生成图像的 PSNR
- 可接受的精度损失范围（float16 vs bfloat16 预期有微小差异）

### 步骤 4.3：性能基准

| 指标 | 目标 |
|------|------|
| 单层 decoder 推理延迟 | 记录 baseline |
| 1024×1024 全流程耗时 | 记录 baseline |
| 峰值显存占用 | 记录 baseline |
| Vulkan EP 算子 fallback 率 | 尽量降到 0% |

---

## 阶段五：优化（按需）

### 5.1：减少 Vulkan Fallback

检查 ONNX 模型中哪些算子 fallback 到 CPU：
```python
# 开启详细日志
sess_options.log_severity_level = 0
```
对 fallback 算子考虑：
- 用等价的标准算子替换
- 或自定义 ONNX 算子（需实现 Vulkan kernel）

### 5.2：量化（可选）

- FP16 → INT8 量化减少显存和加速推理
- 使用 `onnxruntime.quantization.quantize_static`
- 需校准数据集

### 5.3：分辨率扩展

从固定 1024×1024 扩展到动态分辨率：
- 导出时使用 `dynamic_axes`
- 或预导出多个分辨率的模型

---

## 文件结构

```
HiDream-O1-Image/
├── scripts/
│   ├── export_decoder_layer.py      # 单层导出 + 验证
│   ├── export_modules.py            # embed/t_embedder/x_embedder/norm/final 导出
│   ├── export_decoder_layers.py     # 全量 decoder 层导出
│   ├── export_vision_encoder.py     # vision encoder 导出（可选）
│   └── verify_onnx.py               # 数值对齐验证
├── models/
│   ├── onnx_model.py                # ONNX 推理调度器
│   ├── onnx_utils.py                # MRoPE / attention mask / rotate_half 等工具
│   └── onnx_pipeline.py             # 对标 pipeline.py 的 ONNX 去噪循环
├── inference_onnx.py                # ONNX 推理入口
└── onnx_models/                     # 导出的 ONNX 文件存放目录
    ├── embed_tokens.onnx
    ├── t_embedder.onnx
    ├── x_embedder.onnx
    ├── rms_norm.onnx
    ├── final_layer.onnx
    ├── decoder_layer_0.onnx
    ├── decoder_layer_1.onnx
    └── ...
```

---

## 风险与缓解

| 风险 | 影响 | 缓解措施 |
|------|------|----------|
| Vulkan EP 算子覆盖不足 | 部分算子 fallback CPU，性能差 | 阶段一步骤 1.1 先验证 |
| float16 精度不足 | 生成质量下降 | 对比测试，必要时混合精度 |
| 2048×2048 显存不够 | 无法生成大图 | 先跑 1024×1024，或分块推理 |
| ONNX 导出某些 op 失败 | 阻塞 | 手动分解为等价标准算子 |
| 单层权重仍超 2GB | 需 external data | `torch.onnx.export` 的 `external_data_format=True` |
