import base64
import io
import numpy as np
import torch
from PIL import Image
from typing import Union


def tensor_to_base64(tensor: torch.Tensor, format: str = "PNG") -> str:
    """
    将ComfyUI图像张量转换为Base64字符串

    Args:
        tensor: ComfyUI图像格式 [B, H, W, C] 或 [H, W, C]，范围[0,1]
        format: 图像格式 "PNG" 或 "JPEG"

    Returns:
        base64编码的图像字符串
    """
    # 确保是4维张量 [B, H, W, C]
    if tensor.dim() == 3:
        tensor = tensor.unsqueeze(0)
    elif tensor.dim() != 4:
        raise ValueError(f"Unexpected tensor dimensions: {tensor.dim()}")

    # 只处理第一张图像
    if tensor.shape[0] > 1:
        tensor = tensor[0:1]

    # 转换为[H, W, C]格式并移到CPU
    img_tensor = tensor[0].cpu()

    # 确保通道顺序正确（ComfyUI使用RGB）
    if img_tensor.shape[-1] != 3:
        raise ValueError(f"图像必须是RGB格式，当前通道数: {img_tensor.shape[-1]}")

    # 从[0,1]转换到[0,255]
    if img_tensor.max() <= 1.0:
        img_tensor = (img_tensor * 255).byte()
    else:
        img_tensor = img_tensor.byte()

    # 转换为PIL图像
    img_np = img_tensor.numpy().astype(np.uint8)
    pil_image = Image.fromarray(img_np, mode='RGB')

    # 保存到内存缓冲区
    buffer = io.BytesIO()
    pil_image.save(buffer, format=format, quality=95)
    buffer.seek(0)

    # 转换为base64
    base64_str = base64.b64encode(buffer.getvalue()).decode('utf-8')
    return base64_str


def validate_base64_image(base64_str: str) -> bool:
    """验证base64字符串是否有效"""
    try:
        # 尝试解码验证
        decoded = base64.b64decode(base64_str, validate=True)
        # 检查最小尺寸（有效的PNG/JPEG文件应该大于100字节）
        return len(decoded) > 100
    except Exception:
        return False


def get_image_info(tensor: torch.Tensor) -> dict:
    """获取图像张量的详细信息"""
    shape = tensor.shape
    info = {
        "dimensions": shape,
        "batch_size": shape[0] if len(shape) >= 4 else 1,
        "height": shape[-3] if len(shape) >= 3 else shape[0],
        "width": shape[-2] if len(shape) >= 3 else shape[1],
        "channels": shape[-1] if len(shape) >= 3 else 1,
        "dtype": str(tensor.dtype),
        "device": str(tensor.device),
        "min_value": tensor.min().item(),
        "max_value": tensor.max().item(),
        "requires_grad": tensor.requires_grad
    }
    return info