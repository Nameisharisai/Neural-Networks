"""Small numerical exercises for low-rank adaptation, quantization and distillation."""
import numpy as np


def lora_weight(base, a, b, alpha=1.0):
    """Convention: base (in,out), A (in,r), B (r,out)."""
    if a.shape[1] == 0 or a.shape[1] != b.shape[0] or (a.shape[0], b.shape[1]) != base.shape:
        raise ValueError('incompatible LoRA factors')
    return base + (alpha / a.shape[1]) * (a @ b)


def symmetric_int8(x):
    x = np.asarray(x, dtype=float); max_abs = np.max(np.abs(x))
    scale = max_abs / 127 if max_abs else 1.0
    return np.clip(np.rint(x / scale), -127, 127).astype(np.int8), float(scale)


def dequantize(q, scale):
    return np.asarray(q, dtype=float) * scale


def log_softmax(x):
    shifted = x - np.max(x, axis=-1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))


def distillation_kl(teacher_logits, student_logits, temperature=2.0):
    if temperature <= 0:
        raise ValueError('temperature must be positive')
    teacher = log_softmax(np.asarray(teacher_logits) / temperature)
    student = log_softmax(np.asarray(student_logits) / temperature)
    return float(temperature**2 * np.mean(np.sum(np.exp(teacher) * (teacher - student), axis=-1)))


if __name__ == '__main__':
    matrix = np.array([[-2., 0.25], [0.75, 1.5]])
    q, scale = symmetric_int8(matrix)
    print('int8 weights:', q, 'max error:', np.max(np.abs(matrix-dequantize(q, scale))))
