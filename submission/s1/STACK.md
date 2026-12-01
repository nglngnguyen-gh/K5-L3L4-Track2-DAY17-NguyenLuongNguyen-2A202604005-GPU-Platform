# STACK · S1

Nguồn: `results/env.json` (`python run.py check env` trên Colab, runtime T4 GPU).

## Chuỗi từ phần cứng đến framework

```
┌──────────────────────────────────────────────────────────────┐
│ Ứng dụng      lab/s1/pipeline.py  (ResNet-18, autocast fp16)  │
├──────────────────────────────────────────────────────────────┤
│ Framework     PyTorch 2.14.1+cu130 · Python 3.13.16           │
├──────────────────────────────────────────────────────────────┤
│ Thư viện GPU  cuDNN 9.28 (92800) · cuBLAS — đi kèm wheel      │
├──────────────────────────────────────────────────────────────┤
│ CUDA runtime  13.0 (torch_cuda) — đi kèm wheel, không cài      │
│               riêng trên máy                                  │
├──────────────────────────────────────────────────────────────┤
│ Driver        NVIDIA 580.82.07 (kernel module + libcuda)       │
│               hỗ trợ CUDA tối đa 13.0                         │
├──────────────────────────────────────────────────────────────┤
│ OS / máy      Linux 6.6.159+ · x86_64 · 2 vCPU (Colab VM)     │
├──────────────────────────────────────────────────────────────┤
│ Phần cứng     Tesla T4 · Turing · compute capability 7.5      │
│               (sm_75) · 15360 MiB VRAM · tensor core fp16     │
│               (không có bf16 tensor core)                     │
└──────────────────────────────────────────────────────────────┘
```

| Tầng | Giá trị | Trường trong env.json |
|---|---|---|
| GPU | Tesla T4, 15360 MiB | `gpu`, `nvidia_smi.memory` |
| Compute capability | 7.5 (sm_75) | `capability: [7, 5]` |
| Driver | 580.82.07 | `nvidia_smi.driver` |
| CUDA runtime (của torch) | 13.0 | `torch_cuda` |
| cuDNN | 9.28 | `cudnn: 92800` |
| PyTorch | 2.14.1+cu130 | `torch` |
| PyTorch thấy GPU | có | `cuda_available: true` |
| CPU | 2 vCPU | `cpu_count` |

Điểm cần nhớ: CUDA runtime và cuDNN nằm **trong wheel PyTorch** (`+cu130`), còn driver là thứ duy nhất phải có sẵn trên máy. Ràng buộc là **driver phải hỗ trợ phiên bản CUDA runtime mà wheel được build**: driver 580.x hỗ trợ đến CUDA 13.0, khớp với wheel cu130.

Liên hệ với S1: T4 có tensor core fp16 nên lượt `amp` (autocast fp16) nhanh hơn ×1.7 train / ×2.4 infer; dùng bf16 trên T4 sẽ không có tensor core hỗ trợ. Máy chỉ có 2 vCPU nên tiền xử lý từng ảnh trên CPU là nút thắt của baseline.

## Câu 1 · Wheel PyTorch build cho CUDA mới hơn mức driver hỗ trợ

Ví dụ: cài wheel build cho một CUDA major mới hơn (ví dụ CUDA 14.x) trên driver 580.82 (chỉ hỗ trợ đến 13.0).

- **Báo lỗi gì:** `import torch` vẫn thành công, nhưng khi khởi tạo CUDA PyTorch cảnh báo
  `UserWarning: CUDA initialization: The NVIDIA driver on your system is too old (found version 13000)...`
  và `torch.cuda.is_available()` trả về `False`. Nếu cố đưa tensor lên GPU (`.to("cuda")`) sẽ ra `RuntimeError` cùng nội dung; ở mức CUDA API đây là lỗi `cudaErrorInsufficientDriver` (*CUDA driver version is insufficient for CUDA runtime version*).
- **Nằm ở tầng nào:** giữa **driver** và **CUDA runtime**. Runtime đi kèm wheel yêu cầu một phiên bản driver API mà libcuda của driver cũ không cung cấp. Phần cứng không có lỗi, code Python cũng không sai; sửa bằng cách nâng driver hoặc cài wheel build cho CUDA cũ hơn (ví dụ cu12x/cu130).
- Lưu ý: trong cùng một CUDA major, NVIDIA có *minor version compatibility* (ví dụ runtime 13.x chạy trên driver của 13.0 với hầu hết tính năng), nên lỗi rõ nhất xảy ra khi khác major.

## Câu 2 · Image chỉ build cho `sm_90` chạy trên T4 (`sm_75`)

`sm_90` là Hopper (H100). Mã kernel GPU được biên dịch thành SASS cho từng kiến trúc, kèm (tùy chọn) PTX để JIT cho kiến trúc **mới hơn**, không JIT ngược xuống kiến trúc cũ hơn.

- **Kết quả:** container khởi động bình thường, `torch.cuda.is_available()` vẫn có thể là `True` (driver và runtime ổn), PyTorch cảnh báo
  `Tesla T4 with CUDA capability sm_75 is not compatible with the current PyTorch installation. The current PyTorch install supports CUDA capabilities sm_90.`
  Đến kernel đầu tiên chạy trên GPU thì lỗi
  `RuntimeError: CUDA error: no kernel image is available for execution on the device`.
- **Nằm ở tầng nào:** giữa **phần cứng** và **thư viện/framework đã biên dịch** (binary không có SASS cho sm_75, PTX compute_90 không JIT xuống sm_75 được). Driver và runtime không sai.
- **Cách sửa:** dùng image/wheel build có `sm_75` trong danh sách kiến trúc (`TORCH_CUDA_ARCH_LIST` gồm 7.5), hoặc kèm PTX của kiến trúc ≤ 7.5; hoặc chạy image đó trên GPU sm_90.
