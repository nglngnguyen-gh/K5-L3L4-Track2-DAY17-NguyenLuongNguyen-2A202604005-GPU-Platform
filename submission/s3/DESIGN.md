# LogiX-VN · phân loại ảnh kiện hàng cho 100 trạm phân loại

Con số máy kiểm nằm trong [design.yaml](design.yaml); manifest trong [manifests/](manifests/). Số đo dẫn từ [results/s1.json](../../results/s1.json), [results/s1/](../../results/s1/), [results/s2.json](../../results/s2.json).

**Tóm tắt 30 giây:** 100× người dùng chỉ cần **2 GPU T4**, vì model nhỏ và S1 đã đưa nó lên 4233–23548 ảnh/s mỗi GPU. Thứ vỡ trước khi tải tăng **không phải GPU** mà là: tầng CPU giải mã ảnh, việc scale theo CPU (S2: chờ p95 196 s), và cold start 60 s của pod GPU so với đợt sóng tối. Thiết kế vì vậy tập trung vào hàng đợi, scale theo độ sâu hàng đợi, và giữ GPU ấm trước giờ cao điểm.

## 1. Ứng dụng và tải

**Hôm nay:** 1 trạm, 1 băng chuyền. Mỗi kiện đi qua 2 camera (trên + cạnh); ảnh gửi lên server, model ResNet-18 ở S1 trả về lớp kiện, lớp đó điều khiển cần gạt (diverter) đẩy kiện vào máng đúng.

**Đường đi của một request:**
`camera → ingest (HTTP, xác thực, đẩy vào stream) → preprocess (giải mã JPEG, cắt vùng kiện, uint8 32×32) → classifier (GPU: resize + normalize + ResNet-18 fp16) → kết quả → PLC điều khiển diverter`

**Tải ở 100× (giả định):**

| | Giá trị | Vì sao tin |
|---|---|---|
| Số trạm | 100 | 100× của 1 trạm hôm nay |
| Kiện/s mỗi trạm ở peak | 10 | Một trạm phân loại cỡ vừa xử lý ~20–36 nghìn kiện/giờ ở đợt sóng tối (6–10 kiện/s); lấy mức trên |
| Ảnh mỗi kiện | 2 | 2 camera |
| **λ peak** | **2000 ảnh/s** | 100 × 10 × 2 |
| Peak / trung bình | 3 | Tải dồn vào đợt sóng 17:00–21:00 trước khi xe tải tuyến trục chạy; ban đêm gần như không có |
| Trung bình | ~667 ảnh/s ≈ 57.6 triệu ảnh/ngày | 2000 / 3 |
| **SLO p95** | **300 ms** | Camera cách diverter ~1.5 m, băng chạy 2 m/s → 750 ms; 300 ms chừa chỗ cho mạng và cơ cấu gạt |

**Nếu giả định sai:** ngày sale (11.11) có thể gấp 3 lần peak thường → 6000 ảnh/s. 2 GPU vẫn chịu được (2 × 4233 = 8466 ảnh/s), tầng CPU sẽ scale từ 4 lên 8 pod preprocess (đã cho phép `maxReplicaCount: 8`). Nếu số camera mỗi kiện tăng lên 4, λ gấp đôi, phép tính ở §3 vẫn giữ dạng, chỉ đổi số replica.

## 2. Nút thắt nằm ở đâu, và biết bằng cách nào

| Bước | Loại | Bằng chứng |
|---|---|---|
| ingest | IO-bound | chờ mạng, không tốn CPU. S2 W3: async 7.36×, threads 7.78× với 8 yêu cầu chồng nhau, trong khi processes chỉ 3.94× vì chi phí spawn → dùng async, không dùng nhiều process |
| preprocess (giải mã JPEG) | CPU-bound, code C nhả GIL | S2 W2 (sha256, cũng nhả GIL): threads 2.14× trên 4 lõi, processes chỉ 1.41× → mỗi pod dùng 4 thread giải mã, không fork process. Ngược lại, nếu viết bằng Python thuần thì S2 W1 cho thấy threads ≈ 1.09× và processes chỉ 1.47× (Amdahl s ≈ 0.39–0.51) → phải chia ra nhiều pod chứ không thêm thread |
| resize + normalize | trước là CPU, nay là GPU | S1 baseline: CPU resize bằng PIL từng ảnh làm GPU ngồi chờ ~60% thời gian infer. S1 `gpu-preproc`: chuyển lên GPU, chờ dữ liệu 6.6 → 0.3 ms/step, infer ×2.27. Nên preprocess ở đây chỉ giải mã, gửi uint8 32×32 (3 KB thay vì 49 KB float32) |
| ResNet-18 | GPU-bound | S1 `amp`: 23548 ảnh/s ở batch 256, p95 9.2 ms/batch; `gpu-preproc` ở batch 16: 4233 ảnh/s, p95 4.54 ms |

**Cái vỡ trước khi tải tăng 3× trong 5 phút:** không phải GPU (còn dư 4×), mà là **phản ứng scale**. S2 cho thấy policy kiểu HPA theo CPU **không scale lần nào** với việc IO-bound (worker bận 100% chỉ dùng 15% CPU) → p95 chờ 196 s, trong khi policy theo hàng đợi giữ p95 chờ 0 s. Thứ hai là cold start pod GPU (~60 s) so với đợt sóng.

## 3. Sizing

Công thức: `replicas = ⌈λ·share / (X·ρ)⌉`, `L = λW`.

| Tầng | X (1 replica) | ρ | Replicas peak | W | L = λW | Cold start | Tín hiệu scale |
|---|---:|---:|---:|---:|---:|---:|---|
| ingest | 500 req/s | 0.7 | ⌈2000/350⌉ = **6** | 20 ms | 40 | 5 s | concurrency |
| preprocess | 856 ảnh/s | 0.7 | ⌈2000/599⌉ = **4** | 10 ms | 20 | 5 s | queue depth |
| classifier | 4233 ảnh/s | 0.4 | ⌈2000/1693⌉ = **2** | 10 ms | 20 | 60 s | queue depth (+ lịch) |

Nguồn X:
- **classifier 4233 ảnh/s:** đo ở S1, tag `gpu-preproc`, batch 16 (fp32). Mình **không** dùng con số 23548 ảnh/s của `amp` dù nó là số tốt nhất: con số đó đo ở batch 256, mà ở peak mỗi replica chỉ nhận ~1000 ảnh/s (2000 chia 2), nên phải chờ ~256 ms mới gom đủ 256 ảnh, gần hết SLO 300 ms. Batch 16 gom trong ≤ 5 ms. Bản deploy chạy fp16 nên 4233 là cận dưới an toàn.
- **ρ = 0.4 cho GPU:** chọn để giữ N+1. Với 2 replica, nếu 1 cái chết thì cái còn lại gánh 2000/4233 = **47%**, vẫn trong SLO.
- **preprocess 856 ảnh/s:** giả định 400 lần giải mã JPEG nhỏ mỗi giây trên 1 lõi (2.5 ms/ảnh, libjpeg-turbo), nhân hệ số thread 2.14× đo ở S2 W2 trên 4 lõi.
- **ingest 500 req/s:** giả định cho một pod async; tầng này không bị CPU chặn (S2 W3), nên giới hạn là số kết nối đồng thời.

**Little cho cả hệ thống:** W đầu-cuối ≈ 20 + 10 + 10 ms + chờ hàng đợi (≈ 0, S2 queue p95 0 s) ≈ 40 ms → L ≈ 2000 × 0.04 = **80 ảnh** đang nằm trong hệ thống ở peak. p95 thực tế còn gồm mạng từ trạm lên, nhưng vẫn cách xa 300 ms.

**Headroom `λ·T_cold`:** pod GPU mới cần ~60 s (kéo image + khởi tạo CUDA + T_cold 0.2 s đo ở S1 cho phần nạp model + batch đầu). Trong 60 s đó có `2000 × 60 = 120 000` ảnh đến. Không thể chờ scale rồi mới phục vụ, nên:
1. 2 replica sẵn có đã dư 4.2× peak (8466 / 2000), đủ hấp thụ cú tăng 3×;
2. scale theo lịch: giữ 2 replica từ 16:30, trước đợt sóng tối;
3. nếu tồn đọng quá 1 phút, ảnh thừa đi máng phân loại tay thay vì trễ diverter.

T_cold 0.2 s ở S1 chỉ là phần model; S1 không dùng `torch.compile`, nên không phải trả thêm thời gian biên dịch khi pod khởi động. Đây là lý do mình không bật compile dù nó có thể nhanh hơn chút ở trạng thái ổn định.

## 4. Kiến trúc

```mermaid
flowchart LR
  subgraph station["100 trạm phân loại"]
    cam["2 camera / băng chuyền"]
    plc["PLC + diverter"]
  end
  subgraph k8s["Kubernetes · namespace logix-sort"]
    ing["ingest<br/>Deployment · async<br/>2–6 pod · scale: concurrency"]
    q1[("Redis stream<br/>decode")]
    pre["preprocess<br/>Deployment · 4 thread/pod<br/>1–8 pod · scale: queue depth"]
    q2[("Redis stream<br/>classify")]
    cls["classifier<br/>Deployment · 1×T4/pod<br/>1–4 pod · scale: queue depth + lịch"]
    ref["shadow fp32<br/>1% ảnh"]
  end
  manual["máng phân loại tay"]
  cam -- JPEG --> ing --> q1 --> pre -- "uint8 32×32" --> q2 --> cls -- "lớp + độ tin cậy" --> plc
  cls -. 1% .-> ref
  cls -- "độ tin cậy < 0.6 / tồn đọng > 1 phút" --> manual
```

- Cả 3 tầng là **Deployment** (dịch vụ chạy liên tục, không phải Job). Chưa cần InferenceService của KServe: chỉ có 1 model nhỏ, và KEDA + Deployment đủ để scale theo hàng đợi.
- **Hàng đợi giữa các tầng** (Redis Streams) để tách tốc độ đến khỏi tốc độ xử lý, và cho KEDA một tín hiệu đúng: số ảnh đang chờ. Chia stream theo `parcel_id` bằng hash ổn định (S2 shard: chia theo kho làm lệch tải; `hash()` của Python khác nhau giữa các process làm mất 5659/6000 kiện).
- **Không scale theo CPU:** classifier dành phần lớn thời gian chờ GPU, ingest chờ mạng; CPU thấp ngay cả khi hàng đợi dài. S2 đã chứng minh: CPU policy 0 lần scale, p95 chờ 196 s, chi phí 44 421 so với 510 của queue policy.

## 5. GPU: loại nào, bao nhiêu, chia sẻ thế nào

- **Tesla T4 (sm_75, 16 GB, tensor core fp16):** đây là GPU đã đo ở S1; model 11 M tham số chỉ dùng vài trăm MB VRAM. GPU lớn hơn (A10, A100) chỉ thêm tiền, không thêm gì có ích ở λ này.
- **Số lượng:** 2 ở peak (N+1), 1 ban đêm, tối đa 4.
- **Dedicated, 1 GPU nguyên/pod:** T4 **không hỗ trợ MIG**. Có thể dùng time-slicing hoặc MPS để chia GPU, nhưng ở peak mình cần độ trễ ổn định cho diverter, nên để riêng. Tầng này chỉ dùng ~47% GPU ngay cả khi mất 1 replica.
- **Chia với team khác:** ban đêm (22:00–16:30) GPU gần như rảnh. Team OCR hóa đơn có thể chạy batch job trên cùng node pool. Quản lý bằng **Kueue**: ClusterQueue `gpu-t4` có 4 GPU; LocalQueue `sort` được ưu tiên cao và luôn giữ ≥ 1 GPU; LocalQueue `ocr-batch` mượn phần còn lại và bị preempt khi `sort` cần scale.
- **Stack:** node pool pin driver ≥ 580 (hỗ trợ CUDA 13.0 runtime trong wheel `+cu130`) và image build cho `sm_75` (xem [STACK.md](../s1/STACK.md): sai driver → "driver too old", sai kiến trúc → "no kernel image").

## 6. Manifest

| File | Nội dung |
|---|---|
| [manifests/classifier.yaml](manifests/classifier.yaml) | Deployment (2 replica, 1 T4/pod, rolling update `maxUnavailable: 0`), Service, PodDisruptionBudget. `readinessProbe /ready` chỉ trả 200 sau khi weights đã nạp **và** đã chạy xong 1 batch khởi động trên GPU; `startupProbe` cho tối đa 120 s |
| [manifests/classifier-autoscale.yaml](manifests/classifier-autoscale.yaml) | KEDA ScaledObject: scale theo số ảnh chờ trong stream `classify` (~1700/replica = X·ρ), scale-up nhanh, scale-down chậm (cooldown 120 s > cold start 60 s), cron giữ 2 replica 16:30–22:00 |
| [manifests/preprocess.yaml](manifests/preprocess.yaml) | Deployment 4 pod × 4 vCPU + KEDA ScaledObject theo stream `decode` |

## 7. Khi nó hỏng

| Tình huống (riêng của ứng dụng này) | Phát hiện | Phản ứng |
|---|---|---|
| **Ca đêm / camera bẩn:** ảnh tối hoặc mờ, model đoán sai một cách tự tin hoặc không chắc | Theo từng trạm: độ tin cậy top-1 trung bình và tỉ lệ dự đoán < 0.6, so với 7 ngày trước của chính trạm đó; cảnh báo khi tỉ lệ thấp > 2× trong 5 phút | Kiện độ tin cậy thấp đi máng tay thay vì đoán; báo trạm lau/chỉnh đèn camera; dashboard chỉ rõ camera nào |
| **Lệch tiền xử lý sau khi deploy:** resize/normalize trong image mới khác lúc train. S1 cho thấy resize trên GPU phải làm tròn giống PIL để agreement ≥ 98% | Shadow: 1% ảnh chạy thêm đường tham chiếu fp32; cảnh báo nếu agreement < 98% trong 10 phút (cùng phép kiểm như S1 bench) | Canary 5% trạm; tự rollback khi agreement hoặc tỉ lệ nhân viên sửa tay ở máng vượt ngưỡng |
| **Đợt sóng tối / 11.11 đến nhanh hơn cold start:** λ·T_cold = 120 000 ảnh | Độ sâu hàng đợi và tuổi của message cũ nhất trong stream `classify` (> 150 ms = nửa SLO). Không dùng CPU (S2: p95 196 s) | Scale theo hàng đợi, scale theo lịch từ 16:30, tồn đọng quá 1 phút → máng tay |
| **Node GPU bị thay với driver khác / image thiếu sm_75:** pod Running nhưng không Ready | readinessProbe fail, sự kiện CrashLoopBackOff, số replica ready < 2 | nodeSelector pin driver; build image với `TORCH_CUDA_ARCH_LIST` có 7.5; rollout `maxUnavailable: 0` nên replica cũ vẫn phục vụ |

## 8. Chi phí và phương án rẻ hơn

Giá: T4 = **$0.526/giờ** (AWS g4dn.xlarge on-demand); pod CPU 4 vCPU = **$0.17/giờ** (c5.xlarge).

| | Ngày ít tải | Ngày peak |
|---|---:|---:|
| GPU-giờ/ngày | 24 (1 replica) | 48 (2 replica) |
| Chi phí GPU/ngày | $12.62 | $25.25 |
| CPU-pod-giờ/ngày (ingest + preprocess, trung bình ~6 pod) | | 144 → $24.48 |
| **Tổng/ngày** | | **~$49.73** |
| **$ / 1000 ảnh** | | 49.73 / 57 600 = **$0.00086** |

Nhận xét: ở ứng dụng này **tầng CPU tốn ngang tầng GPU**. Tối ưu S1 (chuyển resize lên GPU, gửi uint8) đã giúp giảm số pod CPU; nếu vẫn để PIL resize trên CPU như baseline thì tầng preprocess cần nhiều pod hơn hẳn.

**Phương án rẻ hơn 1 · Spot instance cho GPU (~$0.16/giờ, rẻ ~70%):** tiết kiệm ~$17/ngày ở peak. Cái giá: node có thể bị thu hồi với 2 phút báo trước. Với N+1, mất 1 replica vẫn phục vụ được ở 47%; nhưng nếu mất cả 2 cùng lúc thì mọi kiện đi máng tay cho tới khi pod mới Ready (~60 s+). Chấp nhận được ban đêm, rủi ro ở đợt sóng tối → **spot ban đêm, on-demand 16:30–22:00**.

**Phương án rẻ hơn 2 · Suy luận tại trạm (edge, ví dụ một GPU nhúng ~$500/trạm):** 100 trạm = $50 000 trả trước, gần như không có chi phí GPU cloud và không phụ thuộc mạng. **Điểm hòa vốn:** $50 000 / ($25.25 GPU/ngày + phần CPU preprocess tiết kiệm được ~$24/ngày ≈ $49/ngày) ≈ **1000 ngày ≈ 2.8 năm**. Cái giá: 100 thiết bị phải cập nhật model, giám sát và sửa tại chỗ; failure mode 2 (lệch tiền xử lý) khó phát hiện hơn vì không có shadow tập trung. Với tải hiện tại, cloud rẻ hơn trong 2–3 năm đầu; khi số trạm hoặc số camera tăng thêm vài lần, edge mới đáng cân nhắc.
