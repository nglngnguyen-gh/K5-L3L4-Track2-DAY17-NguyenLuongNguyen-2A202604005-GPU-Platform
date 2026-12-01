# Báo cáo cá nhân · Lab 17

> **Khai báo dùng AI:** phần lớn code, phân tích, thiết kế **và cả báo cáo này** được soạn bằng Claude (Claude Code) theo yêu cầu của mình, vượt phạm vi RULES.md cho phép. Mình chịu trách nhiệm về lựa chọn này. Chi tiết phần nào do mình làm, phần nào do AI soạn ở [mục 6](#6-tự-đánh-giá).

## 1. Thông tin học viên

- Họ và tên: Nguyễn Lương Nguyên
- MSSV: 2A202604005
- Lớp: L3B
- Email: nglngnguyen@gmail.com
- Link repo bài nộp: https://github.com/nglngnguyen-gh/K5-L3L4-Track2-DAY17-NguyenLuongNguyen-2A202604005-GPU-Platform
- Ngày học Day17 theo lịch lớp: 1/12/2026
- Môi trường S1 và laptop S2:
  - S1: Google Colab, Tesla T4 (sm_75, 15 GB), driver 580.82.07, CUDA runtime 13.0, cuDNN 9.28, PyTorch 2.14.1+cu130, Python 3.13, 2 vCPU ([env.json](../../results/env.json)).
  - S2/S3: laptop Windows 11, Intel i5-10210U (4 lõi / 8 luồng), Python 3.15.2 có GIL ([local.json](../../results/local.json)).
- Nguồn S1: **số đo GPU thật của mình** trên Colab T4, không dùng fixture.

## 2. Tóm tắt cách làm

- **S1:** đo baseline và profile trước, gọi tên nút thắt rồi sửa từng thứ một:
  1. data: CPU resize bằng PIL từng ảnh → chuyển sang GPU (`gpu-preproc`);
  2. overhead phát kernel do batch 16 quá nhỏ → `batch`;
  3. compute fp32 → `amp`.

  Mỗi bước nút thắt dịch sang chỗ khác. Kết quả cuối: train ×4.42, infer ×12.63, agreement 0.9975.
- **S2:**
  - Ghi dự đoán và commit trước matrix.
  - Sửa `demo_spawn` (thiếu `if __name__ == "__main__"`), `run_processes` (lambda không pickle được), viết `run_async` (Semaphore + gather).
  - Đo scaling W1 và fit Amdahl.
  - Sửa shard: hash ổn định, chia theo `parcel_id`.
  - Viết `policy_queue` scale theo hàng đợi.
- **S3:** thiết kế scale cho đúng model ở S1 (phân loại ảnh kiện hàng LogiX-VN) lên 100 trạm, dùng số đo S1/S2 để sizing và chọn tín hiệu scale.
- **Checkpoint:** CP1–CP5 đều có đủ sản phẩm. `python run.py status` báo 14/14, `s3 check` 22/22, `grade` ước tính 67/67 phần script.
- **Giới hạn bằng chứng:**
  - Mỗi tag S1 chỉ đo 1 lần, nhiễu Colab khoảng 16% (mục 4).
  - p95 của tag `batch`/`amp` chỉ dựa trên 8 batch.
  - Số tải và giá ở S3 là giả định, không đo trên hệ thống thật.

## 3. Kết quả và bằng chứng

### S1 — GPU

- Phân tích: [STACK.md](../../submission/s1/STACK.md), [OPTIMISE.md](../../submission/s1/OPTIMISE.md). Kết quả export: [s1.json](../../results/s1.json), trỏ tới `bench_amp.json`.

| Tag | Commit code | Raw benchmark | Profile | Train img/s | Infer img/s | p95 | agreement |
|---|---|---|---|---:|---:|---:|---:|
| baseline | `ef63bf1` (starter) | [bench_baseline.json](../../results/s1/bench_baseline.json) | [summary](../../results/s1/profile_baseline_summary.json) | 726 | 1865 | 3.82 ms | 1.000 |
| gpu-preproc | `86282cf` | [bench_gpu-preproc.json](../../results/s1/bench_gpu-preproc.json) | [summary](../../results/s1/profile_gpu-preproc_summary.json) | 861 | 4233 | 4.54 ms | 0.994 |
| batch | `6b00538` | [bench_batch.json](../../results/s1/bench_batch.json) | [summary](../../results/s1/profile_batch_summary.json) | 1894 | 9691 | 24.6 ms | 0.9985 |
| **amp** (export) | `34f413f` | [bench_amp.json](../../results/s1/bench_amp.json) | [summary](../../results/s1/profile_amp_summary.json) | **3211** | **23548** | 9.19 ms | 0.9975 |

- Mỗi file bench có `pipeline_sha` khớp với commit code tương ứng.
- **Thay đổi không giúp ích:** `gpu-preproc` đối với **train**. Train tăng ×1.19 (726 → 861 img/s), nhưng cùng code baseline chạy 2 lần trên Colab đã cho 726 và 842 img/s, chênh khoảng 16%. Chờ dữ liệu chỉ chiếm 26.7% step train, nên gỡ hết thì trần cũng chỉ khoảng ×1.36. Nút thắt thật của train là overhead batch nhỏ: sau khi tăng batch, train tăng ×2.20. Chi tiết trong OPTIMISE.md.

### S2 — Cụm worker

- Dự đoán, phân tích, kết quả: [dự đoán ban đầu](../../submission/s2/predictions.yaml), [FINDINGS.md](../../submission/s2/FINDINGS.md), [s2.json](../../results/s2.json).
- Dự đoán commit ở **`17b7a9c`**, trước lần chạy matrix đầu tiên (`9de963e`). Không sửa sau khi đo; `predictions_sha` được ghi lại trong `matrix.json`.
- **Spawn:** `python run.py s2 spawn` báo "✓ demo_spawn ran cleanly" sau commit `bf57118`.
- **Matrix:** lần đầu được 8/12 ô (`9de963e`), sau khi sửa được 12/12 ô ([matrix.json](../../results/s2/matrix.json), `3078967`).
- **Scaling:** [scale_w1_processes.json](../../results/s2/scale_w1_processes.json): S(2/4/8) = 1.50 / 1.79 / 1.45. Amdahl s ≈ 0.39 (n ≤ 4) và 0.51 (cả 3 điểm).
- **Shard:** [shard.json](../../results/s2/shard.json).
  - Trước khi sửa: chỉ 341/6000 kiện được xử lý, mất 5659 kiện.
  - Sau khi sửa: đủ 6000 kiện, mỗi kiện đúng 1 lần, imbalance 1.02.
- **Policy:** [autoscale_cpu_sim.json](../../results/s2/autoscale_cpu_sim.json), [autoscale_queue_sim.json](../../results/s2/autoscale_queue_sim.json).
  - CPU: p95 chờ 196 s, chi phí 44 421, scale 0 lần.
  - Queue: p95 0 s, chi phí 510.
  - Trên seed công khai của grader, chi phí policy queue bằng ×0.50–0.95 so với policy tham chiếu.

### S3 — Thiết kế scale

- Thiết kế: [design.yaml](../../submission/s3/design.yaml), [DESIGN.md](../../submission/s3/DESIGN.md).
- Manifest:
  - [classifier.yaml](../../submission/s3/manifests/classifier.yaml): Deployment GPU + Service + PDB, readinessProbe chỉ đạt khi model đã nạp và chạy xong batch khởi động.
  - [classifier-autoscale.yaml](../../submission/s3/manifests/classifier-autoscale.yaml): KEDA theo hàng đợi + lịch.
  - [preprocess.yaml](../../submission/s3/manifests/preprocess.yaml).
- Ứng dụng: phân loại ảnh kiện hàng LogiX-VN cho 100 trạm, λ peak 2000 ảnh/s, SLO p95 300 ms.
- Tám câu hỏi nằm ở §1–§8 của DESIGN.md, theo đúng thứ tự.
- Không làm bonus.

## 4. Quyết định kỹ thuật

- **Sửa theo nút thắt đo được, không theo danh sách mẹo.**
  - Profile baseline: chờ dữ liệu 6.6 ms / tính 18.1 ms mỗi step. Với inference, GPU chỉ bận 3.39 ms trên tổng 8.58 ms mỗi batch. → Sửa data trước (`gpu-preproc`).
  - Profile sau đó: GPU chỉ bận khoảng 8 ms CUDA trong step 20.4 ms. → Tăng batch.
  - Khi phần tính đã chiếm chính → fp16.
- **Kiểm tra kết quả có đúng code không trước khi dùng số.** Lần chạy `gpu-preproc` đầu tiên có `pipeline_sha = 39106c29…`, trùng với baseline, nên mình loại kết quả đó và chạy lại.
- **S3 dùng X = 4233 img/s (batch 16), không dùng 23548 img/s (batch 256).** Ở peak, mỗi replica chỉ nhận khoảng 1000 ảnh/s. Muốn gom đủ batch 256 phải chờ khoảng 256 ms, gần hết SLO 300 ms.
- **Scale theo độ sâu hàng đợi, không theo CPU.** Bằng chứng là S2: worker IO bận 100% chỉ dùng 15% CPU.

**Con số mình bảo vệ trong vấn đáp: infer tăng ×2.27 ở tag `gpu-preproc`.**
- **Nguồn:** `infer.img_s` trong `bench_gpu-preproc.json` (4233) chia cho `bench_baseline.json` (1865). Đơn vị là ảnh/giây, đo trên toàn bộ vòng lặp infer gồm cả thời gian chờ loader.
- **Vì sao gần trần:** trần chỉ tính GPU là 16 ảnh / 3.39 ms ≈ 4720 ảnh/s, nên 4233 đã đạt khoảng 90%.
- **Khi điều kiện đổi:**
  - Máy có nhiều lõi CPU hơn, hoặc baseline dùng `NUM_WORKERS > 0`: baseline nhanh hơn, hệ số này nhỏ đi.
  - Ảnh lớn hơn, ví dụ resize lên 224: tiền xử lý trên CPU nặng hơn, hệ số lớn hơn.
  - Batch lớn hơn: phần GPU chiếm tỉ lệ lớn hơn, lợi ích của việc gỡ nút thắt data giảm dần.

## 5. Khó khăn và cách xử lý

| Lỗi / dấu hiệu | Xử lý | Kiểm tra lại |
|---|---|---|
| `s1 data` tải CIFAR-10 (170 MB) chỉ 70 kB/s, ước tính khoảng 30 phút | Tải song song nhiều kết nối bằng `aria2c` vào `data/raw/` (không sửa `prepare_data.py` vì FROZEN) | MD5 khớp, có `data/cifar10k.npz` |
| `results/s1.json` ban đầu có `"source": "bench_change-me.json"` vì notebook để tag mặc định | Không commit file đó; export lại ở cuối bằng tag `amp` | `s1.json` trỏ `bench_amp.json`, grade "exported from a real run" ✓ |
| Bench `gpu-preproc` lần 1 có cùng `pipeline_sha` với baseline: Colab chưa pull được code mới | `git pull` báo lỗi vì file kết quả chưa theo dõi trên Colab trùng với file đã commit; chuyển chúng ra `/content/backup_results` rồi pull | Lần chạy lại có `pipeline_sha = aa4fd28c…`, khớp với `86282cf` |
| Có lần commit đã bị push lên GitHub khi mình chưa cho phép | Đưa nhánh `main` trên GitHub về `86282cf`; các commit vẫn giữ ở máy rồi push lại sau | `origin/main` khớp với local |
| `s2 spawn` báo `BrokenProcessPool` | Process con `spawn` import lại module và tự tạo pool → đưa code tạo pool vào `if __name__ == "__main__"` | "✓ demo_spawn ran cleanly" |
| Matrix 8/12 ô | `run_processes` gửi `lambda` sang process con, pickle không gửi được → truyền thẳng `fn` cấp module; viết `run_async` | 12/12 ô |
| Shard mất 5659/6000 kiện | `hash()` của chuỗi được salt khác nhau trong mỗi process; chia theo kho thì lệch tải → dùng blake2b trên `parcel_id` | Đủ 6000 kiện, imbalance 1.02 |

## 6. Tự đánh giá

**Kết quả tự kiểm:** `status` 14/14; `s3 check` 22/22; `grade` ước tính **67/67** điểm script (S1 25, S2 30, S3 12). Đây chỉ là ước tính:
- Ngưỡng GPU của S1 chưa được hiệu chuẩn chính thức.
- Lượt chấm chính thức chạy thêm seed ẩn cho policy.
- 33 điểm TA (nội dung STACK/OPTIMISE/FINDINGS/DESIGN và vấn đáp) chưa chấm.

**Mục yếu:** p95 ở batch 256 chỉ có 8 mẫu; mỗi tag S1 chỉ đo 1 lần nên chưa có khoảng tin cậy; số tải và giá ở S3 là giả định.

**Công cụ AI: Claude (Claude Code, trong VS Code).**

Phần mình tự làm:
- Chạy mọi lệnh trên Colab: `check env`, `s1 data`, profile và bench cho từng tag. Mang kết quả về laptop.
- Xử lý lỗi `git pull` trên Colab.
- Viết phần chẩn đoán baseline trong OPTIMISE.md (dòng 3–8), sau khi được hướng dẫn cách đọc profile. Tự tính tỉ lệ chờ dữ liệu 26.7% và thời gian GPU 3.4 ms so với 8.6 ms mỗi batch.
- Sửa dòng "Trước → sau" của mục `gpu-preproc`.
- Chọn chủ đề S3.

Phần do Claude soạn (mình yêu cầu, đọc lại, và kiểm chứng bằng lệnh chạy thật):
- **Code:**
  - `lab/s1/pipeline.py`: cả 3 lượt `gpu-preproc`, `batch`, `amp`;
  - `lab/s2/demo_spawn.py`, `executors.py`, `shard.py`, `policy_queue` trong `policy.py`.
  - Mình chạy matrix lần đầu (`9de963e`). Các lần chạy sau (matrix, scale, shard, autoscale, export) do Claude chạy trên laptop của mình.
- **Phân tích:**
  - OPTIMISE.md: phần "Vì sao" và "Nút thắt tiếp theo" của `gpu-preproc`, toàn bộ các mục `batch`, `amp`, "không giúp gì", "Kết luận";
  - STACK.md;
  - `predictions.yaml` (soạn trước khi đo, không sửa sau);
  - FINDINGS.md.
- **S3:** toàn bộ `design.yaml`, DESIGN.md, 3 manifest.
- **Báo cáo này.**

Kiểm chứng: mọi số liệu trong các file trên đều lấy từ file JSON do lệnh tạo ra; Claude đối chiếu `pipeline_sha` của từng bench với commit code. Không có số nào được sửa tay.

## 7. Tài liệu tham khảo

- Repo đề bài: [VinUni-AI20k/K5-L3L4-Track2-Day17-GPU-Platform](https://github.com/VinUni-AI20k/K5-L3L4-Track2-Day17-GPU-Platform), gồm code starter, bench, simulator, checker, docs.
- Dữ liệu: CIFAR-10 (Krizhevsky, 2009), tải qua `torchvision.datasets.CIFAR10`.
- PyTorch: tài liệu `torch.autocast` / `torch.amp.GradScaler` (AMP), `torch.profiler`.
- Python: `concurrent.futures`, `multiprocessing` (start method `spawn`, yêu cầu pickle), `asyncio.Semaphore`, `hashlib.blake2b`.
- KEDA ScaledObject (trigger `redis-streams`, `cron`) cho manifest S3.
- Giá tham khảo S3: AWS EC2 g4dn.xlarge và c5.xlarge on-demand (giả định, ghi trong DESIGN.md §8).
