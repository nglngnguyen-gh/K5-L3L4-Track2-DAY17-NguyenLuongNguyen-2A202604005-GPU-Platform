# OPTIMISE · S1

## baseline
- Profile: chờ dữ liệu 6.6 ms / tính 18.1 ms mỗi step
- Nút thắt mình thấy: **data**. CPU chuẩn bị ảnh không kịp, GPU phải chờ.
- Bằng chứng (train, profile_baseline_summary.json): chờ dữ liệu chiếm 26.7% mỗi step.
- Bằng chứng (infer, bench_baseline.json): GPU chỉ cần 3.4 ms/batch nhưng thực tế mỗi batch mất 8.6 ms, khoảng 60% thời gian không phải GPU tính, chủ yếu là chuẩn bị ảnh và truyền dữ liệu.
- Nguyên nhân: CPU resize + chuẩn hóa bằng PIL do tiến trình Python chính, chạy trên CPU làm khi NUM_WORKERS = 0. Tăng NUM_WORKERS cũng không đủ vì chỉ có tối đa 2 lõi để chia việc

## gpu-preproc
- Nút thắt (trước khi sửa): chờ dữ liệu 6.6 ms/step, và khoảng 60% thời gian inference GPU không tính
- Đổi gì: CPU giờ chỉ chuyền ảnh gốc 32×32 sang. GPU tự phóng to và chuẩn hóa cả 16 ảnh cùng lúc.
- Trước → sau: train 726 → 861 img/s, infer 1865 → 4233 img/s, p95 3.82 → 4.54 ms, agreement 1.000 → 0.994, hệ số tăng tốc (×1.19 cho train, ×2.27 cho infer), chờ dữ liệu 6.6 → 0.3 ms, và loss 1.871 → 1.810.
- Vì sao:
  - CPU giờ chỉ cắt mảng uint8 có sẵn thành batch, không còn chạy PIL resize/ToTensor/Normalize cho từng ảnh trong tiến trình chính, nên chờ dữ liệu giảm 6.6 → 0.3 ms/step.
  - Resize + normalize chạy trên GPU một lần cho cả batch 16 ảnh (~197k điểm ảnh tính song song), thay vì 4 lời gọi Python × 16 ảnh trên 1 lõi CPU; phần việc thêm cho GPU chỉ làm move+compute tăng 18.1 → 20.4 ms/step.
  - Dữ liệu qua PCIe nhỏ hơn 16×: mỗi ảnh 3 KB (uint8 32×32×3) thay vì 49 KB (float32 64×64×3).
  - Infer tăng ×2.27 vì ở baseline ~60% thời gian GPU không tính (chờ chuẩn bị ảnh + truyền); 4233 img/s đã gần trần ~4720 img/s (16 ảnh / 3.39 ms). Train chỉ ×1.19, nằm trong độ nhiễu của Colab: cùng code baseline đo hai lần được 726 và 842 img/s (chênh ~16%), nên chưa kết luận được train nhanh hơn nhờ thay đổi này.
  - p50 gần như không đổi (3.39 → 3.27 ms) nhưng p95 tăng 3.82 → 4.54 ms (batch chậm nhất 5.12 ms): latency mỗi batch giờ gồm cả resize trên GPU, và vài batch bị giật; đổi lại throughput tăng mạnh vì không còn chờ CPU.
- Nút thắt tiếp theo: profile gpu-preproc cho thấy GPU chỉ bận ~8.0 ms CUDA/step (281 ms / 35 step) trong một step 20.4 ms, trong khi CPU mất ~22 ms/step để phát lệnh (700 lần gọi conv cho 35 step, batch 16). Nghi ngờ nút thắt mới là **overhead phát kernel do batch quá nhỏ** (GPU chờ CPU launch), không phải sức tính của GPU.

## batch
- Nút thắt (trước khi sửa): overhead phát kernel do batch 16 quá nhỏ: GPU chỉ bận ~8.0 ms trong step 20.4 ms (profile_gpu-preproc_summary.json + bảng profiler).
- Đổi gì: `BATCH_SIZE` 16 → 64 (train), `INFER_BATCH` 16 → 256 (infer). Giữ nguyên lr = 0.05 và mọi thứ khác.
- Trước → sau (bench_gpu-preproc.json → bench_batch.json, profile_*_summary.json):
  - train 861 → 1894 img/s (×2.20; ×2.61 so với baseline) · epoch 11.6 → 5.3 s · steps 625 → 157 · loss_tail 1.810 → 1.640
  - infer 4233 → 9691 img/s (×2.29; ×5.20 so với baseline) · p50 3.27 → 24.0 ms/batch · p95 4.54 → 24.6 ms/batch · agreement 0.994 → 0.9985
  - profile: chờ dữ liệu 0.3 → 1.0 ms/step · move+compute 20.4 → 31.4 ms/step, tức 1.28 → 0.49 ms/ảnh (×2.6)
- Vì sao:
  - Mỗi step dù 16 hay 64 ảnh đều phải phát cùng số kernel (conv, BN, optimizer…), nên chi phí CPU phát lệnh được chia cho nhiều ảnh hơn: step lớn gấp 4 lần ảnh nhưng chỉ lâu hơn ~1.5 lần (20.4 → 31.4 ms). Train tăng ×2.2, vượt xa mức nhiễu ~16% của Colab, nên lần này kết luận được là có tác dụng.
  - Infer batch 256 cho GPU đủ việc để lấp đầy các lõi; số batch giảm 125 → 8, ít lần gọi Python/kernel hơn.
  - Loss tốt hơn dù chỉ 157 lần cập nhật (so với 625): batch 64 cho gradient ít nhiễu hơn, nên lr 0.05 ổn định hơn (baseline có những step đầu loss nhảy lên ~10).
  - Đánh đổi: latency mỗi batch tăng 4.54 → 24.6 ms vì phải xử lý 256 ảnh một lần. Throughput tăng, độ trễ tăng; với SLO 200 ms thì vẫn trong ngưỡng. Lưu ý p95 ở lượt này kém tin cậy: 2000 ảnh / 256 chỉ được 8 batch, ít hơn 20 mẫu nên bench lấy max làm p95.
- Nút thắt tiếp theo: profile batch cho thấy chờ dữ liệu chỉ 1.0 ms còn tính 31.4 ms/step, nên GPU tính toán giờ là phần chính. Model vẫn chạy fp32, trong khi T4 có tensor core fp16 → thử AMP fp16 (autocast + GradScaler).

## amp
- Nút thắt (trước khi sửa): sau batch, tính toán chiếm chính (profile batch: chờ dữ liệu 1.0 ms, tính 31.4 ms/step) trong khi model vẫn chạy fp32, chưa dùng tensor core fp16 của T4.
- Đổi gì: train chạy forward/backward trong `torch.autocast(fp16)` + `GradScaler`; infer chạy `infer_step` trong autocast fp16. Weights/optimizer vẫn fp32, tiền xử lý vẫn fp32. Batch, workers giữ nguyên.
- Trước → sau (bench_batch.json → bench_amp.json):
  - train 1894 → 3211 img/s (×1.70; ×4.42 so với baseline) · epoch 5.3 → 3.1 s · loss_tail 1.640 → 1.682
  - infer 9691 → 23548 img/s (×2.43; ×12.6 so với baseline) · p50 24.0 → 8.6 ms/batch · p95 24.6 → 9.2 ms/batch · agreement 0.9985 → 0.9975
  - profile: chờ 1.0 → 1.4 ms, tính 31.4 → 32.8 ms/step (gần như không đổi)
- Vì sao:
  - T4 (sm_75) có tensor core cho fp16; conv/matmul trong autocast chạy fp16 nên phần tính (đã là nút thắt) nhanh hơn ~1.7–2.4×, vượt xa độ nhiễu ~16%.
  - Lần đầu tiên latency cũng giảm (24.6 → 9.2 ms/batch): mỗi batch thực sự tính nhanh hơn, không phải gom thêm ảnh như lượt batch.
  - Profile không đổi là đúng: vòng lặp profile của bench luôn chạy bước fp32 baseline (bench.py ghi chú "uses the baseline step (fp32)"), nên nó không thấy tác dụng AMP; phải dùng số của bench.
  - Loss tăng nhẹ 1.640 → 1.682 (+2.6%): sai số làm tròn fp16 và/hoặc nhiễu giữa các lần chạy; vẫn tốt hơn baseline 1.871 và trong ngưỡng loss guard (≤ 1.15 × baseline = 2.15). Agreement 0.9975 ≥ 0.98.

## gpu-preproc với train (thay đổi không giúp gì)
- Thay đổi: gpu-preproc (xem mục trên), xét riêng phần **train**.
- Số đo: train 726 → 861 img/s (×1.19), trong khi cùng code baseline chạy hai lần trên Colab đã cho 726 và 842 img/s (chênh ~16%). Mức tăng ×1.19 nằm trong độ nhiễu, nên **không chứng minh được** thay đổi này giúp train.
- Vì sao không giúp: ở train, chờ dữ liệu chỉ chiếm 26.7% step (6.6 / 24.7 ms); gỡ hết phần này thì trần tối đa chỉ ~×1.36, và phần tính còn tăng 18.1 → 20.4 ms vì resize chuyển sang GPU. Nút thắt thật của train lúc đó là overhead phát kernel do batch 16 — đúng như lượt batch sau đó cho thấy (×2.20). Ngược lại với infer, nơi ~60% thời gian là chờ, nên cùng thay đổi cho ×2.27.
- Bài học: sửa đúng nút thắt của phần này không đảm bảo giúp phần khác; phải đo riêng train và infer, và so với độ nhiễu trước khi kết luận.

## Kết luận
- Export tag **amp**: nhanh nhất cả train (3211 img/s, ×4.42) và infer (23548 img/s, ×12.6), latency thấp hơn batch (p95 9.2 ms/batch 256), agreement 0.9975, loss 1.682 tốt hơn baseline.
- Thứ tự sửa theo nút thắt: data (gpu-preproc) → overhead launch (batch) → compute (amp). Mỗi bước nút thắt dịch chuyển sang chỗ khác.
- Số chuyển sang S2/S3 (results/s1.json): X_gpu = 23548 img/s ở batch 256, p95 9.2 ms/batch, T_cold = 0.20 s (load weights + prepare + batch đầu, không dùng torch.compile).