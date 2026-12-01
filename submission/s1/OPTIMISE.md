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
- Vì sao *(phần này do Claude soạn, đã khai trong báo cáo cá nhân)*:
  - CPU giờ chỉ cắt mảng uint8 có sẵn thành batch, không còn chạy PIL resize/ToTensor/Normalize cho từng ảnh trong tiến trình chính, nên chờ dữ liệu giảm 6.6 → 0.3 ms/step.
  - Resize + normalize chạy trên GPU một lần cho cả batch 16 ảnh (~197k điểm ảnh tính song song), thay vì 4 lời gọi Python × 16 ảnh trên 1 lõi CPU; phần việc thêm cho GPU chỉ làm move+compute tăng 18.1 → 20.4 ms/step.
  - Dữ liệu qua PCIe nhỏ hơn 16×: mỗi ảnh 3 KB (uint8 32×32×3) thay vì 49 KB (float32 64×64×3).
  - Infer tăng ×2.27 vì ở baseline ~60% thời gian GPU không tính (chờ chuẩn bị ảnh + truyền); 4233 img/s đã gần trần ~4720 img/s (16 ảnh / 3.39 ms). Train chỉ ×1.19, nằm trong độ nhiễu của Colab: cùng code baseline đo hai lần được 726 và 842 img/s (chênh ~16%), nên chưa kết luận được train nhanh hơn nhờ thay đổi này.
  - p50 gần như không đổi (3.39 → 3.27 ms) nhưng p95 tăng 3.82 → 4.54 ms (batch chậm nhất 5.12 ms): latency mỗi batch giờ gồm cả resize trên GPU, và vài batch bị giật; đổi lại throughput tăng mạnh vì không còn chờ CPU.
- Nút thắt tiếp theo: profile gpu-preproc cho thấy GPU chỉ bận ~8.0 ms CUDA/step (281 ms / 35 step) trong một step 20.4 ms, trong khi CPU mất ~22 ms/step để phát lệnh (700 lần gọi conv cho 35 step, batch 16). Nghi ngờ nút thắt mới là **overhead phát kernel do batch quá nhỏ** (GPU chờ CPU launch), không phải sức tính của GPU.

## <tag không giúp gì>
...

## Kết luận
- Tag chọn export và lý do