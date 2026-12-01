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
 + Vì sao chờ dữ liệu giảm: CPU giờ chỉ làm  cho mỗi ảnh, không còn ___ nữa, nên chờ dữ liệu giảm từ ___ ms xuống ___ ms.
 + Gọi theo cả batch thay vì gọi từng ảnh
 + Dữ liệu gửi qua PCIe nhỏ hơn 16 lần

## <tag không giúp gì>
...

## Kết luận
- Tag chọn export và lý do