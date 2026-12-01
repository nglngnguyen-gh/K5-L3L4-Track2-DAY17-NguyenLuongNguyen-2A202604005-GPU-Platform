# OPTIMISE · S1

## baseline
- Profile: chờ dữ liệu 6.6 ms / tính 18.1 ms mỗi step
- Nút thắt mình thấy: **data**. CPU chuẩn bị ảnh không kịp, GPU phải chờ.
- Bằng chứng (train, profile_baseline_summary.json): chờ dữ liệu chiếm 26.7% mỗi step.
- Bằng chứng (infer, bench_baseline.json): GPU chỉ cần 3.4 ms/batch nhưng thực tế mỗi batch mất 8.6 ms, khoảng 60% thời gian không phải GPU tính, chủ yếu là chuẩn bị ảnh và truyền dữ liệu.
- Nguyên nhân: CPU resize + chuẩn hóa bằng PIL do tiến trình Python chính, chạy trên CPU làm khi NUM_WORKERS = 0. Tăng NUM_WORKERS cũng không đủ vì chỉ có tối đa 2 lõi để chia việc

## gpu-preproc
- Nút thắt (trước khi sửa): ...
- Đổi gì: ...
- Trước → sau: train ... → ... img/s · infer ... → ... img/s · p95 ... · agreement ...
- Vì sao: ...

## <tag không giúp gì>
...

## Kết luận
- Tag chọn export và lý do