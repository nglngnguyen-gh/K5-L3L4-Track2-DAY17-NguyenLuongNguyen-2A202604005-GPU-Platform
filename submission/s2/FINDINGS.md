# FINDINGS · S2

Máy đo: laptop Intel i5-10210U (4 lõi vật lý / 8 luồng, CPU U-series 15 W), Windows 11, Python 3.15.2 **có GIL**, start method `spawn`.
Dự đoán: `submission/s2/predictions.yaml` (commit `17b7a9c`, trước khi chạy matrix). Số đo: `results/s2/matrix.json` (lần chạy sau khi sửa, n = 8 workers), `scale_w1_processes.json`, `autoscale_*_sim.json`.

## 1. Dự đoán so với số đo (speed-up so với tuần tự, n = 8)

| Ô | Dự đoán | Đo được | Thời gian (s) | Đúng/sai |
|---|---:|---:|---:|---|
| W1 threads | 0.95 | 1.09 | 2.88 (tuần tự 3.13) | ≈ đúng |
| W1 processes | 3.5 | **1.47** | 2.12 | **sai** |
| W1 async | 1.0 | 1.02 | 3.06 | đúng |
| W2 threads | 3.5 | **2.14** | 2.74 (tuần tự 5.88) | **sai** |
| W2 processes | 3.3 | **1.41** | 4.17 | **sai** |
| W2 async | 1.0 | **0.81** | 7.30 | sai nhẹ |
| W3 threads | 7.5 | 7.78 | 0.93 (tuần tự 7.26) | đúng |
| W3 processes | 4.0 | 3.94 | 1.84 | đúng |
| W3 async | 7.8 | 7.36 | 0.99 | ≈ đúng |

Lần chạy matrix đầu tiên (commit `9de963e`) chỉ có 8/12 ô: ba ô `processes` lỗi vì `run_processes` gửi một `lambda` sang process con (pickle không gửi được lambda), và `w3/async` lỗi vì `run_async` chưa viết. Sau khi sửa (`executors.py`), matrix đủ 12/12 ô.

**Các ô đoán đúng và vì sao:**
- **W1 threads / async ≈ 1:** W1 là Python thuần, giữ GIL suốt, nên 8 thread vẫn chạy lần lượt; async chạy hàm CPU trong coroutine nên không có gì xen kẽ.
- **W3 threads 7.78× / async 7.36×:** W3 là chờ mạng 60 ms, không tốn CPU; 96 yêu cầu tuần tự ≈ 96 × 75 ms ≈ 7.3 s, với 8 yêu cầu chồng nhau còn ~12 lượt ≈ 0.9 s. Async thấp hơn thread một chút vì mỗi task mở kết nối mới qua event loop của Windows (Proactor).
- **W3 processes 3.94×:** cùng 8 yêu cầu song song như thread, nhưng tổng việc chỉ ~0.9 s nên chi phí khởi động 8 process `spawn` (~0.9 s) chiếm khoảng nửa thời gian.

**Các ô đoán sai và vì sao:**
- **W1 processes 1.47× (đoán 3.5×) — sai nhiều nhất.** Mình đã tính GIL riêng và 4 lõi thật, nhưng đánh giá thấp chi phí cố định: tổng việc chỉ 3.1 s, trong khi trên Windows mỗi process `spawn` phải khởi động Python mới và import lại module. Thêm nữa, CPU laptop 15 W hạ xung mạnh khi cả 4 lõi cùng chạy (turbo 1 lõi cao hơn nhiều so với turbo đủ lõi), nên mỗi lõi chạy chậm hơn lúc chạy tuần tự. Đường scaling (mục 2) cho thấy n = 8 còn chậm hơn n = 4.
- **W2 threads 2.14× (đoán 3.5×).** Đúng là `hashlib` nhả GIL nên thread chạy song song thật (2.14× > 1, khác hẳn W1), nhưng sha256 trên CPU này không có lệnh SHA chuyên dụng, nặng ALU, nên Hyper-Threading gần như không giúp và 4 lõi bị hạ xung khi cùng chạy. Thực tế chỉ được khoảng một nửa số lõi vật lý.
- **W2 processes 1.41× (đoán 3.3×).** Cùng lý do hạ xung như W2 threads, cộng chi phí `spawn` 8 process; mỗi process con còn phải tạo lại khối dữ liệu 1 MB khi import `workloads`. Thread không trả chi phí này, nên với việc đã nhả GIL thì thread thắng process.
- **W2 async 0.81× (đoán 1.0×).** Async không thể nhanh hơn với việc CPU, nhưng chậm hơn tuần tự 19% thì không do code (chỉ thêm một lớp coroutine). Nhiều khả năng do nhiệt: ô async đo ngay sau ô processes, lúc CPU đã nóng và hạ xung. Cùng code W1 tuần tự đo hai lần đã cho 3.41 s và 3.13 s, nên nhiễu đo trên laptop này khoảng ±10–20%.

**Bài học:** GIL quyết định *có song song được hay không* (W1 threads ≈ 1, W2 threads > 1), còn *song song được bao nhiêu* do phần cứng thật quyết định: số lõi vật lý, xung nhịp khi tải đủ lõi, và chi phí khởi động process so với tổng lượng việc.

## 2. Amdahl cho W1 processes

Số đo (`scale_w1_processes.json`):

| n | thời gian (s) | S(n) | hiệu suất S/n |
|---:|---:|---:|---:|
| 1 | 3.32 | 1.00 | 100% |
| 2 | 2.21 | 1.50 | 75% |
| 4 | 1.85 | 1.79 | 45% |
| 8 | 2.29 | 1.45 | 18% |

Fit `S(n) = 1 / (s + (1−s)/n)` bằng bình phương tối thiểu trên dạng tuyến tính `1/S − 1/n = s·(1 − 1/n)`:
- dùng n = 2, 4, 8: **s ≈ 0.51**
- chỉ dùng n = 2, 4 (trong số lõi vật lý): **s ≈ 0.39**

Ý nghĩa: theo Amdahl, khoảng 40–50% thời gian không song song được, nên speed-up tối đa chỉ `1/s` ≈ 2–2.6× dù có bao nhiêu process. Nhưng W1 bản thân gần như song song hoàn toàn (16 task độc lập, không chia sẻ gì), nên phần "nối tiếp" này **không nằm trong thuật toán** mà là:
- chi phí cố định của `spawn` trên Windows: mỗi process khởi động Python mới và import lại module, so với tổng việc chỉ ~3.3 s;
- chỉ có 4 lõi vật lý: n = 8 dùng Hyper-Threading, gần như vô ích với vòng lặp Python thuần;
- CPU hạ xung khi nhiều lõi cùng chạy.

Amdahl giả định phần nối tiếp cố định nên S(n) chỉ tăng dần; số đo **giảm** từ n = 4 sang n = 8 cho thấy có chi phí **tăng theo n** (khởi động thêm process, tranh lõi), mà mô hình Amdahl không biểu diễn được. Vì vậy s = 0.39 (n ≤ 4) phản ánh sát hơn phần không song song được; s = 0.51 bị kéo lên bởi điểm n = 8. Với việc nặng hơn (nhiều task hơn hoặc task lâu hơn), chi phí spawn được chia nhỏ và s sẽ giảm.

## 3. Autoscaler: policy A (cpu) và policy B (queue)

Cùng điều kiện: trace seed 1717 (sinh từ MSSV), `T_cold` = 0.20 s từ `results/s1.json`, 2235 task, mô phỏng `sim.py`.

| | A · cpu (kiểu HPA) | B · queue (của mình) |
|---|---:|---:|
| p95 thời gian chờ | **196 s** | **0 s** |
| Tỉ lệ task chờ quá SLO 2 s | 95.7% | 0% |
| Worker-giây | 282 | 510 |
| Task-giây trễ quá SLO | 220 693 | 0 |
| **Chi phí** (worker-giây + 0.2 × task-giây trễ) | **44 421** | **510** |
| Số lần đổi quy mô | 0 | 13 |

**Vì sao policy CPU thất bại:** việc của worker là IO-bound; một worker bận 100% chỉ dùng ~15% CPU (`CPU_PER_BUSY = 0.15`). Với mục tiêu 60% CPU, tỉ lệ `cpu / target` không bao giờ vượt 0.25, nên HPA luôn tính ra 1 worker và **không scale lần nào** (0 lần đổi) trong khi hàng đợi dồn lên hàng trăm task. Policy CPU tiết kiệm worker-giây (282 so với 510) nhưng gần như mọi khách đều chờ quá SLO, nên chi phí cao gấp ~87 lần.

**Policy queue làm gì:** mỗi 5 s, nó
1. ước lượng tốc độ đến `λ` = task phục vụ mỗi giây + thay đổi hàng đợi / 5 s (lấy max với giá trị làm mượt để phản ứng nhanh khi tải tăng);
2. cần `λ × 1.3 / capacity` worker để theo kịp (30% dự phòng cho nhiễu Poisson);
3. cộng thêm số worker để xả hàng đợi trong nửa cold start: `waiting / (capacity × max(5 s, 0.5·T_cold))`;
4. coi số mong muốn là **tổng ready + starting**, nên worker đang khởi động không bị đặt hàng hai lần;
5. chỉ giảm worker xuống mức đề xuất cao nhất trong `max(10 s, T_cold)` gần nhất, để không phải trả lại cold start khi tải quay lên.

**Đánh đổi:** B tốn thêm 228 worker-giây (+81%) để đổi lấy 0 task trễ. Với `T_cold` chỉ 0.2 s (model nhỏ, không compile), scale lên gần như tức thì. Grader replay với `T_cold` 10–40 s; trên các seed công khai, chi phí của B bằng ×0.50–0.95 so với policy tham chiếu của giảng viên (`python run.py grade`). Khi `T_cold` lớn, phần "xả backlog trong nửa cold start" và cửa sổ scale-down dài hơn mới phát huy tác dụng: worker gọi thêm chỉ giúp sau `T_cold`, nên phải gọi sớm và giữ lâu hơn.
