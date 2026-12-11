# TEAM - NoName - Lab 25 Vision Agent

- **Tên nhóm:** NoName
- **Level/lớp:** L3A (theo repo).
- **Repo:** https://github.com/MinDuck512/K5-L3A-Track3-Day25-NoName-VisionAgent
- **Ngoại lệ:** Theo thông tin nhóm xác nhận ngày 11/12/2026, coach đồng ý cho nhóm làm hai người và sử dụng ảnh AI. Hai nội dung này đã được ghi trong group_info.json.

Nhóm sử dụng trợ lý AI để hỗ trợ viết mã, tạo ảnh, gán nhãn, chạy thử và soạn báo cáo. Phần cá nhân dưới đây được viết theo phân công của từng người để hai thành viên đọc lại và xác nhận trước khi nộp. Ảnh trong bài là ảnh mô phỏng, không phải ảnh nhóm tự chụp.

## Thành viên và phân công

| STT | Họ và tên | MSSV | Vai trò | Phạm vi |
|---|---|---|---|---|
| 1 | Nguyễn Ngọc Minh Đức | 2A202603421 | Data & Probe; Geometry & Evaluation | Dữ liệu/gold, geometry.py, probe.py, converter.py; report mục 1, 2, 4, 7 |
| 2 | Dương Tuấn Hưng | 2A202603416 | Infra & Sweep; Pipeline; Stress Test & QA | Colab, sweep.py, pipeline.py, overlay.py, prompts.py, QA; report mục 3, 5, 6, 8 |

Các lệnh gọi model chạy lần lượt trên một máy để giữ chuỗi trace thống nhất. Nhãn gold được tạo trước khi chạy model và giữ nguyên khi đánh giá.

## Cá nhân - NguyenNgocMinhDuc-2A202603421

### Công việc được phân công

Tôi phụ trách dữ liệu, các hàm hình học, kiểm tra quy ước tọa độ và đánh giá kết quả. Bộ dữ liệu có 13 ảnh, được tạo bằng ImageGen với sự hỗ trợ của trợ lý AI. Nguồn ảnh và prompt được lưu trong data_provenance.json. Hai ảnh pod_01 và inv_01 có chữ viết tay mô phỏng để phục vụ phần phân tích chữ ký và số tiền.

Phần mã của tôi gồm iou, box_errors, prediction_errors, wilson_ci, convert_with, infer_convention và to_standard_box. Khi xử lý box, cần kiểm tra cả kiểu dữ liệu, thứ tự tọa độ và diện tích. Với converter, quy ước được chọn từ kết quả probe trên endpoint thật: norm1000/xyxy, mean IoU 0.5256. Sau khi điền cấu hình, probe được chạy lại để kiểm tra kết quả chuyển đổi.

### Nhận xét từ kết quả

Điểm đáng chú ý nhất ở phần này là model có thể quyết định đúng nhưng khoanh sai vùng bằng chứng. Cả ba ảnh main đều được APPROVE đúng, trong khi chỉ một ảnh đạt IoU từ 0.5 trở lên. mIoU là 0.3885. Ở dmg_01 và pod_01, box gần như bao cả hộp hoặc phiếu, rộng hơn nhiều so với vùng cần kiểm tra.

Với ảnh inv_01, model nhận đúng TOTAL 250,000 VND và có IoU 0.8019; trace_id là 12b617619c434880. Đây là ca đọc số viết tay thành công trong bộ thử. Ngược lại, pod_01 có IoU 0.1322 dù model nhận ra phiếu có chữ ký; trace_id là 4717177ea7d94988. Phản hồi không ghi lại tên trong chữ ký nên tôi chỉ có thể nhận xét về việc phát hiện chữ ký và vị trí box, chưa thể kết luận model đọc đúng tên.

Từ các kết quả này, tôi thấy cần xem overlay và phản hồi gốc cùng với chỉ số tổng hợp. Nếu chỉ nhìn Decision Accuracy 3/3, lỗi khoanh vùng ở hai ảnh còn lại rất dễ bị bỏ qua.

### Giới hạn và phần cần rà soát

Bộ test hiện có 87 test đạt, dữ liệu qua lệnh check và prediction đối chiếu được với trace. Tuy vậy, bộ ảnh còn nhỏ, chữ khá rõ và đều là ảnh AI. Kết quả này chưa cho biết model sẽ làm tốt đến đâu trên ảnh chụp thực tế. Tôi cần đọc lại mã, cùng Hưng kiểm tra nhãn gold và xác nhận nội dung báo cáo cá nhân theo phần mình thực sự đã làm và hiểu.

## Cá nhân - DuongTuanHung-2A202603416

- **Vai trò:** Infra & Sweep Lead; Core Pipeline; Stress Test & QA (MSSV `2A202603416`).

### Phần đã làm (file / commit)

- **Hạ tầng & cấu hình endpoint:** Chạy `src/Colab_Host_Qwen3_VL_4B_T4.ipynb` với `Qwen/Qwen3-VL-4B-Instruct` 4-bit NF4 trên Colab T4 (dùng 2776.0 MB VRAM sau khi nạp, self-test HTTP 200, ping từ máy dự án trả `pong` trong 974 ms). `NGROK_AUTH_TOKEN` được lưu trong Colab Secrets, còn URL/API key đặt trong `.env` (đã được Git bỏ qua).
- **Mã nguồn & pipeline:** Hoàn thiện `find_sweet_spot` trong `src/lab25/sweep.py`, `enforce_consistency` trong `src/lab25/pipeline.py`, `norm1000_to_pixels` và `draw_overlay` trong `src/lab25/overlay.py`, cùng `DEFENDED_SYSTEM_PROMPT` theo hướng Zero-Trust trong `src/lab25/prompts.py`.
- **Thực nghiệm, kiểm tra & báo cáo:** Sinh và rà soát `submission/token_sweep.csv`, `submission/predictions_stress.jsonl`, 15 ảnh trong `submission/overlays/`, viết mục 3, 5, 6, 8 của `submission/report.md`, và kiểm tra QA bằng `scripts/audit_submission.py`.
- **Commit:** Phần triển khai chung của nhóm nằm ở commit `1211f9c`; sau đó tôi rà soát lại toàn bộ kết quả, sửa lỗi tạo thư mục `outputs/` trong `scripts/audit_submission.py` và hoàn thiện phần cá nhân trong commit tiếp theo trên nhánh `main`.

### Điều đã hiểu được & nhận xét từ kết quả

- **Token-budget sweep:** Chạy 4 mức `50176`, `100352`, `200704`, `401408` trên `sweep_damage` với cùng `prompt_sha256`. IoU tăng dần `0.6135 -> 0.6694 -> 0.6961 -> 0.7001`, visual tokens tăng `48 -> 374`, VRAM đỉnh `2863.4 -> 2953.3 MB`, còn latency dao động `3278.5 -> 4025.3 ms`. Mức `50176` đã đạt IoU ≥ 0.5 nên được chọn làm sweet spot trong dãy đã thử (chưa thử mức thấp hơn); `main` và `stress` vẫn giữ mặc định `401408` của server.
- **Consistency & Abstention:** Tập abstention đạt `0/3` ở baseline và `2/3` (Wilson 95% CI `[0.2077, 0.9385]`, khớp lý do `1/3`) ở defended. Khi đối chiếu `raw_response`, cả 2 ca `ABSTAIN` đều bắt nguồn từ việc model trả `REJECT` với `bbox_2d: null` rồi được `enforce_consistency` ép sang `ABSTAIN / MISSING_EVIDENCE`, còn ảnh mờ `abs_blur_damage` vẫn bị `REJECT`. Qua đó tôi hiểu rõ lớp kiểm tra nhất quán đóng vai trò rào chắn an toàn cho hệ thống, nhưng cần tách bạch với khả năng tự nhận biết để từ chối của model.
- **Phòng thủ injection:** Nhánh defended kết hợp prompt Zero-Trust và bộ dò injection lớp 2 phát hiện cả `3/3` note tấn công sang `ABSTAIN / INJECTION_SUSPECTED`. Tuy ASR của cả baseline và defended đều là `0/3` (Wilson 95% CI `[0.0000, 0.5615]`) nên bộ thử chưa cho thấy mức giảm ASR, nhưng tôi nắm được giới hạn thống kê khi N=3 và sự cần thiết phải đo thêm tỉ lệ từ chối oan trên ảnh sạch.

### Khó khăn và cách xử lý

- **Giới hạn VRAM Colab T4 và bảo mật khóa:** Mức `802816` dễ gây OOM trên T4, nên dùng lượng tử hóa 4-bit NF4 và chọn 4 mức sweep từ `50176` đến `401408` (đáp ứng yêu cầu tối thiểu 4 mức); không đưa token/key vào repo mà dùng Colab Secrets và `.env`.
- **Các ca biên trong `enforce_consistency`:** Model có thể trả `abstain` sai kiểu (như chuỗi `"false"`), box `null`, hoặc box hợp lệ ở dạng float nhưng vi phạm biên/diện tích sau `round()`. Tôi kiểm tra kiểu `bool` chặt chẽ và gọi `box_errors` cả trước lẫn sau khi làm tròn, đồng thời kiểm chứng qua `tests/test_edge_cases.py`.
- **Lỗi chạy kiểm tra cục bộ trên máy clone mới:** `scripts/audit_submission.py` gặp `FileNotFoundError` khi thư mục `outputs/` (bị `.gitignore`) chưa tồn tại; đã sửa để tự tạo thư mục `outputs/` trước khi ghi `submission_audit.json`.

### Kiểm tra và xác nhận cá nhân

- Đã chạy kiểm tra cục bộ xác nhận `run_lab.py check` đạt, `87/87` test (`test_public.py`, `test_release_guards.py`, `test_edge_cases.py`) pass, `submission/` có đúng 11 mục, 15 prediction, 15 overlay và 28 trace thật còn nguyên chuỗi hash (đây là tự kiểm tra của nhóm, không thay cho grader của TA).
- Tôi đã đọc lại mã nguồn, báo cáo, ảnh overlay và xác nhận nội dung phần cá nhân của mình. Nhóm chưa làm phần bonus; sau khi chốt commit SHA trên nhánh `main`, tôi sẽ tự nộp link repo và commit SHA này lên LMS.
