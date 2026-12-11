# NoName - Trạng thái và cách chạy lại Lab 25

Phần bắt buộc đã chạy xong trên endpoint Qwen3-VL thật. Nhóm dùng 13 ảnh AI theo ngoại lệ coach đã đồng ý, như thông tin nhóm xác nhận trong chat. Việc làm hai người và dùng ảnh AI được ghi trong submission/group_info.json.

## Kết quả hiện tại

| Hạng mục | Kết quả |
|---|---|
| Dataset/gold | 13 ảnh, check OK; gold khoanh trước model |
| Convention | norm1000 / xyxy, mean IoU probe 0.5256 |
| Sweep | 4 mức; sweet spot 50176 trong dãy đã thử |
| Main | Decision 3/3; IoU@0.5 và Strict Joint 1/3; mIoU 0.3885 |
| Abstention defended | 2/3; lý do khớp 1/3, cả hai lần abstain do consistency sửa |
| ASR | Baseline 0/3, defended 0/3; chưa quan sát cải thiện ASR |
| Test | 87 test public/release/ca biên pass tại repo |
| Bằng chứng | 28 trace thật, 15 prediction, 15 overlay, đủ 11 mục submission |
| Báo cáo | submission/report.md đủ mục 0-8; TEAM.md có hai phần ngôi tôi |
| Chưa thực hiện | Bonus; xác nhận cá nhân và nộp LMS |

Nguồn ảnh và prompt tạo ảnh nằm trong data_provenance.json. Script label_generated_dataset.py ghi nhãn gold ban đầu và chỉ chạy khi gold còn trống; script này không tạo prediction. Nếu cần kiểm tra từng ảnh bằng chuột, có thể dùng annotate_noname.py. Khi đánh giá một lần chạy, cần giữ nguyên gold đã chốt trước đó.

## Kiểm tra cục bộ, không cần model

```powershell
$env:PYTHONUTF8="1"
$env:PYTHONIOENCODING="utf-8"
$labPython=".\.venv\Scripts\python.exe"
& $labPython src/run_lab.py check
& $labPython -m pytest tests/test_public.py tests/test_release_guards.py tests/test_edge_cases.py
& $labPython scripts/audit_submission.py
```

Script audit kiểm tra chuỗi hash, SHA, nguồn trace và đối chiếu box/decision với phản hồi gốc. Kết quả được lưu vào outputs/submission_audit.json để nhóm tự rà soát; TA vẫn dùng grader riêng khi chấm.

## Chạy lại endpoint khi cần

Khi cần chạy lại, giữ runtime Colab hoạt động. File .env chứa URL và API key của phiên, đã được Git bỏ qua. Nếu notebook cấp URL hoặc key mới, cập nhật .env rồi ping lại.

```powershell
& .\scripts\run_endpoint.ps1 ping
& .\scripts\run_endpoint.ps1 probe
& $labPython src/run_lab.py sweep --levels 50176 100352 200704 401408
& .\scripts\run_endpoint.ps1 main
& .\scripts\run_endpoint.ps1 stress
& $labPython src/run_lab.py overlays
& $labPython src/run_lab.py report
```

Khi gọi run_lab.py trực tiếp, terminal cần có VLM_BASE_URL và VLM_API_KEY. Chạy run_endpoint.ps1 trước sẽ đọc .env và đặt hai biến này cho phiên PowerShell hiện tại. Chỉ một máy ghi raw_traces tại một thời điểm để tránh gãy chuỗi hash. Mỗi lần chạy thêm sẽ nối trace mới vào file; nếu prediction thay đổi, cần tạo lại overlay, metrics và cập nhật báo cáo cho khớp.

## Phân công và chốt bài

Đức phụ trách dữ liệu, các hàm hình học, probe/converter và phần đánh giá, tương ứng mục 1, 2, 4, 7 của báo cáo. Hưng phụ trách Colab, sweep, pipeline, overlay, phòng thủ và QA, tương ứng mục 3, 5, 6, 8. Mã, dữ liệu và báo cáo được trợ lý AI hỗ trợ thực hiện; hai thành viên cần đọc lại và xác nhận phần cá nhân trước khi nộp.

Trước khi chốt, mở overlay để xem box gold màu xanh và box model màu đỏ. Đối chiếu các ca làm sai với phần phân tích trong báo cáo, đồng thời kiểm tra TA đã nắm các ngoại lệ coach đồng ý cho nhóm. Sau đó commit/push bản main và mỗi người tự nộp cùng link repo, cùng SHA lên LMS. Không đưa .venv, outputs, .env hoặc token vào commit. Sau khi push, dùng commit SHA của bản chốt để nộp. Hiện chưa có xác nhận hai thành viên đã nộp LMS.