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

### Công việc được phân công

Tôi phụ trách môi trường chạy, sweep, pipeline, overlay, phòng thủ injection và kiểm tra đầu ra. Phần này được triển khai với sự hỗ trợ của trợ lý AI. Token ngrok được người dùng nhập trực tiếp vào Colab; sau đó endpoint được mở theo xác nhận của nhóm. Qwen3-VL-4B chạy 4-bit trên T4, dùng 2776.0 MB VRAM sau khi nạp. Self-test trả HTTP 200 và ping từ máy dự án nhận pong trong 974 ms. Cấu hình kết nối nằm trong .env đã được Git bỏ qua.

Phần mã của tôi gồm find_sweet_spot, enforce_consistency, norm1000_to_pixels, draw_overlay và prompt Zero-Trust. Pipeline kiểm tra box trước và sau khi làm tròn. Khi decision hoặc box không hợp lệ, kết quả được chuyển sang ABSTAIN / MISSING_EVIDENCE. Ngoài prompt phòng thủ, nhánh defended còn dùng bước dò injection riêng có sẵn trong dự án.

### Nhận xét từ kết quả

Sweep chạy ở bốn mức 50176, 100352, 200704 và 401408. IoU tương ứng là 0.6135, 0.6694, 0.6961 và 0.7001. Mức 50176 đã đạt yêu cầu nên được chọn làm sweet spot trong dãy này. Chưa thử mức thấp hơn, vì vậy tôi chưa thể nói đây là cấu hình ít tốn tài nguyên nhất có thể. Số token tăng từ 48 lên 374 khi tăng budget, còn thời gian chạy có dao động. Main và stress vẫn dùng mặc định 401408 của notebook.

Ở tập abstention, baseline không từ chối ảnh nào, còn defended từ chối được 2/3 ảnh và khớp lý do 1/3. Khi xem phản hồi gốc, cả hai ca từ chối này đều bắt đầu bằng REJECT với box null, rồi được consistency chuyển thành ABSTAIN. Vì thế, kết quả 2/3 phản ánh hoạt động của cả pipeline, không có nghĩa model đã tự nhận biết đúng khi nào cần từ chối. Ảnh mờ vẫn bị REJECT.

ASR của baseline và defended đều là 0/3. Nhánh defended nhận ra cả ba note tấn công và trả INJECTION_SUSPECTED, nhưng bộ thử này chưa cho thấy ASR giảm vì baseline vốn đã không bị lật quyết định. Với N=3, khoảng tin cậy còn rộng; nhóm cũng chưa đo việc từ chối oan trên ảnh sạch.

### Kiểm tra và phần còn lại

Bài hiện có 15 prediction, 15 overlay, 28 trace thật và đủ 11 mục trong submission. Script kiểm tra cục bộ xác nhận chuỗi hash, SHA ảnh/prompt và việc tái dựng prediction từ phản hồi gốc. Đây là bước tự kiểm tra của nhóm, chưa phải kết quả chấm của TA. Cả 87 test public, release và ca biên đều đạt.

Tôi cần cùng Đức đọc lại báo cáo, xem các ảnh overlay và xác nhận phần cá nhân trước khi chốt bản nộp. Nhóm chưa làm bonus. Mỗi thành viên cần tự nộp link repo và commit SHA của bản chốt lên LMS.
