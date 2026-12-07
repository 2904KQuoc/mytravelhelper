# HƯỚNG DẪN LÀM LẠI BÀI TẬP MyTravelHelper

> Đọc file này khi cần làm lại từ đầu, ôn thi, hoặc giải thích bài cho người khác.
> Thời gian làm lại từ đầu: khoảng 1–2 giờ (phần lớn là chờ cài thư viện và tải model).

---

## PHẦN A. BÀI TẬP NÀY ĐỂ LÀM GÌ?

### A1. Mục đích của bài tập
Bài tập bắt bạn đi trọn **một vòng đời nhỏ của sản phẩm AI**:

1. **Chọn model có sẵn** thay vì tự huấn luyện (thực tế đi làm 80% là vậy).
2. **Chạy model trên máy của mình (local, CPU)**, không phụ thuộc API trả phí.
3. **Gói logic thành module Python** sạch, tách biệt giao diện.
4. **Làm giao diện web** cho người không biết code dùng được (Streamlit).
5. **Kiểm thử** và **deploy** lên Internet để người khác truy cập.
6. **Viết tài liệu** (notebook) giải thích quyết định kỹ thuật.

### A2. Học được gì?

| Kỹ năng | Cụ thể trong bài |
|---|---|
| **NLP ứng dụng** | Sentiment, Aspect-Based Sentiment (ABSA), Zero-shot classification, Named Entity Recognition (NER) |
| **Hệ sinh thái Hugging Face** | `pipeline()`, đọc model card, tìm model bằng `huggingface_hub`, cache model |
| **Đánh đổi kỹ thuật (trade-off)** | Model to/nhỏ ↔ tốc độ CPU ↔ RAM khi deploy; zero-shot (linh hoạt) ↔ model fine-tune (chính xác, nhanh hơn) |
| **Kỹ thuật phần mềm** | Chia module, cache bằng `lru_cache`, batch inference, test UI bằng `AppTest`, `requirements.txt`, `.gitignore` |
| **MLOps cơ bản** | Môi trường ảo, torch bản CPU, deploy lên cloud miễn phí |
| **Tư duy tính toán** | Phân rã bài toán lớn ("trợ lý du lịch") thành 4 bài toán con; trừu tượng hóa mỗi bài thành `input → model → output` |

### A3. Sau này đi làm dùng vào việc gì?
- **Phân tích review khách hàng** (khách sạn, nhà hàng, e-commerce, app store): biết khách khen/chê **khía cạnh nào** để cải thiện → đây chính là ABSA.
- **Chatbot / tổng đài tự động**: hiểu **intent** ("đặt phòng", "hủy vé") và **entity** (địa điểm, ngày, số tiền) → chuyển tới đúng luồng xử lý.
- **Theo dõi mạng xã hội / VOC (Voice of Customer)**: đếm chủ đề được nhắc nhiều (topic detection) theo thời gian.
- **Làm demo/PoC nhanh**: Streamlit là công cụ chuẩn để trình bày prototype AI cho sếp/khách hàng trong vài giờ.
- **Tiết kiệm chi phí**: biết chạy model local thay vì trả tiền API theo token.

### A4. Hợp với mảng nào trong CNTT?
- **AI Engineer / Applied ML Engineer** — hợp nhất: dùng model có sẵn để giải bài toán nghiệp vụ.
- **NLP Engineer** — sentiment, NER, intent là bài toán kinh điển.
- **Data Scientist / Data Analyst** — phân tích review, VOC, dashboard.
- **MLOps / ML Platform** — phần đóng gói, môi trường, deploy.
- **Backend developer làm tính năng AI** — tích hợp pipeline vào sản phẩm.

Với định hướng **Computer Vision**: quy trình y hệt, chỉ đổi task. Ví dụ `pipeline("image-classification")`, `pipeline("object-detection")`, `pipeline("image-segmentation")`. Học xong bài này, bạn làm được app CV kiểu "upload ảnh → nhận diện vật thể" bằng đúng khung code này.

---

## PHẦN B. KIẾN THỨC NỀN CẦN NẮM (đọc trước khi làm)

### B1. Bốn bài toán NLP trong bài
| Bài toán | Hiểu đơn giản | Ví dụ |
|---|---|---|
| **Sentiment analysis** | Cả câu tích cực hay tiêu cực? | "Great hotel!" → POSITIVE |
| **Aspect-Based Sentiment (ABSA)** | Tích cực/tiêu cực **với từng khía cạnh** | "Room clean but breakfast cold" → room: Positive, breakfast: Negative |
| **Zero-shot classification** | Phân loại theo nhãn **tự đặt**, không cần huấn luyện | Nhãn ["book a hotel", "book a flight"] → model chọn nhãn khớp nhất |
| **NER** | Tìm tên riêng trong câu | "Hotel in **Da Nang**" → LOCATION |

### B2. Zero-shot hoạt động thế nào?
Model NLI (Natural Language Inference) được hỏi: *câu gốc* có **suy ra** (entail) được *giả thuyết* không?
- Câu gốc: "Find me a flight to Paris"
- Giả thuyết: "The user wants to **book a flight**." → điểm entailment cao → chọn nhãn này.
- Mỗi nhãn = 1 lần chạy model → 8 nhãn chạy 8 lần → chậm hơn model phân loại thường.
- `multi_label=True`: chấm từng nhãn độc lập (dùng cho topic, vì 1 review có nhiều chủ đề).

### B3. Vì sao torch bản CPU?
Bản mặc định trên PyPI kèm CUDA (vài GB). Không có GPU thì vô ích → dùng `--index-url https://download.pytorch.org/whl/cpu` (~200 MB).

### B4. Cache model
Lần đầu `pipeline(...)` hoặc `snapshot_download(...)` tải model về `C:\Users\<tên>\.cache\huggingface\hub`. Lần sau đọc từ đó, không tải lại. Thư mục này **không nộp**.

---

## PHẦN C. CÁC BƯỚC LÀM LẠI TỪ ĐẦU

### Bước 1 — Phân tích đề (Decomposition)
Chia "trợ lý du lịch" thành 4 bài toán con, mỗi bài có input/output rõ ràng:
1. Review → cảm xúc tổng + cảm xúc theo khía cạnh
2. Yêu cầu → intent + entity
3. Review(s) → chủ đề
4. Giao diện + deploy

### Bước 2 — Tạo môi trường (Windows PowerShell)
```powershell
mkdir MyTravelHelper; cd MyTravelHelper
py -3.11 -m venv .venv
.\.venv\Scripts\activate
python -m pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install transformers huggingface_hub streamlit pandas sentencepiece protobuf ipykernel matplotlib pytest
```
Lưu ý:
- Dùng **Python 3.11** (bản mới quá có thể chưa có wheel torch).
- Nếu PowerShell chặn `activate`: chạy `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.
- `sentencepiece` + `protobuf` bắt buộc cho tokenizer DeBERTa-v3, thiếu sẽ lỗi khi load model.

### Bước 3 — Tìm và chọn model
```powershell
python scripts/find_models.py
```
Tiêu chí chọn: đúng **task** → nhiều **downloads** → **nhỏ** (chạy được CPU) → **license** mở → đúng **ngôn ngữ**.

| Vai trò | Model | Kích thước |
|---|---|---|
| Sentiment tổng | `distilbert/distilbert-base-uncased-finetuned-sst-2-english` | ~255 MB |
| ABSA | `yangheng/deberta-v3-base-absa-v1.1` | ~704 MB |
| Intent + Topic (zero-shot) | `MoritzLaurer/deberta-v3-base-zeroshot-v2.0` | ~352 MB |
| NER | `dslim/bert-base-NER` | ~413 MB |

Mẹo: **1 model zero-shot dùng cho 2 việc** (intent và topic) → tiết kiệm RAM.

### Bước 4 — Tải model
```powershell
python scripts/download_models.py
```
Tổng ~1.7 GB, mất vài phút tùy mạng.

### Bước 5 — Viết các module (thứ tự nên viết)
1. `mytravelhelper/config.py` — tên model, danh sách nhãn intent/topic, từ khóa khía cạnh. **Muốn đổi nhãn chỉ sửa file này.**
2. `mytravelhelper/models.py` — hàm `get_pipeline()` có `@lru_cache` để mỗi model chỉ load 1 lần; `device=-1` = CPU.
3. `mytravelhelper/sentiment.py` — tách câu → tìm từ khóa khía cạnh → đưa cặp (câu, từ khóa) vào model ABSA.
4. `mytravelhelper/intent.py` — zero-shot cho intent; NER + regex (ngày, tiền, số người, số đêm) cho entity.
5. `mytravelhelper/topics.py` — zero-shot `multi_label=True`, giữ nhãn có điểm ≥ 0.5.
6. `app.py` — Streamlit 3 tab, chỉ gọi hàm từ module, không chứa logic model.

**Bài học quan trọng (lỗi đã gặp khi làm):** với ABSA phải đưa **từ thật trong câu** (vd. "breakfast") làm aspect, không đưa tên nhóm ("food"). Đưa "food" cho câu "the breakfast was cold" thì model trả *Neutral* (sai) vì từ "food" không có trong câu. Sửa thành "breakfast" → *Negative* (đúng).

### Bước 6 — Chạy thử
```powershell
streamlit run app.py          # mở http://localhost:8501
python -m pytest tests -q     # 3 test giao diện
```
Lần bấm nút đầu tiên chậm (~20–40 giây) vì load model; các lần sau nhanh.

### Bước 7 — Notebook
Mở `MyTravelHelper.ipynb` bằng VS Code/Jupyter, chọn kernel `.venv`, **Run All**. Notebook có đủ các mục đề yêu cầu:
1. Mục tiêu + phân tích yêu cầu
2. Sơ đồ kiến trúc (Mermaid)
3. Cài môi trường + tải model
4. Giới thiệu model + tìm bằng `huggingface_hub`
5. Test từng model
6. Chạy app + test (`AppTest`)
7. Advanced tasks 7.1–7.4

Lỗi đã gặp: `AppTest.from_file("app.py")` trong notebook báo không tìm thấy file → phải dùng đường dẫn tuyệt đối `Path("app.py").resolve()`.

### Bước 8 — Deploy lên Streamlit Community Cloud

Đã deploy: **https://my-travel-assistant-kq.streamlit.app** (repo https://github.com/2904KQuoc/mytravelhelper).
Lưu ý: subdomain **không được chứa từ "help"**; ô *Main file path* có gợi ý tự động, gõ xong kiểm tra lại đúng `app.py`.

1. Tạo repo **public** trên GitHub, ví dụ `mytravelhelper`.
2. Trong thư mục project:
   ```powershell
   git init
   git add .
   git commit -m "MyTravelHelper"
   git branch -M main
   git remote add origin https://github.com/<username>/mytravelhelper.git
   git push -u origin main
   ```
   `.gitignore` đã loại `.venv/` và cache model.
3. Vào https://share.streamlit.io → đăng nhập GitHub → **Create app** → chọn repo, branch `main`, file `app.py`.
4. **Advanced settings** → Python **3.11** → **Deploy**.
5. Chờ build (5–10 phút). Mở app, bấm thử cả 3 tab (lần đầu tải model trên cloud).
6. Copy link `https://....streamlit.app` → dán vào mục **7.4** của notebook (thay dòng `<DÁN LINK ...>`).

Nếu app trên cloud bị **hết RAM** (thông báo "resource limits"): trong `config.py` đổi `ABSA_MODEL` hoặc `ZERO_SHOT_MODEL` sang bản nhỏ hơn (tìm bằng `find_models.py`), push lại.

### Bước 9 — Nộp bài
Nộp: `MyTravelHelper.ipynb`, `app.py`, thư mục `mytravelhelper/`, `scripts/`, `tests/`, `requirements.txt`.
**Không nộp:** `.venv/`, `__pycache__/`, thư mục cache `~/.cache/huggingface`.

---

## PHẦN D. CÂU HỎI ÔN TẬP (tự trả lời, không nhìn code)
1. Vì sao dùng zero-shot cho intent thay vì train model phân loại? Nhược điểm là gì?
2. Tại sao tách review thành mệnh đề trước khi chạy ABSA? Điều gì xảy ra nếu không tách?
3. `@lru_cache` trên `get_pipeline` giải quyết vấn đề gì về hiệu năng?
4. NER của `dslim/bert-base-NER` không nhận ra "12 December" và "$80". Bài xử lý thế nào?
5. Nếu muốn app hỗ trợ tiếng Việt, cần đổi những model nào và tìm bằng cách nào?
6. Thêm khía cạnh "wifi" thì sửa file nào, dòng nào?
