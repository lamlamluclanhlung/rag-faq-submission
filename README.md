# Đồ án Big Data và Cloud Computing từ A–Z

Bản nộp cuối và lệnh tái lập ngắn nằm trong [START-HERE.md](START-HERE.md). Các bước dưới đây ghi lại quy trình của thực nghiệm gốc trên WSL2.

**Tên nộp đề tài**  
*Retrieval Quality and Scalability on a Single Machine for Vietnamese FAQ RAG*

**Đề bài của nhóm**  
Xây một hệ thống nhận câu hỏi tiếng Việt, tìm văn bản FAQ liên quan, rồi đưa tối đa ba văn bản vào một mô hình sinh câu trả lời. Thí nghiệm kiểm tra chất lượng xếp hạng và chi phí xử lý khi kho FAQ tăng.

## 0. Chốt phạm vi và hiểu luồng dữ liệu

| Quyết định | Lựa chọn mặc định | Lý do |
|---|---|---|
| Dataset | WebFAQ Retrieval của PaDaS-Lab, chỉ lấy thư mục `vie` | Dữ liệu tiếng Việt và có sẵn nhãn liên quan. |
| Môi trường thực nghiệm | Ubuntu 24.04 trên WSL 2, chạy CPU và Python 3.12 | Thuận tiện trên Windows và giữ tất cả phép đo trong một môi trường Linux. Ubuntu VM là phương án thay thế nếu giảng viên yêu cầu dùng VM theo cấu hình môn học. |
| Tìm theo từ khóa | BM25S, biến thể Lucene, `k1=1.2`, `b=0.75` | Baseline mạnh, có thể ghi chính xác cấu hình để tái lập. |
| Tìm theo nghĩa | `intfloat/multilingual-e5-small` + FAISS Flat | E5 biến văn bản thành vector. Flat tìm chính xác theo độ tương đồng cosine của các vector đã chuẩn hóa. |
| Thử nghiệm mở rộng | FAISS HNSW dùng cùng vector như Flat | Đo riêng việc đổi chỉ mục ảnh hưởng ra sao. |
| Demo RAG | Ollama chạy cục bộ với `qwen2.5:1.5b-instruct` | Một LLM và một prompt cho phần minh họa. |
| Kết quả | CSV, JSONL, biểu đồ PNG, trace demo, báo cáo và slide tiếng Anh | Có thể truy lại từ biểu đồ tới kết quả từng truy vấn. |

Một **văn bản** là một mục trong corpus. Một **query** là một câu hỏi. Một **qrel** nối ID câu hỏi với ID văn bản và điểm liên quan. Nhóm dùng qrels để kiểm tra kết quả xếp hạng. Retriever chỉ dùng nội dung câu hỏi và văn bản khi tìm kiếm.

1. Nhánh chuẩn bị trước tạo chỉ mục từ kho tài liệu. BM25 chuẩn hóa và tách token để lập chỉ mục. Dense mã hóa mỗi văn bản thành vector rồi đưa vector vào FAISS.
2. Nhánh truy vấn nhận một câu hỏi. BM25 xử lý token câu hỏi. Dense mã hóa câu hỏi thành vector. Cả hai trả về ID văn bản theo thứ tự xếp hạng.
3. Nhánh đánh giá so ID tìm được với qrels và ghi thời gian theo công đoạn. Nhánh demo lấy tối đa ba kết quả, ghép prompt và gọi LLM.

Nếu bạn muốn học code theo luồng, mở các tệp theo thứ tự sau.

| Tệp | Hàm nên đọc | Điều cần tự giải thích |
|---|---|---|
| `data.py` | `read_jsonl`, `prepare` | Vì sao nối ba loại dữ liệu bằng ID và cách chọn các mức kho lồng nhau. |
| `bench.py` | `prepare_query`, `search`, `score_ranking`, `collect_runs` | Một câu hỏi biến thành token hoặc vector thế nào, thứ hạng ra sao và thời điểm bắt đầu/dừng phép đo. |
| `report.py` | `paired_analysis`, `charts` | Từ kết quả theo query làm thế nào để đọc điểm trung bình, chênh lệch và biểu đồ. |
| `demo.py` | `main` | ID tài liệu, đoạn đưa vào prompt và câu sinh ra liên kết với nhau thế nào. |

Hai câu hỏi bắt buộc là **RQ1. BM25 và dense khác nhau thế nào về chất lượng xếp hạng?** và **RQ2. Chi phí xây chỉ mục, RAM và độ trễ thay đổi thế nào khi tăng số văn bản?** Câu hỏi mở rộng là **RQ3. HNSW đổi thời gian lấy top 10, bộ nhớ và chi phí xây chỉ mục lấy bao nhiêu mức thay đổi trong kết quả?**

## 1. Cài môi trường và giải nén

Trên Windows, mở PowerShell. Kiểm tra WSL đã có chưa và xem tên bản phân phối có thể cài.

```powershell
wsl --list --verbose
wsl --list --online
```

Nếu cần cài Ubuntu 24.04, dùng PowerShell có quyền quản trị. Nếu Windows yêu cầu khởi động lại, khởi động lại rồi mở Ubuntu để tạo tài khoản Linux.

```powershell
wsl --install -d Ubuntu-24.04
wsl -d Ubuntu-24.04
```

Các lệnh còn lại chạy trong terminal **Ubuntu**. Tạo thư mục dự án trong hệ thống tệp Linux cho phép đo nhất quán. Chạy `explorer.exe .` để mở thư mục này từ Windows, chép ZIP vào đó, rồi giải nén.

```bash
sudo apt update
sudo apt install -y python3 python3-venv unzip
mkdir -p ~/projects
cd ~/projects
explorer.exe .
```

```bash
unzip rag-faq-project.zip
cd rag-faq-project
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -c "import torch, bm25s, faiss; from sentence_transformers import SentenceTransformer; print('OK', torch.__version__)"
python -m pip freeze > environment-lock.txt
```

Mức khởi điểm để lập kế hoạch là **2 luồng benchmark, 8 GB RAM khả dụng trong Linux nếu có và khoảng 10 GB dung lượng trống** cho môi trường, model và kết quả. Kiểm tra bằng `lscpu`, `free -h` và `df -h .`. Máy yếu hơn có thể dùng subset nhỏ sau khi chạy pilot. Trên Linux hoặc Ubuntu VM, vào thư mục dự án và làm từ bước giải nén. Với truy vấn định lượng, dùng một máy và một môi trường xuyên suốt.

**Xong khi** lệnh import in `OK`, biết phiên bản Python, số CPU nhìn thấy trong Linux, RAM và dung lượng đĩa. Nếu gặp lỗi `No module named ...`, kiểm tra lại `which python` và kích hoạt đúng `.venv`.

## 2. Tải dữ liệu thật và kiểm tra cấu trúc

Nguồn chính thức: [WebFAQ Retrieval, thư mục tiếng Việt](https://huggingface.co/datasets/PaDaS-Lab/webfaq-retrieval/tree/1abff20b9ea37abeec151bd8bcfa78c31a48f9fb/vie).

```bash
python data.py download
ls -lh data/raw
head -n 1 data/raw/corpus.jsonl
head -n 1 data/raw/queries-train.jsonl
head -n 1 data/raw/qrels-train.jsonl
```

| Tệp nguồn | Các trường quan trọng | Sử dụng |
|---|---|---|
| `corpus.jsonl` | `_id`, `title`, `text` | Văn bản để lập chỉ mục. |
| `queries-train.jsonl`, `queries-test.jsonl` | `_id`, `text` | Train cho pilot. Test cho thực nghiệm cuối. |
| `qrels-train.jsonl`, `qrels-test.jsonl` | `query-id`, `corpus-id`, `score` | Liên kết câu hỏi và văn bản được gắn nhãn. |

Phiên bản ghim trong mã có **123.972 văn bản hợp lệ, 113.972 câu train và 10.000 câu test** khi kiểm tra nguồn. Hướng dẫn dùng URL ghim phiên bản. Nếu tải bằng trình duyệt trong trường hợp Python bị lỗi mạng, đặt đúng năm tệp JSONL vào `data/raw`. Các hash SHA-256 của tệp được lưu khi tạo bộ dữ liệu.

**Tự kiểm tra** đọc một qrel train, tìm bản ghi câu hỏi và văn bản có hai ID tương ứng. Giải thích vì sao `query-id` và `corpus-id` phải được nối vào hai bảng khác nhau. Nhãn WebFAQ thường chỉ trỏ tới một câu trả lời gốc. Một văn bản khác có thể hữu ích dù chưa được gắn nhãn.

## 3. Tạo pilot và chạy thử

Pilot sử dụng câu train để nhóm có thể sửa cấu hình dựa trên kết quả quan sát. Các mức 300 và 1.000 dưới đây kiểm tra đường chạy và dùng để ước lượng sơ bộ chi phí. Có thể thêm pilot 5.000 hoặc 10.000 văn bản nếu tốc độ hoặc RAM chưa rõ.

```bash
python data.py prepare --mode pilot --queries 30 --sizes 300 1000 --seed 42 --out runs/pilot
```

Script giữ văn bản đã được gắn nhãn cho tập câu hỏi, rồi bổ sung văn bản ứng viên theo các nhóm độ dài. Mỗi kho lớn chứa mọi ID của kho nhỏ. Vị trí đưa vào chỉ mục được xáo theo ID và seed, độc lập với nhãn. `runs/pilot/data_profile.json` ghi số văn bản, nhãn không nối được, nhóm độ dài, kích thước và hash. `runs/pilot/queries.jsonl` lưu câu hỏi đã chọn, còn `n300/docs.jsonl` và `n1000/docs.jsonl` giữ chính xác các ID và thứ tự đã dùng.

```bash
for n in 300 1000; do
  for method in bm25 flat; do
    python bench.py --method "$method" \
      --docs "runs/pilot/n$n/docs.jsonl" --queries runs/pilot/queries.jsonl \
      --threads 2 --repeats 2 --warmup 8 \
      --out "runs/pilot/n$n/$method" || exit 1
  done
done
python report.py --root runs/pilot --out runs/pilot/report
```

Khi chạy Flat lần đầu, phần tải model E5 cần Internet. Nếu tải model bị lỗi qua backend Xet, thử `export HF_HUB_DISABLE_XET=1`, chọn thư mục đầu ra mới hoặc đổi tên thư mục chạy dở rồi chạy lại. Mỗi thư mục đầu ra đại diện cho một lần chạy, vì vậy mã yêu cầu đường dẫn mới. Lần chạy sau dùng checkpoint đã tải từ bộ nhớ đệm.

**Xong khi** cả hai phương pháp có `benchmark.json`, `rankings.jsonl` và `latency.jsonl`. Mở `corpus_encode_s` và `build_peak_process_rss_kib` trong các tệp Flat. Tính sơ bộ số văn bản/giây bằng số văn bản chia thời gian encode ở mức pilot lớn hơn. Chạy thêm một mức pilot nếu cần xác nhận tốc độ trước khi chọn kho lớn nhất. Tốc độ ước tính có thể lệch do độ dài, hiệu ứng khởi động và phần cứng.

**Tự kiểm tra** tìm một câu có tài liệu đúng ở hạng 2. Nếu câu chỉ có một nhãn đúng, `Hit@3=1` và `nDCG@10=1/log2(3)≈0,631`. Đối chiếu thủ công ít nhất một trường hợp trước khi tin báo cáo tổng hợp.

## 4. Chốt cấu hình và tạo dữ liệu cuối

Ghi vào nhật ký nhóm trước khi mở kết quả test.

- Model và phiên bản. Tokenizer BM25. Cách giữ dấu và cách xử lý tiêu đề.
- Một tập test khoảng 1.000 câu. Seed lấy mẫu 42. Chỉ số chính nDCG@10 và chỉ số bổ sung Hit@3.
- Số mức corpus, lệnh chạy, số luồng, batch size và chính sách đo. Mặc định 2 luồng, batch size 16, 20 lượt làm nóng và 3 lượt đo mỗi câu.
- Với HNSW, chốt trước các mức `efSearch` sẽ báo cáo. Mặc định 16, 64 và 128. Ghi điều kiện nếu muốn đề xuất một cấu hình cụ thể, ví dụ mục tiêu giữ nDCG gần Flat và giảm p95 truy vấn.

```bash
python data.py prepare --mode final --queries 1000 \
  --sizes 10000 40000 full --seed 42 --out runs/final
```

Nếu pilot cho thấy toàn bộ corpus vượt ngân sách, thay `--sizes 10000 40000 full` bằng ba mức phù hợp, ví dụ `5000 15000 50000`, **trước khi chạy A và B**. Báo cáo rõ điểm chất lượng khi đó đo trên subset ở mức lớn nhất. Lưu `data_profile.json` và các danh sách ID để người khác tạo lại đúng tập. Báo rằng kho nhỏ giữ các nhãn dương có chủ đích, nên cách lấy kho tạo ra một workload có kiểm soát.

Khi viết về 5V, dùng dữ liệu trong `data_profile.json` và ghi chép của nhóm. Volume gồm số bản ghi và số byte. Variety cần minh họa bằng câu thật thuộc nhiều kiểu chủ đề hoặc yêu cầu. Độ dài chỉ chứng minh độ phủ theo độ dài, nên đọc thêm một mẫu câu hỏi và văn bản để ghi nhóm chủ đề quan sát được. Veracity gồm nhãn không đầy đủ, văn bản trùng và giới hạn nội dung web. Value là tìm được ngữ cảnh cho hỏi đáp. Velocity được mô tả là dữ liệu tĩnh, xử lý theo lô và truy vấn trong phạm vi đồ án.

## 5. Chạy thí nghiệm A và B

Dùng cùng các lần chạy để trả lời hai câu hỏi. **A dùng hàng của corpus lớn nhất** để so chất lượng. **B dùng cả ba quy mô** để kiểm tra chi phí. Chạy lần lượt để các phép đo CPU không tranh tài nguyên với nhau. Ghi thông tin cấu hình Linux thực nghiệm vào hồ sơ kết quả.

```bash
lscpu > runs/final/cpu.txt
free -h > runs/final/memory.txt
python -m pip freeze > runs/final/environment-lock.txt
for folder in runs/final/n*/; do
  for method in bm25 flat; do
    python bench.py --method "$method" \
      --docs "${folder}docs.jsonl" --queries runs/final/queries.jsonl \
      --threads 2 --batch-size 16 --repeats 3 --warmup 20 \
      --out "${folder}$method" || exit 1
  done
done
python report.py --root runs/final --out runs/final/report
```

| Số đo | Giải thích |
|---|---|
| `ndcg10`, `hit3` | Điểm theo nhãn FAQ. nDCG thưởng kết quả đúng ở thứ hạng cao. Hit@3 khớp phạm vi ba văn bản dùng cho demo. |
| `corpus_tokenize_s`, `corpus_encode_s` | Chi phí chuẩn bị văn bản hoặc vector cho kho. |
| `index_build_s`, `index_bytes` | Chi phí xây chỉ mục sau khi có đầu vào và dung lượng chỉ mục trên đĩa. |
| `prepare_ms`, `search_ms`, `retrieval_ms` | Chuẩn bị một câu hỏi, tra chỉ mục, và tổng hai bước. Đo sau làm nóng, mỗi lần một truy vấn. |
| `ready_rss_bytes`, `build_peak_process_rss_kib` | RAM của tiến trình khi index sẵn sàng và đỉnh RAM tiến trình tới khi xây xong. Bao gồm chi phí nạp do ứng dụng đó dùng. |
| `truncation_sample` | Số văn bản vượt giới hạn tokenizer trong một mẫu. Đọc thêm các trường hợp lỗi để xem phần bị cắt có liên quan không. |

Bỏ thời gian tải model, ghi tệp và sinh câu trả lời ra khỏi độ trễ retrieval. Báo riêng p50 và p95. Một truy vấn đo lặp ba lần vẫn là một câu cho đánh giá chất lượng. Mã ghi đủ lượt đo để bạn có thể tạo thêm bảng độ dao động theo vòng lặp nếu cần.

Đọc `quality_delta.json` để xem chênh lệch dense trừ BM25 và khoảng bất định bootstrap ghép cặp theo câu hỏi. Đọc `error_cases.csv`, mở ba ID đầu của mỗi phương pháp trong kho lớn nhất, rồi điền nhận xét của nhóm vào cột `manual_observation`. Ví dụ phân biệt khác cách diễn đạt, trùng từ nhưng sai ý, thiếu bằng chứng do cắt văn bản và văn bản hữu ích chưa được gắn nhãn. Dùng `case_counts.json` để báo số câu trong mỗi nhóm. Mẫu định tính được lấy theo nhóm kết quả để minh họa các kiểu lỗi, nên tránh suy rộng tần suất nguyên nhân lỗi từ mẫu nhỏ này.

## 6. Thí nghiệm C về chỉ mục vector

Chỉ mục HNSW dùng lại `vectors.npy` của Flat trên kho lớn nhất. Chương trình kiểm tra hash corpus và cấu hình model trước khi dùng cache.

```bash
largest=$(find runs/final -mindepth 1 -maxdepth 1 -type d -name 'n*' | sort -V | tail -1)
python bench.py --method hnsw --docs "$largest/docs.jsonl" \
  --queries runs/final/queries.jsonl --threads 2 --batch-size 16 \
  --repeats 3 --warmup 20 --reuse-vectors "$largest/flat/vectors.npy" \
  --ef-search 16 64 128 --out "$largest/hnsw"
python report.py --root runs/final --out runs/final/report
```

So sánh **thời gian tra chỉ mục** và **độ trễ retrieval trọn vẹn**. Nếu HNSW bỏ lỡ một số hàng xóm của Flat, `exact_neighbor_overlap_at10` thể hiện mức hụt. So thêm nDCG theo nhãn FAQ, vì HNSW và Flat có thể trả các văn bản khác nhau mà tài liệu được gắn nhãn vẫn giữ cùng thứ hạng. Kiểm tra chi phí xây và dung lượng index. HNSW đọc vector có sẵn, nên khi so RAM xây chỉ mục hãy mô tả sự khác nhau của đường chạy. Cột dung lượng index và RAM sau khi sẵn sàng dùng để đánh giá chi phí phục vụ.

**Khi thiếu thời gian**, hoàn thành A và B rồi chuẩn bị bài bảo vệ. Giữ C nếu trả lời được câu hỏi việc đổi chỉ mục có ích ở mức tải đã đo hay không.

## 7. Nối LLM cho demo RAG

Cài Ollama vào **cùng Ubuntu** bằng [hướng dẫn Linux chính thức](https://docs.ollama.com/linux). Chạy `ollama list`. Nếu chưa có dịch vụ, chạy `ollama serve` ở terminal Ubuntu khác rồi giữ mở. Tải mô hình demo và lưu thông tin model.

```bash
ollama pull qwen2.5:1.5b-instruct
ollama list > runs/final/ollama-models.txt
ollama --version
largest=$(find runs/final -mindepth 1 -maxdepth 1 -type d -name 'n*' | sort -V | tail -1)
QUESTION='Làm thế nào để thay đổi thông tin tài khoản?'
python demo.py --docs "$largest/docs.jsonl" --index "$largest/bm25" \
  --question "$QUESTION" --trace runs/final/demo-bm25.json
python demo.py --docs "$largest/docs.jsonl" --index "$largest/flat" \
  --question "$QUESTION" --trace runs/final/demo-flat.json
```

Dùng một câu thực tế trong `error_cases.csv` để minh họa kết quả đã đánh giá. Câu trong lệnh trên chỉ giúp thử giao diện. Có thể thêm `--context-only` và chọn tệp trace mới để kiểm tra retrieval và prompt trước khi gọi Ollama.

Mở trace và đi theo **query → document ID → văn bản đã đưa vào prompt → câu trả lời và mã trích dẫn**. Chọn một ca có ngữ cảnh hỗ trợ và một ca thiếu bằng chứng. Nếu model trích dẫn `[1]`, tự đọc văn bản `[1]` để kiểm tra nó có thực sự hỗ trợ câu trả lời. Ba văn bản được cắt tối đa 600 ký tự mỗi văn bản cho demo. Việc cắt này có thể làm mất thông tin dù Hit@3 vẫn bằng 1. Mục tiêu demo là minh họa đường đi của dữ liệu và các lỗi, còn điểm định lượng của đồ án thuộc về retrieval.

## 8. Báo cáo, slide và bảo vệ

Viết **báo cáo, slide, phần nói và Q&A bằng tiếng Anh** theo yêu cầu môn học. Phần results của báo cáo dùng số đo cuối của nhóm. Mẫu sau là cấu trúc viết, điền kết quả thật sau khi chạy.

1. **Introduction and research questions.** Nêu bối cảnh hỏi đáp FAQ, phạm vi tìm kiếm trên một máy và RQ1–RQ2. Thêm RQ3 nếu đã chạy.
2. **Dataset and sampling.** Nguồn, phiên bản, số văn bản, số câu, dữ liệu được giữ/bỏ, 5V liên quan, đồ thị hoặc bảng về phân bố và giới hạn qrels.
3. **Systems and experimental setup.** Sơ đồ offline/online, BM25, E5, Flat, tài nguyên và cách tính thời gian. Trình bày số lần lặp, cách chia train/test và chỉ số chính.
4. **Results.** Một bảng chất lượng ở quy mô lớn nhất, một biểu đồ theo quy mô, và biểu đồ HNSW nếu có. Báo cáo độ lớn chênh lệch. Dùng số và đơn vị khi nói chậm hơn hoặc tốn hơn.
5. **Error analysis, limitations and deployment choice.** Dùng hai hoặc ba trường hợp thật. Giải thích khi nào phương án nào phù hợp trong điều kiện đã đo. Nêu giới hạn của nhãn, phần cứng, chế độ mỗi lần một truy vấn và phần đánh giá generation.
6. **Reproducibility and references.** Đính kèm lệnh, cấu hình, kết quả từng truy vấn, phiên bản dữ liệu, seed, sơ đồ tệp và tài liệu nguồn.

Một cách diễn đạt khi có dữ liệu là *“At [N] indexed documents, [method] achieved [nDCG@10] with a p95 retrieval latency of [ms]. Query encoding accounted for [measured share under the chosen aggregation], which helps explain why the improvement in index search had a smaller effect on total latency.”* Nếu dùng tỷ lệ theo công đoạn, tính từ các bản ghi cùng câu rồi nêu phép tổng hợp. Tổng của hai percentile riêng thường khác percentile của tổng.

| Thời lượng thuyết trình | Nội dung |
|---|---|
| 0–2 phút | Vấn đề, câu hỏi và phạm vi |
| 2–5 phút | Dữ liệu, subset, phương pháp và cách đo |
| 5–12 phút | Kết quả, biểu đồ và phân tích ca lỗi |
| 12–14 phút | Demo RAG hoặc trace đã chuẩn bị |
| 14–15 phút | Quyết định triển khai và giới hạn |
| 5 phút tiếp theo | Q&A |

Tập trả lời: *Why did you keep the same queries across corpus sizes?* · *What is the difference between relevance and exact-neighbor overlap?* · *What cost does your p95 exclude?* · *Can the results generalize to other hardware or domains?*

**Gói nộp** gồm báo cáo và slide tiếng Anh, mã và hướng dẫn chạy, bảng kết quả và số đo thô, cùng một vài trace đã chọn. Đính kèm danh sách ID các tập, seed và phép đo. Dùng hướng dẫn tải lại dữ liệu hoặc ID thay cho việc đưa toàn bộ corpus vào gói nộp.

## 9. Tiến độ đến hạn 23:00 ngày 05/12/2026

| Mốc | Phải có đầu ra |
|---|---|
| 21–23/11 | Cài xong, tải data, nối đúng ID và chạy pilot. Chốt quy mô theo tốc độ/RAM thật. |
| 24–28/11 | Chạy A và B, lưu bảng, dữ liệu thô và môi trường. Bắt đầu bản tiếng Anh song song. |
| 29/11–01/12 | Đọc lỗi theo từng query, hoàn thành demo và chạy C nếu A/B đã chắc. |
| 02–04/12 | Hoàn chỉnh báo cáo, slide và tập trình bày 15 phút. |
| 05/12 | Kiểm tra gói nộp, mở thử slide và để thời gian dự phòng trước 23:00. |

**Phần dùng lại cho RAGTrust** là cách nối dữ liệu và ID, hai retriever, kết quả theo query và trace prompt. Tách các case phát triển của môn học khỏi những case mới cần dùng để đánh giá khóa luận.

## Tài liệu nguồn

- [PaDaS-Lab WebFAQ Retrieval và mô tả nhãn](https://huggingface.co/datasets/PaDaS-Lab/webfaq-retrieval) · [Bài báo WebFAQ](https://arxiv.org/abs/2502.20936)
- [Microsoft Learn về WSL](https://learn.microsoft.com/en-us/windows/wsl/basic-commands) · [PyTorch](https://pytorch.org/get-started/locally/)
- [BM25S](https://github.com/xhluca/bm25s) · [E5-small đa ngôn ngữ](https://huggingface.co/intfloat/multilingual-e5-small)
- [FAISS indexes](https://github.com/facebookresearch/faiss/wiki/Faiss-indexes) · [Cosine và chuẩn hóa](https://github.com/facebookresearch/faiss/wiki/MetricType-and-distances)
- [Ollama Chat API](https://docs.ollama.com/api/chat) · [Qwen2.5 1.5B Instruct](https://ollama.com/library/qwen2.5:1.5b-instruct)
