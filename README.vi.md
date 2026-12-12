# vieval: đánh giá mô hình thị giác–ngôn ngữ (VLM) bằng tiếng Việt

![Một câu trả lời, hai điểm: điểm official là 0 vì dấu thanh đặt trên chữ khác, điểm fair là 1 vì vẫn là một từ; bỏ hết dấu thì cả hai điểm đều là 0](docs/assets/teaser/anim-1.gif)

vieval chấm một VLM trên các câu hỏi tiếng Việt về ảnh, tài liệu, đề thi, video và bộ dữ liệu camera của chính đội bạn. Nó chạy với mọi endpoint tương thích OpenAI: vLLM, NIM, SGLang, `trtllm-serve` hay API trên cloud. Máy chạy đánh giá chỉ cần Python 3.10 trở lên, không cài thêm gì, nên chạy được ngay trong cụm GPU không có internet.

```bash
python -m vieval demo        # cả quy trình trong khoảng 2 giây, không cần GPU hay mô hình
python -m vieval serve --runs demo-out/runs --bench demo-out/bench    # trang web của nó: http://127.0.0.1:8765/
```

![Trang web trên dữ liệu demo: bảng xếp hạng với điểm fair và official, điểm mất ở bước chuẩn hoá nào, người bản ngữ duyệt một câu trả lời, và so sánh hai lần chạy](docs/assets/teaser/anim-2.gif)

## Đội bạn nhận được gì

- **Mỗi checkpoint chạy một lệnh.** Kết quả là bảng điểm cho từng benchmark, kèm kết luận: thay đổi là thật hay chỉ là nhiễu.
- **Điểm công bằng với tiếng Việt.**
  - Điểm *official* chấm đúng như benchmark gốc, để so với các kết quả đã công bố.
  - Điểm *fair* không phạt câu trả lời đúng nhưng viết theo một cách viết khác cũng hợp lệ. Hai cách đặt dấu thanh: *hòa* / *hoà*, *khỏe* / *khoẻ*, *thủy* / *thuỷ*. i/y: *kỹ* / *kĩ*, *công ty* / *công ti*. Unicode dựng sẵn hay tổ hợp. Số viết kiểu Việt (1.000; 2,5) hay bằng chữ ("hai mươi lăm").
  - Báo cáo tách riêng từng bước chuẩn hoá trên, để thấy điểm mất ở đâu.
- **Những thứ benchmark không đo:**
  - mô hình có trả lời bằng tiếng Việt không;
  - có lẫn chữ Hán hay từ tiếng Anh không;
  - có đúng nội dung nhưng sai dấu không ("xa hội" thay vì "xã hội"). Lỗi này thuộc về dữ liệu và huấn luyện, không phải lỗi chấm.
- **Bộ dữ liệu riêng** (camera, sự kiện bất thường) chỉ là một thư mục với một file JSONL, không phải viết code. Điểm tách được theo loại sự kiện hoặc theo camera (`--by event`).
- **Hỏi đáp trên video** kiểu TAR: mỗi câu hỏi một clip, gửi theo cách server đọc được (file, base64 hoặc http), và xem clip ngay trên trang web.
- **Bộ đánh giá giữ kín đáp án** vẫn chạy được: bộ đó không được chấm điểm, báo cáo đo những gì không cần đáp án (số câu trả lời, định dạng, ngôn ngữ, độ trễ, câu bị cắt), còn người bản ngữ đánh giá các câu trả lời.
- **Thẻ tiến độ** (Markdown) để dán vào tài liệu theo dõi chung trước mỗi buổi làm việc. Kèm một bảng câu trả lời đáng xem nhất để người bản ngữ đọc lại.
- **Một trang web cho cả đội** (`python -m vieval serve`): bảng xếp hạng, từng câu trả lời bên cạnh ảnh của nó, so sánh hai lần chạy từng câu một, chạy mới và trang duyệt cho người bản ngữ. Chính gói phục vụ trang này, nên dùng được ngay trong cụm GPU.

## Cài đặt

Phía đánh giá chỉ cần Python 3.10 trở lên, không cần gì thêm. vieval không có trên registry gói nào.

- **Chạy thẳng từ mã nguồn, không cài:** `python3 -m vieval <lệnh>` trong thư mục repo, hoặc trong thư mục bundle đã giải nén.
- **Cài thành gói:** build wheel một lần (`uv build --out-dir dist`), rồi chạy `pip install --no-index --no-deps dist/vieval-<version>-py3-none-any.whl` trong một virtual environment để có lệnh `vieval`.
- **Cụm GPU không có internet:** một file nén mang theo code, wheel và các bộ đánh giá, và từng file được kiểm ở phía bên kia (xem "Mang vào môi trường không có internet"). [docs/operations.md](docs/operations.md) (tiếng Anh) hướng dẫn chạy dưới dạng service, container, nâng cấp và quay về bản cũ.

## Đo được gì (chi tiết trong README.md)

- **MTVQA, phần tiếng Việt (884 câu).**
  - Script chấm chính thức (`scripts/acc.py`) bỏ dấu "." trong câu trả lời của mô hình nhưng giữ nguyên trong đáp án.
  - 190 đáp án (21,5%) có dấu chấm, nên không bao giờ chấm đúng được: giá tiền "890.000 đồng", mã "RD-2035 N1.E", hay dấu chấm cuối câu.
  - Điểm tối đa theo script chính thức chỉ là 78,5%.
- **ViInfographicVQA.**
  - Code chính thức dùng `Levenshtein.ratio`, không phải ANLS như bài báo mô tả.
  - Trả lời đúng một nửa đáp án được 0,5 điểm thay vì 0.
- **Chính đáp án chuẩn cũng viết lẫn hai kiểu.**
  - hòa/hoà, kỹ/kĩ: 0,2–1,7% số câu mà một mô hình viết nhất quán vẫn bị chấm sai.
  - OpenViVQA dev có 2,3% đáp án ở dạng Unicode tổ hợp (NFD).
- **Sáu mô hình từ 4B trở xuống, trên GPU (9/12/2026, 500 câu mỗi bộ).** Qwen3-VL-4B dẫn đầu MTVQA-vi (fair 39,6) và ViInfographicVQA (62,4 theo code chính thức); Qwen3-VL-2B dẫn đầu OpenViVQA (46,8). Trên VMMU, với 500 câu, mọi mô hình đều quanh mức ngẫu nhiên (25,9).
- **Toàn bộ bốn bộ, ba mô hình (10/12/2026, 8.326 câu mỗi mô hình, câu nào cũng được trả lời).** Mọi điểm nằm trong khoảng ±4 điểm của lượt 500 câu. Trên VMMU, Qwen3-VL-4B vượt mức ngẫu nhiên (31,0; khoảng tin cậy 95% 29,3–32,8); Qwen3-VL-2B và Cosmos3-Edge không phân biệt được với mức ngẫu nhiên.
- **Video TAR-Bench (10/12/2026).** Qwen3-VL-8B đạt 30,5 trên 10 task của TAR; bài báo của TAR công bố 30,9 (chi tiết ở phần TAR bên dưới).
- **Bộ dữ liệu riêng cần đủ lớn.**
  - 100 câu chỉ thấy được thay đổi từ khoảng 9–14 điểm trở lên.
  - 400 câu thấy được 4–7 điểm.
  - Hãy lên kế hoạch khoảng 4 câu hỏi cho mỗi clip.

## Chạy với mô hình của bạn

```bash
# Trên máy GPU: phục vụ mô hình, ví dụ bằng vLLM
vllm serve <model> --port 8000

# 1. Endpoint này hỗ trợ gì? (ảnh, structured outputs, bật/tắt thinking)
python -m vieval doctor --server http://localhost:8000/v1

# 2. Kiểm tra bộ dữ liệu
python -m vieval check bench/<ten-bo-du-lieu>

# 3. Chạy thử 20 câu, rồi chạy đủ
python -m vieval run --server http://localhost:8000/v1 --bench bench/<a> --bench bench/<b> --limit 20 --out runs/thu
python -m vieval run --server http://localhost:8000/v1 --bench bench/<a> --bench bench/<b> --out runs/ckpt-0100

# 4. Đọc kết quả: lần chạy đầu tiên là mốc so sánh
python -m vieval report runs/ckpt-0000 runs/ckpt-0100 --out report.html
python -m vieval card runs/ckpt-0000 runs/ckpt-0100       # thẻ tiến độ
python -m vieval review runs/ckpt-0100 --out review.csv    # 30 câu/benchmark cho người bản ngữ
```

- **API key:** endpoint cần key thì key lấy từ biến `VIEVAL_API_KEY` (hoặc `NVIDIA_API_KEY`, `OPENAI_API_KEY`) và chỉ gửi tới địa chỉ `--server`. Key mà server lặp lại trong thông báo lỗi được che khỏi mọi thứ lần chạy lưu và in ra.
- **Chạy tiếp được:** lần chạy bị dừng, bị lỗi hay bị Ctrl-C thì chạy lại đúng lệnh cũ: câu đã trả lời không hỏi lại, câu bị lỗi được hỏi lại.
- **Cấu hình được ghi lại và giữ nguyên:** run.json ghi cách sinh câu trả lời (mô hình, ngôn ngữ, system prompt, extra body, kiểu structured outputs, thinking, max tokens theo loại câu hỏi, cách gửi ảnh và video, temperature, seed) và SHA-256 của card và tập câu của từng bộ đánh giá. Chạy tiếp với cấu hình khác, hoặc sau khi file của bộ đánh giá đổi, sẽ bị từ chối; `--allow-changed-settings` vẫn cho chạy tiếp và ghi lại thay đổi. `score` đối chiếu file của bộ đánh giá với các mã băm đó: có thay đổi thì cảnh báo, còn `score --strict` thì từ chối.
- **Lệnh gọi lỗi là không có câu trả lời, không phải câu trả lời sai.** Câu đó không được tính vào điểm và không vào phép so sánh theo cặp, và lần chạy là *chưa đủ* (incomplete): run.json, metrics.json, báo cáo, thẻ tiến độ và trang web đều ghi rõ, kèm số câu. `--max-errors N` hoặc `N%` (mặc định 0) là số câu được phép không có câu trả lời mà lệnh vẫn thoát với mã 0; vượt quá thì `run` thoát với mã 3. `finished` chỉ được ghi khi mọi câu đều có câu trả lời.
- **Thử lại:** server bận (429, 5xx) hoặc không kết nối được thì được thử lại `--retries` lần (mặc định 3), sau khoảng chờ `Retry-After` của server hoặc khoảng chờ có jitter. Yêu cầu quá `--timeout` giây không có trả lời chỉ được thử lại một lần; câu trả lời đã bắt đầu về cũng phải về đủ trong khoảng thời gian đó, và câu trả lời quá 64 MB là lệnh gọi lỗi. Sau `--max-consecutive-failures` lệnh gọi liên tiếp (mặc định 20) không tới được endpoint, lần chạy dừng sớm và là *chưa đủ*. Không lệnh gọi nào đi theo redirect.
- **Media không có trên máy này:** trước khi gửi gì, lần chạy cảnh báo có bao nhiêu câu dùng ảnh hoặc clip không nằm trong thư mục của bộ đánh giá (hoặc `media_root` của nó), kèm vài đường dẫn đầu tiên. Ở chế độ file, các câu đó vẫn được hỏi vì server tự đọc đường dẫn; câu nào server trả lỗi thì được ghi ngay là `media not found on this machine: <đường dẫn>`, không thử lại và không tính vào `--max-consecutive-failures` (vẫn tính vào `--max-errors`). Ở chế độ base64, các câu đó lỗi mà không được gửi. Media gửi qua http (`--media-base-url`) không được tìm trên máy này.
- **Mỗi thư mục lần chạy một tiến trình:** `run`, `score` và các job của trang web giữ `<out>/.vieval.lock` khi làm việc. Tiến trình thứ hai bị từ chối và được báo ai đang giữ (máy, pid, lúc bắt đầu, lệnh). Khoá do một tiến trình đã chết trên chính máy này để lại thì được lấy lại kèm cảnh báo; khoá khác chỉ xoá bằng `--break-lock` khi bạn chắc tiến trình giữ nó đã không còn.
- **Ctrl-C** dừng lần chạy ngay: các yêu cầu đang chờ bị bỏ, run.json ghi *interrupted*, lệnh thoát với mã 130 (143 khi nhận SIGTERM) và không in traceback.
- **Cùng một tập câu:** `--limit N` (N từ 1 trở lên) luôn lấy cùng N câu (theo seed), nên các lần chạy so được với nhau từng câu một.
- **Dừng sớm khi server bỏ qua structured outputs:** nếu cần một chữ cái mà server trả về câu dài, lần chạy dừng ngay. Đổi `--so-style` (`structured` cho vLLM hiện tại, `guided` cho vLLM trước 0.12, bản đã bỏ các field `guided_*`; `none` để tắt).

### Mã thoát

Mọi lệnh dùng chung các mã thoát, nên script hay CI biết chuyện gì đã xảy ra:

| Mã | Ý nghĩa |
|---|---|
| 0 | Xong. Với `run`: mọi câu đều có câu trả lời, hoặc số câu lỗi nằm trong `--max-errors`. |
| 1 | Một bước kiểm tra phát hiện vấn đề: `check`, `verify`, `unpack`, `doctor`, `score --strict`, `health` (máy chủ không trả lời ok); hoặc một lỗi ngoài dự kiến. |
| 2 | Bị từ chối, hoặc dừng vì cấu hình sai; không gửi thêm gì. Tham số sai (đường dẫn không tồn tại, thư mục không phải benchmark hay lần chạy đã chấm, tên không có), server không trả danh sách mô hình khi không có `--model`, thiếu gói phụ `prepare`, thư mục lần chạy đang bị tiến trình khác khoá, thư mục chứa lần chạy của mô hình khác hoặc cấu hình khác, server bỏ qua structured outputs, file do vieval mới hơn ghi, `serve` thiếu token hoặc TLS cần có. Luôn là một dòng trên stderr, không bao giờ là traceback; lần chạy bị từ chối không để lại thư mục. |
| 3 | Chưa đủ: số câu không có câu trả lời vượt `--max-errors`, hoặc endpoint ngừng trả lời. Chạy lại đúng lệnh cũ để hỏi nốt. |
| 130 | Bị ngắt bằng Ctrl-C (143: SIGTERM). Chạy lại đúng lệnh cũ để chạy tiếp. |

### Video

Một câu có `"video": "<đường dẫn>"` là một yêu cầu với đúng một phần `video_url`, rồi đến câu hỏi. Server tự lấy khung hình. `--video-mode` chọn cách gửi clip:
- `file` (mặc định): URL `file://` để server tự đọc. Chạy vLLM với `--allowed-local-media-path` trỏ vào thư mục chứa clip.
- `base64`: gửi nguyên nội dung clip trong yêu cầu, khi server ở máy khác.
- `http`: `--media-base-url` cộng đường dẫn của câu, từ một server file tĩnh đặt cạnh clip (`python -m http.server --directory /data/videos 8080`).

```bash
# vLLM với video (cờ của các bản vLLM gần đây; hãy đối chiếu với phiên bản của bạn)
vllm serve <model> --port 8000 --max-model-len 32768 \
    --allowed-local-media-path /data/videos \
    --limit-mm-per-prompt '{"image": 0, "video": 1}' \
    --media-io-kwargs '{"video": {"num_frames": 32}}'
python -m vieval doctor --server http://localhost:8000/v1 --video /data/videos/<một clip>.mp4
```

**Server chỉ nhận clip** (`"image": 0` ở trên) từ chối ảnh đỏ của doctor. Có `--video` thì doctor vẫn kiểm tra tiếp: các bước kiểm tra structured outputs và thinking được hỏi không kèm ảnh, và khi server đọc được clip thì image input được đánh dấu `??` (server không đọc ảnh, không sao nếu bộ đánh giá chỉ có clip) và lệnh thoát với mã 0. Không có `--video` thì doctor dừng ở `NO image input`.

Thiết lập khung hình hoặc fps riêng của mô hình đi kèm mỗi yêu cầu qua `--extra-body`, ví dụ `'{"mm_processor_kwargs": {"fps": 2}}'` cho họ Qwen-VL.

### Bộ đánh giá không có đáp án

Một số bộ kiểm thử giữ kín đáp án. Thẻ ghi `"references": "withheld"` và mỗi câu có `"answers": []`; `check` chấp nhận, lần chạy không có gì khác. Bộ đó không có điểm: báo cáo, thẻ tiến độ và trang web ghi **unscored (references withheld)** và thay vào đó cho thấy:
- số câu đã trả lời và số lệnh gọi lỗi;
- với câu đóng: đọc được (`parsed`) và đúng định dạng yêu cầu (`valid`: Có/Không, một chữ cái, hoặc một khoảng `{"start", "end"}`);
- câu trả lời văn bản có đúng ngôn ngữ được hỏi không;
- câu bị cắt và độ trễ.

Người bản ngữ đánh giá các câu trả lời ở trang Duyệt; trang lần chạy cho biết người duyệt thấy bao nhiêu câu đúng. `"references": "partial"`: câu nào không có đáp án thì chỉ được đo, các câu khác được chấm.

## Giao diện web

`python -m vieval serve` đưa mọi lần chạy trong một thư mục lên một trang web. Giống phần còn lại của công cụ, nó chỉ dùng thư viện chuẩn của Python. Trang web là HTML, CSS và JavaScript thuần đi kèm trong gói: không CDN, không font web, không script từ bên ngoài, nên chạy được trong cụm GPU không có internet.

```bash
python -m vieval serve --runs runs --bench bench      # rồi mở http://127.0.0.1:8765/
# các lần chạy nằm trên máy GPU: mở đường hầm SSH từ máy của bạn, rồi mở http://localhost:8765/
ssh -L 8765:127.0.0.1:8765 <máy-gpu>
```

- **Bảng xếp hạng:** mọi lần chạy trên mọi bộ đánh giá. Mỗi ô là điểm fair kèm khoảng tin cậy 95%, điểm official bên cạnh và số câu. Ô của một lần chạy chưa đủ ghi lý do ngay bên dưới, ví dụ "12 câu thiếu clip/ảnh trên máy". Màu nền so sánh các lần chạy trong cùng một cột. Sắp xếp theo cột bất kỳ; chọn hai lần chạy để so sánh.
- **Lần chạy:** lần chạy chưa đủ liệt kê trước tiên vì sao các câu không có câu trả lời, mỗi lý do kèm cách xử lý: lệnh gọi lỗi theo loại (thiếu clip/ảnh trên máy, server từ chối, server không trả lời, câu trả lời không dùng được, địa chỉ trang không được gọi, máy này không gửi được), rồi các câu chưa hỏi, hoặc không có rollout Gym với lần chạy nhập từ Gym. Với từng bộ đánh giá: bảng điểm, điểm mất ở đâu (nguyên bản → NFC → cơ bản → dấu thanh → i/y → số, rồi các câu chỉ sai dấu), độ trung thành ngôn ngữ, tình trạng lần chạy, điểm theo loại câu hỏi và theo từng trường meta. Bên dưới là từng câu trả lời bên cạnh ảnh của nó:
  - lọc theo bộ đánh giá và theo trạng thái (sai, đúng, official ≠ fair, đúng trừ dấu, lỗi ngôn ngữ, không đọc được);
  - tìm trong câu hỏi, đáp án và câu trả lời. Gõ không dấu thì tìm được cả hai cách viết;
  - bấm vào một câu để xem ảnh cỡ lớn, prompt đã gửi và điểm sau từng bước chuẩn hoá.
- **So sánh:** bảng so sánh theo cặp (số điểm, khoảng tin cậy 95%, p, kết luận, thay đổi nhỏ nhất phát hiện được), rồi các câu đổi kết quả theo cả hai chiều, kèm ảnh.
- **Bộ đánh giá:** thẻ của từng thư mục: nguồn, giấy phép, các tập con, thước đo và cách chấm chính thức. Census chạy khi bấm nút, và bảng cho biết mỗi bộ phát hiện được thay đổi lớn đến đâu.
- **Chạy mới:** một endpoint máy chủ đã đăng ký, hoặc một máy chủ trên chính máy này; mô hình (lấy từ `/v1/models` của nó), structured outputs, thinking, các bộ đánh giá, số câu mỗi bộ, ngôn ngữ của prompt và tên lần chạy. Nút Doctor kiểm tra endpoint trước. Lần chạy trả lời và chấm điểm ở chế độ nền, trang hiển thị tiến độ; nút Dừng dừng ngay.
- **Duyệt:** người bản ngữ xem từng câu một, câu đáng xem nhất trước (cùng thứ tự với `vieval review`), cùng ảnh hoặc clip của câu đó (phím k để phát hoặc dừng), bấm Đúng, Sai hoặc Khó hiểu (phím 1, 2, 3) và ghi chú. Kết quả lưu vào `<lần chạy>/review.json`; trang lần chạy cho biết người duyệt đồng ý với điểm fair thường xuyên đến đâu, và với câu không có đáp án, người duyệt thấy bao nhiêu câu đúng.
- **Video:** clip phát ngay trong trang (máy chủ trả lời yêu cầu byte range nên tua được mà không phải tải hết). Danh sách câu trả lời hiện một khung hình của clip; clip không có trên đĩa thì hiện ô thay thế kèm đường dẫn.
- **Thẻ tiến độ:** `vieval card` cho hai lần chạy mới nhất, hoặc hai lần bất kỳ, có nút Sao chép.

**Truy cập và an toàn:**
- Mặc định chỉ nghe trên 127.0.0.1; dùng đường hầm SSH để mở từ máy khác.
- Mọi `--host` khác đều cần token và TLS:

  ```bash
  python -m vieval serve --runs runs --bench bench --host 0.0.0.0 \
      --token-file ~/.vieval-token --tls-cert cert.pem --tls-key key.pem
  ```

  Token lấy từ `--token-file` (nên `chmod 600`) hoặc biến `VIEVAL_TOKEN`; `--token` vẫn dùng được nhưng hiện ra trong `ps`. Máy chủ không bao giờ in token. Mở trang một lần với `https://<máy>:8765/?token=<token>`: máy chủ đặt một cookie phiên (HttpOnly, SameSite=Strict, Secure khi có TLS) rồi chuyển trình duyệt sang đúng địa chỉ đó nhưng không còn token. Sau đó trang, ảnh, video và API dùng cookie này; script thì gửi `Authorization: Bearer <token>`. Không địa chỉ nào khác nhận token. Không có TLS thì phải ghi rõ `--insecure-http`, nghĩa là bạn chấp nhận token đi qua mạng không mã hoá.
- Không có token thì máy chủ chỉ trả lời các yêu cầu gửi tới tên loopback, và chỉ nhận JSON gửi từ chính trang của nó.
- **Máy chủ mô hình:** trang Chạy mới chỉ gọi các endpoint bạn đăng ký, hoặc một địa chỉ trên chính máy này (không kèm key):

  ```bash
  python -m vieval serve --runs runs --bench bench --endpoint gpu=http://gpu-7:8000/v1 --endpoints endpoints.json
  # endpoints.json: {"hosted": {"url": "https://api.example.com/v1", "key_env": "HOSTED_API_KEY"}}
  ```

  Key được đọc từ biến mà mục đó ghi và chỉ gửi tới đúng scheme, host và port của endpoint đó; trang web không bao giờ thấy key, và không key nào khác trên máy chủ rời khỏi nó (`VIEVAL_API_KEY` và các biến tương tự là cho `vieval run`). Các lệnh gọi từ trang đi thẳng, không qua `http_proxy`/`https_proxy` (endpoint cần proxy thì dùng `vieval run`), không đi theo redirect, không tới địa chỉ link-local hay metadata (kiểm tra lại cả lúc kết nối), và lệnh gọi lỗi chỉ được báo bằng mã trạng thái, không bao giờ kèm nội dung server trả về; Doctor chỉ trích phần đầu câu trả lời của mô hình.
- Máy chủ xử lý tối đa 32 yêu cầu cùng lúc (yêu cầu thêm nhận 503 kèm `Retry-After`; khi dùng TLS thì kết nối thêm bị đóng ngay, trước bước bắt tay). Mỗi client có 30 giây để gửi xong một yêu cầu (kể cả bắt tay TLS), và kết nối không gửi gì trong 30 giây bị đóng.
- Ảnh và video chỉ được phục vụ khi một câu hỏi của bộ đánh giá nhắc tới chúng, trong thư mục của bộ đó (hoặc `media_root` của thẻ), không bao giờ thứ gì khác.
- **Khởi động lại.** Mỗi việc (job) bắt đầu từ trang được ghi vào `<run>/job.json`. Khi nhận SIGTERM hoặc Ctrl-C, `serve` dừng ngay các lần chạy, chờ tối đa 20 giây cho việc chấm điểm, đánh dấu từng việc là bị ngắt (interrupted) rồi thoát với mã 0, file không bao giờ ghi dở. Lần khởi động sau liệt kê các việc bị ngắt, và `serve --resume-jobs` chạy tiếp chúng từ chỗ đã dừng.
- **Nhật ký.** Nhật ký truy cập trên stderr (`--log-level`, `--log-format json` cho mỗi dòng một đối tượng JSON) không bao giờ chứa token, cookie hay key; nhật ký kiểm toán các việc và kết quả duyệt ở `<runs>/vieval-audit.jsonl`. Sau một proxy có xác thực, `--user-header X-Remote-User` ghi tên người dùng.
- **Sức khoẻ.** `GET /healthz` không cần token và chỉ trả lời ok, stopping hoặc unavailable; `vieval health` dùng nó cho container. Khi không có trả lời, lệnh nói lý do cho từng địa chỉ (connection refused, một chứng chỉ không được tin...); `--cafile cert.pem` tin chứng chỉ của chính server khi lệnh kiểm tra chứng chỉ, như khi thăm dò một máy khác.
- **Giới hạn.** `--max-jobs` (mặc định 3), `--cache-mb` (mặc định 256), `--max-base64-mb` (mặc định 32).
- **Triển khai.** `deploy/` có Dockerfile gọn chạy không cần root, unit systemd đã gia cố, ví dụ compose và cấu hình nginx.
- Trang không bao giờ chạy lệnh shell: lần chạy mới gọi đúng các hàm Python mà `vieval run` dùng, dưới cùng khoá thư mục.
- Điểm được đọc lại khi file của lần chạy thay đổi, nên lần chạy xong từ dòng lệnh hiện lên mà không cần khởi động lại.
- Điểm của một lần chạy chỉ bị coi là "đã cũ" khi câu trả lời thay đổi sau lần chấm: `metrics.json` ghi SHA-256 của `predictions.jsonl`, nên lần chạy chép sang máy khác vẫn hiện như cũ, dù bản chép mang thời điểm sửa file nào.
- Giao diện có tiếng Anh và tiếng Việt (nút EN/VI ở góc trên), theo chế độ sáng hoặc tối của hệ thống.

## Tài liệu (tiếng Anh)

- [docs/configuration.md](docs/configuration.md): mọi lệnh, cờ và biến môi trường.
- [docs/api.md](docs/api.md): mọi route của ứng dụng web, quyền truy cập và mã trạng thái.
- [docs/operations.md](docs/operations.md): cài đặt (cả khi không có mạng), nâng cấp, sao lưu, khởi động lại và chạy tiếp, quay về bản cũ, xử lý sự cố.
- [docs/reverse-proxy.md](docs/reverse-proxy.md): đặt nginx phía trước, TLS, `--user-header`.
- [docs/quality.md](docs/quality.md): các đợt review, audit và rà soát edge case, và mỗi đợt tìm ra những gì.
- [SECURITY.md](SECURITY.md): mô hình đe doạ, những gì được và không được bảo vệ, cách báo lỗi bảo mật.
- [CONTRIBUTING.md](CONTRIBUTING.md): nguyên tắc, các bước kiểm tra, cách đóng góp một thay đổi.

## File và định dạng

Thư mục một lần chạy có `run.json` (cách sinh câu trả lời, từ file bộ đánh giá nào, trạng thái và số câu), `predictions.jsonl` (mỗi dòng một câu trả lời, ghi thêm dần), `scores.jsonl` và `metrics.json` (sau `score`), `review.json` (kết quả duyệt) và `.vieval.lock` khi có tiến trình đang làm việc trong đó.

- **Ghi trọn vẹn:** mọi file JSON được ghi ra file tạm bên cạnh, đẩy xuống đĩa rồi đổi tên đè lên file cũ: dù máy sập hay đầy đĩa, file vẫn là bản cũ hoặc bản mới, không bao giờ dở dang. `predictions.jsonl` được ghi thêm từng dòng; dòng bị cắt dở thì bị bỏ qua và câu đó được hỏi lại khi chạy tiếp.
- **Chính sách định dạng (N-1):** `run.json`, `metrics.json`, `benchmark.json` và `review.json` ghi `"format": N` (hiện là 1). vieval đọc định dạng của chính nó và mọi định dạng cũ hơn; file không có `format` là định dạng 0 (vieval 0.1). File có định dạng mới hơn bị từ chối với thông báo *written by a newer vieval (format N); upgrade*, không bao giờ bị đọc sai. Định dạng chỉ đổi khi một bản vieval cũ sẽ đọc sai file, và mỗi bản phát hành đọc được ít nhất định dạng của bản trước nó (N-1). Hãy nâng cấp phía không có internet trước: thư mục bộ đánh giá do vieval mới hơn chuẩn bị có thể mang định dạng mới hơn.

## Bộ dữ liệu riêng

```bash
python -m vieval new bench/camera-kpi     # tạo thẻ và 4 câu mẫu để thay
python -m vieval check bench/camera-kpi
```

Mỗi câu là một dòng JSON:

```json
{"id": "camera-kpi/test/0007", "task": "yes_no", "question": "Có người đi xe máy trên vỉa hè không?",
 "image": "media/0007.jpg", "answers": ["Có"], "meta": {"camera": "cam-01", "event": "sidewalk"}}
```

**Các loại câu hỏi (`task`):**
- `short`: một từ hoặc cụm từ;
- `choice`: chọn chữ cái, kèm `choices`;
- `yes_no`;
- `open`: một hoặc vài câu, chấm bằng token F1;
- `temporal`: khoảng thời gian `{"start","end"}`, chấm bằng IoU.

Video lớn để nguyên chỗ cũ: khai báo `media_root` trong thẻ.

**Trường không bắt buộc:**
- `question_<lang>` trong một câu, ví dụ `question_en`: cùng câu hỏi bằng ngôn ngữ khác; lần chạy bằng ngôn ngữ đó (`--lang en`) sẽ hỏi câu này.
- `"prompts"` trong thẻ: mẫu prompt theo ngôn ngữ và loại câu hỏi. `"{question}"` gửi nguyên câu hỏi đã có sẵn chỉ dẫn trả lời, vieval không thêm chỉ dẫn nào nữa.
- `"references"` trong thẻ: `"withheld"` hoặc `"partial"` (xem phần "Bộ đánh giá không có đáp án").

**TAR** (bộ hỏi đáp video về bất thường giao thông của NVIDIA) vào bằng `from-tar`: một bộ dev lấy từ dữ liệu huấn luyện của TAR (có đáp án), hoặc file kiểm thử của TAR-Bench hay bản dịch giữ `question_en` bên cạnh `question` (đáp án rỗng thì bộ đó không được chấm). Câu hỏi của TAR đã có sẵn chỉ dẫn trả lời nên được gửi nguyên văn. `--lang en` dùng câu hỏi tiếng Anh.

`experiments/tar_official.py` tính điểm theo đúng luật trong `evaluate.py` của TAR (viết lại, không chạy code của TAR), kể cả BERTScore, và đặt cạnh điểm của vieval.

Đã chạy thật trên GPU ngày 2026-12-10 với 4 model trên bộ TAR-Bench test bằng tiếng Anh:
- Qwen3-VL-8B đạt 30,5 điểm (trung bình 10 task); bài báo của TAR công bố 30,9.
- Điểm câu đóng của vieval trùng với luật của TAR ở từng câu.
- Gửi clip dạng file, base64 hay http, hoặc chạy qua NeMo Gym, đều cho cùng kết quả trong phạm vi nhiễu.

Chi tiết ở `experiments/results/gpu-2026-12-10-video/`.

## Mang vào môi trường không có internet

Trên máy có mạng, mỗi bộ công khai được tải theo đúng giấy phép của nó, ở một commit cố định của kho dữ liệu trên Hugging Face (`vieval list` cho thấy commit đó; thẻ benchmark ghi lại trong `prepared_from.revision`). Đó là các commit mà những lần chạy tham chiếu ngày 9/12/2026 đã dùng: chuẩn bị lại bằng vieval này, file split ra giống hệt từng byte (SHA-256 có trong thẻ).

```bash
pip install "./vieval-<version>-py3-none-any.whl[prepare]"   # wheel của vieval (uv build) kèm datasets, pillow, huggingface_hub
python -m vieval prepare <ten> --out bench
python -m vieval pack --bench bench/<ten> --bench bench/camera-kpi --out vieval-bundle.tar.gz
```

Bên trong, giải nén rồi kiểm tra từng file theo SHA-256 trong manifest của bundle:

```bash
mkdir -p /data/vieval && tar -xzf vieval-bundle.tar.gz -C /data/vieval
cd /data/vieval && python -m vieval verify .
```

Manifest của mỗi bundle có tên riêng (`MANIFEST-<ngày>-<id>.json`), nên giải nén bundle này vào thư mục của bundle khác vẫn giữ cả hai. `verify <thư mục>` kiểm tra mọi manifest tìm thấy, và báo mọi file không manifest nào liệt kê nằm trong `vieval/`, `wheels/` hay thư mục benchmark mà một bundle đã mang: một module bị cài thêm, một split thừa. Benchmark được gửi lại trong bundle sau thì được kiểm tra theo bundle mới nhất. Bộ nhớ đệm bytecode của Python (`vieval/__pycache__`) phải biên dịch ra từ đúng mã nguồn đã kiểm tra; nếu do một Python khác ghi, hãy xoá các thư mục `__pycache__` hoặc kiểm tra bằng chính Python đó. Thư mục từ bundle làm trước 0.1.0 (một `MANIFEST.json`) vẫn kiểm tra được như vậy.

Những bundle sau chỉ cần dữ liệu (`pack --no-code`). Khi đó dùng `python -m vieval unpack <bundle> --to <thư mục>`: lệnh này kiểm tra xong mới giải nén.

## NeMo Gym

Cách chấm điểm của vieval cũng chạy được như một môi trường NeMo Gym, trong `gym/` (cố định nemo-gym 0.7.0): resources server `vieval_vqa` và bốn benchmark (MTVQA-vi, ViInfographicVQA, VMMU, OpenViVQA dev).
- Mỗi dòng của Gym hỏi đúng những gì `vieval run` hỏi, và điểm thưởng (reward) của Gym chính là điểm của vieval (mặc định là điểm fair; có thể chọn official hoặc train).
- Các rollout của Gym được chuyển lại thành một thư mục run của vieval, nên `score`, `report`, `compare`, `card` và trang web đều dùng được.

```bash
python -m vieval export-gym --bench bench/mtvqa-vi --out mtvqa_vi.jsonl --limit 500   # câu hỏi của benchmark -> dòng của Gym
python -m vieval import-gym results/rollouts.jsonl --out runs/<model>-gym --score     # rollout của Gym -> thư mục run
```

`python -m vieval.gymio export|import` là cùng một lệnh. Mỗi dòng hỏi những gì một lần `vieval run` mặc định hỏi, kể cả ràng buộc với câu hỏi đóng; khác biệt duy nhất là thinking: tắt trong các dòng, còn lần chạy mặc định không gửi công tắc nào. `vieval compare` báo khi một lần chạy Gym và một lần chạy vieval không được sinh với cùng thiết lập. Cài đặt, bốn benchmark, các quy ước đo và phép kiểm tra tương đương (0 khác biệt trên 12.000 câu trả lời): [gym/README.md](gym/README.md) (tiếng Anh).

## Đọc báo cáo

- **So sánh luôn dùng điểm fair.** Điểm official đặt cạnh để đối chiếu với kết quả đã công bố.
- **"no evidence of a change" nghĩa là nhiễu,** dù chênh nhiều điểm. Lệnh `power` cho biết trước mỗi benchmark phát hiện được thay đổi nhỏ nhất là bao nhiêu điểm.
- **Hai lần chạy không cùng thiết lập sẽ được báo.** Khi hai lần chạy khác nhau về structured outputs, thinking, ngôn ngữ prompt, system prompt, temperature, extra body, hay max tokens và prompt của một benchmark, báo cáo, `compare`, progress card và trang web đều nói rõ: thay đổi giữa chúng có thể đến từ các thiết lập đó.
- **Phần "Where the points go":**
  - bước `+tone` hoặc `+i/y` lớn nghĩa là bộ chấm gốc đang chấm sai câu trả lời đúng;
  - cột `+diacritics only` lớn nghĩa là mô hình biết đáp án nhưng viết sai dấu.

Agent lập trình (Claude Code và các agent khác) chạy được toàn bộ quy trình theo `skills/vi-vlm-eval/SKILL.md`.

## Trạng thái

- **Kiểm thử:** bộ test chỉ dùng dữ liệu tổng hợp. CI chạy lint, kiểm tra kiểu và toàn bộ test trên Python 3.10, 3.12 và 3.13 ở mỗi commit, rồi build wheel (trên GitLab là `.gitlab-ci.yml`, trên GitHub là `.github/workflows/ci.yml`).
- **Chạy thật:** trên vLLM với GPU L40S: sáu mô hình trên các bộ ảnh, bốn mô hình trên video TAR-Bench.
- **Đã được rà soát:** hai lần review độc lập, một đợt audit sẵn sàng production cùng một lượt sửa tiếp theo, và một đợt rà soát edge case với mỗi khu vực một agent. Mọi lỗi tìm ra đều đã được sửa và có test. Chi tiết từng đợt có trong [docs/quality.md](docs/quality.md) (tiếng Anh).
- **Giấy phép:** Apache License 2.0 (`LICENSE`). `NOTICE.md` ghi giấy phép riêng của từng benchmark công khai (vài bộ chỉ cho mục đích phi thương mại) và font của teaser. Bộ đánh giá, lần chạy và bundle có thể chứa dữ liệu có bản quyền hoặc của đối tác, nên không bao giờ vào repo.
