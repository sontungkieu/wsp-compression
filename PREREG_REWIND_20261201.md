# Đăng ký trước — campaign rewind cùng pha 01/12

Viết 00:20 ICT ngày 01/12/2026, **trước khi** `plan-01-rewind.json` được compile và trước khi
đọc bất kỳ outcome nào của lane rewind. Mọi con số dẫn ra dưới đây để tạo động cơ, không
phải để chọn arm, chọn đề hay chọn donor.

Mục đích: biến campaign đêm nay thành một phép kiểm có thể sai, thay vì một bảng kết quả
mô tả. Ba mệnh đề dưới đây phải đứng hoặc đổ độc lập với việc arm nào thắng.

---

## 1. Phân rã trạng thái và hai hàm mục tiêu

Viết trạng thái sau token $t$ là $S_t=(K_t,C_t,M_t)$: $K$ là attention KV, $C$ là cửa sổ
convolution ngắn, $M$ là recurrent matrix. Chuyển tiếp $S_{t+1}=F(x_{t+1},S_t)$; readout
$p(y\mid S_t)$. Can thiệp $I$ thay một nhóm bằng donor ở vị trí khác, giữ nguyên token,
vị trí receiver, marker và seed hậu can thiệp.

Hai hàm:

- $D(S,S')=\mathrm{TV}\big(p(y_{t+1}\mid S),\,p(y_{t+1}\mid S')\big)$ — khoảng cách phân
  phối quan sát được ngay sau can thiệp.
- $B(S)=\Pr(\text{đúng}\wedge\text{EOS}\le\text{cap}\mid S)$ — kết cục hành vi dưới cùng
  marker, cùng sampler, cùng trần token.

**Mệnh đề A (phân ly).** $D$ không phải thống kê đủ cho $B$: thứ tự arm theo mức giảm $D$
không trùng thứ tự theo $\Delta B$.

Bằng chứng tạo động cơ, panel 26/11, 64 đề: khôi phục conv+KV đưa TV còn lại từ 0,004025
xuống 0,000684 (giảm ~83%), khôi phục conv+matrix chỉ xuống 0,003854 (giảm ~4%); nhưng
đúng+EOS so pulse là $+0{,}00$ [$-5{,}86$, $5{,}47$] cho conv+KV và $+7{,}42$ [$0{,}78$,
$14{,}06$] điểm cho conv+matrix ở cap 256. Nhóm cache sửa phân phối token đầu tốt nhất
không phải nhóm sửa hành vi. Mệnh đề A đã có bằng chứng riêng; campaign này kiểm nó có
tái lập trên chuỗi lặp tự nhiên hay không, không kiểm lại từ đầu.

**Mệnh đề B (chi phí không nhất quán).** $B$ không đơn điệu theo $d(S,S^\star)$. Khôi phục
một nhóm trong khi nhóm khác còn bị nhiễu tạo trạng thái không nhất quán, có thể tệ hơn
giữ nguyên nhiễu. Dấu hiệu yếu đã thấy ở panel 26/11 (conv-only 195 so pulse 201 trên 256
lượt, CI riêng chứa 0). Đây là giả thuyết thăm dò, báo riêng, không dùng để chốt.

**Mệnh đề C (điểm bất động).** Nếu chuỗi lặp là chu kỳ exact chu kỳ $p$ và trạng thái cũng
tuần hoàn theo $p$ thì $F^p$ là đồng nhất trên quỹ đạo, nên donor cách đúng một chu kỳ
(`one_cycle`) là can thiệp rỗng, còn donor ở đầu chuỗi lặp (`aligned`, cách $\ge 5p$) thì
không. Đảo lại: nếu sai khác đo được giữa `aligned` và `one_cycle` là đáng kể ở nhóm $M$
và $K$, thì chuỗi lặp exact về token **không** tuần hoàn về trạng thái — tức state drift —
và mô hình không phải Markov theo token trong đoạn lặp.

Mệnh đề C là phần mới. Nó phát biểu một điều có thể sai và có hệ quả trực tiếp: nếu đúng,
mọi can thiệp "rewind theo thời gian" trong vòng lặp đều yếu về nguyên tắc, không phải vì
nhiễu hay vì thiếu token, mà vì quỹ đạo là điểm bất động xấp xỉ.

### Hệ quả giải tích cho lane conv

Nếu cửa sổ conv chỉ phụ thuộc $h_{t-L+1..t}$ và $p>L$, thì $C_t$ và $C_{t-p}$ chỉ khác nhau
qua drift của $h$ trong $L$ bước. Vì vậy:

- `aligned_conv` và `one_cycle_conv` gần như trùng nhau **theo cấu trúc**, không theo kết quả.
  Cặp này là **đối chứng rỗng dựng sẵn**: chênh lệch đo được giữa hai arm này là ước lượng
  trực tiếp của sàn nhiễu cho mọi cặp donor khác.
- Mọi hiệu ứng của cặp `aligned` so `one_cycle` ở `both` phải quy về $M$ (và $K$ nếu có), không
  quy được về $C$.

Ghi nhận này phải kiểm bằng `state_digest` trên hai donor trước khi diễn giải, không giả định.

---

## 2. Đối chiếu đã đăng ký

Các cặp này đã nằm trong `CONTRASTS` của `repetition_phase_rewind.py`, nên không cần sửa code.

| # | Đối chiếu | Dự đoán có hướng | Vai trò |
|---|---|---|---|
| 1 | `aligned_both` − KEEP | > 0 | hiệu ứng chính |
| 2 | `aligned_matrix` − KEEP | > 0 | mệnh đề A trên chuỗi lặp |
| 3 | `aligned_conv` − KEEP | ≈ 0 | đối chứng rỗng |
| 4 | `aligned_both` − `question_both` | > 0 | giá trị của trạng thái tích lũy so trạng thái chỉ có câu hỏi |
| 5 | `aligned_matrix` − `one_cycle_matrix` | > 0 | **mệnh đề C: drift** |
| 6 | `aligned_both` − `one_cycle_both` | > 0 | mệnh đề C, dạng gộp |
| 7 | `aligned_both` − TRIM | > 0 | so baseline cắt text |
| 8 | `aligned_both` − RESTART | > 0 | so giải lại từ đầu (chỉ profile depth) |
| 9 | `aligned_conv` − `one_cycle_conv` | ≈ 0 | sàn nhiễu, hệ quả giải tích |
| 10 | `aligned_matrix` − `question_matrix` | > 0 | matrix tích lũy so matrix sau câu hỏi |
| 11 | `aligned_both` − `question_both` ở lane permuted | ≈ 0 | tương tác với cấu trúc lặp |

Đối chiếu 9 là quan trọng nhất về mặt phương pháp: nó cho biết cặp 5 và 6 có vượt sàn nhiễu
hay không, mà không cần giả định phân phối.

Đối chiếu 11 dùng lane stress permuted (plan-02): cùng multiset token, cùng motif cuối, khác
thứ tự. Ở đó quỹ đạo không phải điểm bất động, nên dự đoán đảo: `aligned` so `question`
mất tác dụng riêng, `one_cycle` có thể có tác dụng. Nếu cả hai lane cho cùng một bức tranh
thì mệnh đề C sai và phần lặp của bài phải thu hẹp lại thành "can thiệp dịch thời gian yếu
ở mọi nơi", không phải "yếu vì điểm bất động".

---

## 3. Luật phân tích

- **Đơn vị ghép cặp là đề**, không phải lượt. Mỗi đề có một outcome cho mỗi arm; tỷ lệ báo
  trên số đề, không trên số lượt, để CI không bị hẹp giả do lặp draw.
- **Outcome chính**: đúng cả hai số và EOS trong cap (2048 cho core/phase, 4096 cho depth).
  Tách bốn thành phần: sai số, đúng nhưng chưa EOS, chạm cap, và đúng+EOS.
- **Outcome phụ về lặp**: motif có tái lặp sau can thiệp không, motif mới xuất hiện, đóng tự
  nhiên. Báo cùng bảng với outcome chính, không thay thế.
- **CI**: bootstrap ghép theo đề, 10.000 mẫu, seed cố định ghi trong summary; báo cả số lượt
  thắng/thua từng chiều, không chỉ hiệu ứng trung bình.
- **Tách dev/eval**: canary chỉ chọn từ shard có `-dev-` trong tên; eval không bao giờ dùng
  để chọn donor, chọn arm hay chọn đề.
- **Không chọn theo outcome**: donor xác định bằng vị trí token (`question`=0,
  `aligned`=`whole_period_start`, `one_cycle`=độ dài prefix trừ một motif).
- **Đa phép kiểm**: 11 đối chiếu. Báo giá trị thô và Holm; các đối chiếu 1, 5, 6, 9 là
  hướng đã đăng ký trước nên đọc là chính, phần còn lại là thăm dò.
- **Cohort**: nếu một profile không đủ token còn lại, tỷ lệ của profile đó tính trên cohort
  của nó và ghi rõ; so giữa profile chỉ trên giao theo đề và source draw, kiểm lại trajectory
  đối chứng vì hình dạng batch có thể đổi.

---

## 4. Điều kiện phủ định

Ghi trước để không thể diễn giải sau:

1. Nếu `aligned_matrix` − `one_cycle_matrix` (đối chiếu 5) có CI chứa 0 **và** đối chiếu 6
   cũng vậy, thì mệnh đề C không được dùng làm đóng góp; phần lặp chỉ còn là mô tả.
2. Nếu `aligned_conv` − `one_cycle_conv` (đối chiếu 9) lớn tương đương đối chiếu 5, thì sàn
   nhiễu giải thích hết và không kết luận được gì về drift.
3. Nếu `aligned_matrix` − KEEP (đối chiếu 2) không vượt 0 rõ ràng, thì phân ly A không tái
   lập trên chuỗi lặp tự nhiên; bài vẫn giữ A trên READ synthetic nhưng phải nói rõ giới hạn.
4. Nếu lane permuted cho cùng dấu và cùng độ lớn với lane periodic, thì tương tác với cấu
   trúc lặp không tồn tại và đối chiếu 11 bị bỏ.

---

## 5. Việc còn thiếu, cần một wave rất rẻ

**Đo drift trạng thái trực tiếp.** Mệnh đề C hiện chỉ suy ra từ chênh lệch hành vi. Đo trực
tiếp rẻ hơn nhiều và không cần rollout: chọn một trajectory dev có motif exact $\ge 5$ chu kỳ,
chạy lại prefix một lần, ghi `state_digest` và tensor của $K$, $C$, $M$ tại $t$, $t-p$,
$t-2p$, …, chuẩn hoá theo norm của trạng thái. Dự đoán: drift tương đối của $M$ lớn nhất và
tăng đơn điệu theo số chu kỳ; $C$ gần như bằng 0 (đúng theo hệ quả giải tích); $K$ trung gian.
Chi phí một lượt forward trên prefix, cỡ vài phút GPU, một job.

Wave này chưa viết vì cần quyền ghi lên node để đồng bộ worker mới. Khi access trở lại, nó
đứng trước mọi wave mở rộng seed: nếu drift $M$ đo được trực tiếp và đơn điệu, mệnh đề C
được chống đỡ bằng một phép đo cơ học, không chỉ bằng chênh lệch outcome.

---

## 6. Ghi chú vận hành

- Không đổi `DEADLINE`, không đổi cap, không thêm seed trước khi đóng cohort chính.
- Compute chạy tới 09:10 ICT nhưng quyền đọc/ghi node hết 04:30 ICT. Mọi thứ cần đọc trong
  đêm phải xong và có summary ghi ra đĩa trước 04:20.
- Kết quả nằm trên shared storage; nếu không kịp đọc trong đêm, lần đọc sau chỉ có thể vào
  cửa sổ 21:30–04:30 kế tiếp. Vì vậy reporter phải ghi summary tăng dần, không đợi hết campaign.
