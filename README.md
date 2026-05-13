## DIP
# CST-YOLO
Saigon University, Ho Chi Minh City, Vietnam<br/>
**2026 Phân Tích Và Xử Lý Ảnh**<br/>
Professor: **Phạm Thế Bảo** <br/>
Student: **Ngô Đông Ất - 3123410014** <br/>
**Target:** Tùy biến và chuẩn hóa quy trình huấn luyện, đánh giá mô hình CST-YOLO trên các tập dữ liệu tế bào máu để sẵn sàng triển khai trên môi trường GPU (Rented VM). <br/>

## Personal information
**Phạm Thế Bảo**<br/>
**Saigon University, Vietnam**<br/>
E-mail: ptbao@sgu.edu.vn<br/>

## Cấu trúc thư mục dự án

```text
CST-YOLO/
├── cfg/                  # Thư mục chứa cấu hình mô hình (cst-yolo.yaml)
├── data/                 # Thư mục chứa cấu hình dataset và hyperparameter
├── datasets/             # Thư mục lưu trữ dữ liệu huấn luyện và kiểm thử
├── experiments/          # Các kết quả thực nghiệm và kịch bản phân tích
├── heatmaps/             # Thư mục lưu biểu đồ heatmap
├── models/               # Chứa các file định nghĩa kiến trúc mô hình (YOLO, v.v.)
├── runs/                 # Lưu kết quả huấn luyện (training logs, weights, metrics)
├── scripts/              # Các script hỗ trợ tự động hóa (train_gpu.ps1, preflight_check.py)
├── utils/                # Các module tiện ích (dataset.py, general.py, v.v.)
├── train.py              # Script chính để huấn luyện mô hình
├── test.py               # Script kiểm tra hiệu năng (validation)
├── detect.py             # Script dùng để suy luận (inference) trên dữ liệu mới
├── export.py             # Export mô hình sang các định dạng khác
└── requirements.txt      # Danh sách các thư viện cần cài đặt
```

## Datasets (Dữ liệu)
Bạn cần tải các tập dữ liệu sau và giải nén vào thư mục `datasets/` trước khi tiến hành huấn luyện. Cấu hình đường dẫn cho các tập dữ liệu đã được cấu hình sẵn trong thư mục `data/` (ví dụ: `data/cbc.yaml`, `data/bccd.yaml`, v.v.).

- **Blood Cell Count and Detection (BCCD)**: [Tải tại đây](https://github.com/Shenggan/BCCD_Dataset)
- **Complete Blood Count (CBC)**: [Tải tại đây](https://github.com/MahmudulAlam/Complete-Blood-Cell-Count-Dataset)
- **Blood Cell Detection (BCD)**: [Tải tại đây](https://www.kaggle.com/datasets/adhoppin/blood-cell-detection-datatset)

---

## Quy trình thực nghiệm & Hướng dẫn sử dụng GPU

Dự án đã được tối ưu và thiết lập sẵn cho việc thuê và sử dụng GPU trên các nền tảng (Cloud GPU VM).

### 1. Kiểm tra nhanh trên máy cá nhân (Local)
Trước khi đưa lên GPU, hãy chạy các bài kiểm tra nhẹ để đảm bảo môi trường và đường dẫn hoạt động:
```powershell
python scripts/preflight_check.py --data data/cbc.yaml
python test.py --data data/cbc.yaml --weights runs/train/smoke-cbc/weights/best.pt --img 640 --batch 4 --device cpu
```
Nếu các bước này chạy thành công mà không báo lỗi đường dẫn, bạn đã sẵn sàng chuyển sang GPU.

### 2. Thiết lập trên máy ảo GPU thuê (Rented GPU VM)
Clone (hoặc copy) dự án lên máy ảo và cài đặt các thư viện cần thiết:
```bash
pip install -r requirements.txt
```

Cài đặt PyTorch phiên bản hỗ trợ GPU tương ứng với phiên bản CUDA trên máy. Ví dụ với CUDA 11.8:
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

Kiểm tra xem PyTorch đã nhận diện GPU thành công chưa:
```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.version.cuda)"
```
*(Kết quả mong muốn: `True` cho `torch.cuda.is_available()`)*

### 3. Huấn luyện mô hình (Training)
Bạn **nên** chạy thử một vòng lặp nhỏ (smoke run) để xác nhận mọi thứ (đọc ghi file, RAM GPU) hoạt động ổn định trên GPU trước khi bắt đầu train thật:
```bash
python train.py --epochs 1 --workers 2 --batch-size 4 --data data/cbc.yaml --img-size 640 640 --cfg cfg/training/cst-yolo.yaml --device 0 --name sanity-gpu --hyp data/hyp.scratch.p5.yaml --exist-ok
```

Sử dụng script PowerShell đã chuẩn bị để tiến hành huấn luyện toàn diện một cách tự động và gọn gàng:
```powershell
pwsh ./scripts/train_gpu.ps1 -Data data/cbc.yaml -Device 0 -BatchSize 16 -Workers 8 -Epochs 150 -Name cst-yolo-cbc
```

Nếu quá trình bị gián đoạn vì bất kỳ lý do gì, có thể tiếp tục (resume) lại bằng lệnh:
```powershell
pwsh ./scripts/train_gpu.ps1 -Resume
```

> **Lưu ý quan trọng**:
> - File cấu hình Dataset đã được chuẩn bị với đường dẫn tương đối (ví dụ: `data/cbc.yaml`). Tuyệt đối không dùng đường dẫn tuyệt đối (C:\...) để tránh lỗi khi chuyển môi trường.
> - Các bản sửa lỗi tương thích với hành vi tải mô hình mới nhất của PyTorch (ví dụ: cảnh báo `weights_only`) đã được tôi khắc phục sẵn trong `utils/general.py` và `utils/datasets.py`.

---

## Thông tin tác giả CST-YOLO Gốc

*Dự án được xây dựng dựa trên Source code nguyên bản của bài báo: "CST-YOLO: A Novel Method for Blood Cell Detection Based on Improved YOLOv7 and CNN-Swin Transformer" (ICIP 2024). Tác giả chính: Ming Kang.*
*Bài báo có thể tải tại [IEEE Xplore](https://ieeexplore.ieee.org/document/10647618) hoặc [arXiv](https://arxiv.org/abs/2306.14590).*

<div style="display:flex;justify-content: flex-start; gap: 10px; margin-bottom: 20px; margin-top: 20px;">
<a href="https://github.com/mkang315/CST-YOLO"><img src="https://img.shields.io/static/v1?label=GitHub&message=Code&color=black&logo=github"></a>
<a href="https://github.com/mkang315/CST-YOLO"><img alt="Build" src="https://img.shields.io/github/stars/mkang315/CST-YOLO"></a> 
<a href="https://huggingface.co/mkang315/CST-YOLO"><img src="https://img.shields.io/static/v1?label=%F0%9F%A4%97%20Hugging%20Face&message=Model&color=yellow"></a>
<a href="https://arxiv.org/abs/2306.14590"><img alt="Build" src="https://img.shields.io/badge/arXiv%20paper-2306.14590-b31b1b.svg"></a>
</div>

### Referencing Guide
Nếu bạn sử dụng cấu trúc mạng nguyên bản, vui lòng trích dẫn bài báo gốc:
```bibtex
@inproceedings{Kang24Cstyolo,
  author = "Ming Kang and Chee-Ming Ting and Fung Fung Ting and Rapha{\"e}l C.-W. Phan",
  title = "Cst-yolo: A novel method for blood cell detection based on improved yolov7 and cnn-swin transformer",
  booktitle = "Proc. IEEE Int. Conf. Image Process. (ICIP)",
  address = "Abu Dhabi, UAE, Oct. 27--30",
  pages = "3024--3029",
  year = "2024"
}
```

### License & Copyright
Dự án được phát hành dưới giấy phép GNU General Public License v3.0. Phần lớn các mã tiện ích được tham khảo từ [YOLOv7](https://github.com/WongKinYiu/yolov7) và [Swin Transformer](https://github.com/microsoft/Swin-Transformer).
