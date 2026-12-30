# Xây dựng mô hình CNN phân loại bệnh trên lá nho

Đồ án chuyên ngành xây dựng mô hình mạng nơ-ron tích chập (Convolutional Neural Network - CNN) cơ bản để phân loại hình ảnh lá nho thuộc bộ dữ liệu **Grape Leaf Disease**.

## 1. Giới thiệu

Mục tiêu của dự án là xây dựng, huấn luyện và đánh giá mô hình CNN có khả năng phân loại hình ảnh lá nho thành 4 nhóm:

| Nhãn | Tên lớp | Ý nghĩa |
|---|---|---|
| 1 | `Black Measles` | Bệnh sởi đen |
| 2 | `Black Rot` | Bệnh thối đen |
| 3 | `Healthy` | Lá khỏe mạnh |
| 4 | `Isariopsis Leaf Spot` | Bệnh đốm lá nho |

Mô hình được xây dựng từ đầu bằng TensorFlow/Keras, không sử dụng MobileNetV2 hay mô hình học trước (pre-trained model).

## 2. Dữ liệu

Dự án sử dụng bộ dữ liệu Grape Leaf Disease gồm **9.027 hình ảnh**:

- Tập huấn luyện (`Train`): 8.124 ảnh.
- Tập kiểm tra (`Test`): 903 ảnh.
- Tập `Train` được chia tiếp thành 80% dùng để huấn luyện và 20% dùng để kiểm định (`Validation`).

Các hình ảnh được đưa về kích thước **64 × 64 pixel**, định dạng màu **RGB**. Giá trị điểm ảnh được chuẩn hóa về khoảng `[0, 1]`.

> Lưu ý: Bộ dữ liệu không được đính kèm trong repository. Hãy tải bộ dữ liệu Grape Leaf Disease từ nguồn bạn đang sử dụng, lưu trên Google Drive và cập nhật đường dẫn thư mục trong notebook trước khi chạy.

Cấu trúc thư mục dữ liệu cần có:

```text
Grape_Leaf_Disease/
└── Data/
    ├── train/
    │   ├── Black Measles/
    │   ├── Black Rot/
    │   ├── Healthy/
    │   └── Isariopsis Leaf Spot/
    └── test/
        ├── Black Measles/
        ├── Black Rot/
        ├── Healthy/
        └── Isariopsis Leaf Spot/
```

## 3. Kiến trúc mô hình

Mô hình CNN sử dụng kiến trúc tuần tự gồm các lớp chính sau:

1. `Input`: nhận ảnh đầu vào kích thước `64 × 64 × 3`.
2. `Rescaling`: chuẩn hóa giá trị điểm ảnh bằng hệ số `1/255`.
3. `Conv2D(16, 3 × 3, ReLU)`: trích xuất đặc trưng ảnh ở lớp tích chập thứ nhất.
4. `MaxPooling2D(2 × 2)`: giảm kích thước bản đồ đặc trưng.
5. `Conv2D(32, 3 × 3, ReLU)`: tiếp tục trích xuất đặc trưng.
6. `MaxPooling2D(2 × 2)`: tiếp tục giảm kích thước dữ liệu.
7. `Flatten`: chuyển dữ liệu đặc trưng thành vector một chiều.
8. `Dense(64, ReLU)`: học các mối quan hệ giữa những đặc trưng.
9. `Dense(4, Softmax)`: dự đoán xác suất thuộc 4 lớp.

## 4. Thông số huấn luyện

| Thông số | Giá trị |
|---|---:|
| Kích thước ảnh | `64 × 64 × 3` |
| Batch Size | `32` |
| Epochs | `12` |
| Optimizer | `Adam` |
| Loss Function | `Sparse Categorical Crossentropy` |
| Metric | `Accuracy` |

## 5. Công nghệ và thư viện

- **Python**: ngôn ngữ lập trình.
- **TensorFlow / Keras**: xây dựng, huấn luyện và đánh giá mô hình CNN.
- **NumPy**: xử lý dữ liệu dạng mảng và kết quả dự đoán.
- **Matplotlib**: hiển thị hình ảnh và trực quan hóa biểu đồ.
- **Scikit-learn**: tạo báo cáo phân loại và ma trận nhầm lẫn.
- **Google Colab**: môi trường thực hiện notebook.
- **Google Drive**: lưu trữ bộ dữ liệu và mô hình.

## 6. Cách chạy dự án

Dự án được thực hiện trên Google Colab. Các bước chạy:

1. Tải notebook của dự án lên Google Colab.
2. Tải bộ dữ liệu Grape Leaf Disease lên Google Drive và giải nén theo cấu trúc ở mục 2.
3. Kết nối Google Drive với Colab.
4. Cập nhật `TRAIN_DIR` và `TEST_DIR` trong notebook cho đúng đường dẫn dữ liệu trên Drive.
5. Chạy lần lượt các cell để đọc dữ liệu, xây dựng mô hình, huấn luyện và đánh giá.

Ví dụ khai báo đường dẫn (thay bằng đường dẫn thực tế trên Google Drive):

```python
TRAIN_DIR = "/content/drive/MyDrive/Grape_Leaf_Disease/Data/train"
TEST_DIR = "/content/drive/MyDrive/Grape_Leaf_Disease/Data/test"
```

Nếu chạy ngoài Google Colab, cần cài đặt các thư viện được sử dụng trong notebook:

```bash
pip install tensorflow numpy matplotlib scikit-learn
```

## 7. Kết quả thực nghiệm

Mô hình được đánh giá trên tập `Test` gồm 903 hình ảnh và đạt kết quả:

| Chỉ số | Kết quả |
|---|---:|
| Test Accuracy | **94,80%** |
| Test Loss | **0,1543** |
| Dự đoán đúng | 856 ảnh |
| Dự đoán sai | 47 ảnh |

Kết quả theo từng lớp:

| Lớp | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Black Measles | 0,9552 | 0,8912 | 0,9221 | 239 |
| Black Rot | 0,8606 | 0,9474 | 0,9019 | 228 |
| Healthy | 0,9954 | 0,9954 | 0,9954 | 217 |
| Isariopsis Leaf Spot | 0,9953 | 0,9635 | 0,9791 | 219 |

Các kết quả trên là kết quả thực nghiệm của cấu hình mô hình và cách chia dữ liệu trong đồ án; không phải cam kết về độ chính xác trên mọi hình ảnh thực tế.

## 8. Hạn chế và hướng phát triển

- Mô hình mới được thực nghiệm trên bộ dữ liệu lá nho với 4 lớp phân loại.
- Kích thước ảnh `64 × 64` có thể làm mất một số chi tiết nhỏ trên lá.
- Một số ảnh thuộc hai lớp `Black Measles` và `Black Rot` vẫn có thể bị phân loại nhầm.
- Có thể mở rộng dữ liệu, thử nghiệm kích thước ảnh và thông số huấn luyện khác, hoặc nghiên cứu kiến trúc CNN sâu hơn.
- Có thể phát triển giao diện web hoặc ứng dụng để người dùng tải ảnh lá cây và nhận kết quả dự đoán.

## 9. Tác giả

- **Sinh viên:** Nguyễn Hữu Tiến
- **Lớp:** DA23TTD
- **Giảng viên hướng dẫn:** ThS. Ngô Thanh Huy
- **Đề tài:** Xây dựng mô hình CNN cho phân loại bệnh trên lá cây

---

*Đồ án chuyên ngành – Khoa Công nghệ Thông tin.*
