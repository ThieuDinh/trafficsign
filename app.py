import streamlit as st
from ultralytics import YOLO
from PIL import Image
import cv2
import numpy as np

# 1. Cấu hình trang UI (Phải để ở đầu)
st.set_page_config(
    page_title="Hệ Thống Nhận Diện Biển Báo",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="collapsed"  # Thu gọn sidebar mặc định (tiện cho mobile)
)

# 2. CSS Custom để làm đẹp giao diện
st.markdown("""
    <style>
    .main-title {
        font-size: clamp(24px, 5vw, 40px);
        color: #2E86C1;
        text-align: center;
        font-weight: bold;
        margin-bottom: 10px;
    }
    .sub-title {
        text-align: center;
        color: #7F8C8D;
        margin-bottom: 30px;
        font-size: clamp(14px, 3vw, 18px);
    }
    .stButton>button {
        background-color: #28B463;
        color: white;
        font-size: clamp(16px, 2vw, 20px);
        border-radius: 10px;
        min-height: 50px;
        height: auto;
        padding: 10px;
    }
    .stButton>button:hover {
        background-color: #239B56;
    }
    .sign-card {
        padding: 12px;
        border-radius: 8px;
        margin-bottom: 8px;
        border-left: 5px solid #ccc;
        background-color: #f9f9f9;
        color: #333;
        font-size: clamp(13px, 2.5vw, 16px);
    }
    .sign-P { border-left-color: #E74C3C; } /* Cấm - Đỏ */
    .sign-W { border-left-color: #F1C40F; } /* Nguy hiểm - Vàng */
    .sign-R { border-left-color: #3498DB; } /* Hiệu lệnh - Xanh dương */
    .sign-I { border-left-color: #2ECC71; } /* Chỉ dẫn - Xanh lá */

    /* === MOBILE RESPONSIVE === */
    @media (max-width: 768px) {
        /* Stack columns vertically on mobile */
        [data-testid="stHorizontalBlock"] {
            flex-direction: column !important;
        }
        [data-testid="stHorizontalBlock"] > div {
            width: 100% !important;
            flex: 1 1 100% !important;
        }
        /* Bigger file uploader touch target */
        [data-testid="stFileUploader"] {
            min-height: 80px;
        }
        /* Wider sidebar when opened on mobile */
        [data-testid="stSidebar"] {
            min-width: 260px !important;
        }
        /* Make tabs easier to tap */
        .stTabs [data-baseweb="tab"] {
            padding: 12px 16px !important;
            font-size: 16px !important;
        }
    }
    </style>
""", unsafe_allow_html=True)

# 3. Tiêu đề chính
st.markdown('<div class="main-title">🚦 HỆ THỐNG AI NHẬN DIỆN BIỂN BÁO GIAO THÔNG</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Phát hiện tự động 50 loại biển báo đường bộ Việt Nam bằng YOLOv8</div>', unsafe_allow_html=True)

# 4. Tải mô hình
@st.cache_resource
def load_model():
    return YOLO('best100dt1.pt')

model = load_model()

# Từ điển ánh xạ mã biển báo sang tên tiếng Việt
SIGN_DESCRIPTIONS = {
    'W.224': 'Đường người đi bộ cắt ngang',
    'W.205c': 'Đường giao nhau phía bên trái',
    'P.102': 'Cấm đi ngược chiều',
    'R.302a': 'Hướng phải đi vòng sang phải',
    'W.205a': 'Đường giao nhau phía trước',
    'W.207': 'Giao nhau với đường không ưu tiên',
    'W.201a': 'Chỗ ngoặt nguy hiểm vòng sang trái',
    'P.123a': 'Cấm rẽ trái',
    'I.434a': 'Bến xe buýt',
    'R.303': 'Nơi giao nhau chạy theo vòng xuyến',
    'P.130': 'Cấm dừng xe và đỗ xe',
    'I.409': 'Chỗ quay xe',
    'R.415a': 'Biển gộp làn đường theo phương tiện',
    'W.245a': 'Đi chậm',
    'P.106a*Xe tải': 'Cấm xe ô tô tải',
    'W.203c': 'Đường bị hẹp bên phải',
    'P.117*': 'Hạn chế chiều cao',
    'P.124a*': 'Cấm quay đầu xe',
    'P.107': 'Cấm xe ôtô khách và xe ô tô tải',
    'P.124d': 'Cấm rẽ trái và quay đầu xe',
    'P.103a': 'Cấm xe ô tô',
    'W.203b': 'Đường bị hẹp bên trái',
    'W.221b': 'Đường có sóng ghồ ghề',
    'P.111': 'Cấm xe gắn máy',
    'P.129': 'Kiểm tra',
    'S.505a*Xe máy': 'Biển phụ: Xe máy',
    'W.246a': 'Chú ý chướng ngại vật phía trước',
    'W.225': 'Trẻ em',
    'S.505a*Xe tải và công': 'Biển phụ: Xe tải và công-ten-nơ',
    'P.104': 'Cấm xe máy',
    'S.505a*Xe tải': 'Biển phụ: Xe tải',
    'Camera': 'Biển báo giám sát bằng camera',
    'P.123b': 'Cấm rẽ phải',
    'W.202b': 'Nhiều chỗ ngoặt nguy hiểm liên tiếp (phải)',
    'B.8a': 'Biển báo nguy hiểm B.8a',
    'P.137': 'Cấm đi thẳng và rẽ trái',
    'P.139': 'Cấm đi thẳng và rẽ phải',
    'W.205b': 'Đường giao nhau phía bên phải',
    'P.127*50': 'Tốc độ tối đa cho phép (50km/h)',
    'P.127*60': 'Tốc độ tối đa cho phép (60km/h)',
    'P.127*80': 'Tốc độ tối đa cho phép (80km/h)',
    'P.127*40': 'Tốc độ tối đa cho phép (40km/h)',
    'R.301e': 'Hướng đi phải theo (chỉ được rẽ trái)',
    'W.239b*': 'Đường dây điện phía trên',
    'W.233': 'Nguy hiểm khác',
    'I.407a': 'Đường một chiều',
    'P.131a': 'Cấm đỗ xe',
    'P.124b1': 'Cấm rẽ phải và quay đầu xe',
    'W.210': 'Giao nhau với đường sắt có rào chắn',
    'P.124c': 'Cấm rẽ trái và quay đầu xe'
}

def get_sign_info(code):
    # Lấy tên mô tả, nếu không có thì dùng mã gốc
    description = SIGN_DESCRIPTIONS.get(code, "Biển báo chưa xác định")
    
    # Xác định màu sắc theo nhóm (P-Đỏ, W-Vàng, R-Xanh dương, I-Xanh lá)
    color_class = "sign-default"
    if code.startswith('P'): color_class = "sign-P"
    elif code.startswith('W'): color_class = "sign-W"
    elif code.startswith('R'): color_class = "sign-R"
    elif code.startswith('I'): color_class = "sign-I"
    
    return description, color_class

# 4.5 Cấu hình sidebar để chỉnh độ nhạy
with st.sidebar:
    st.header("⚙️ Cấu hình mô hình")
    conf_threshold = st.slider("Độ tin cậy tối thiểu (Conf)", 0.1, 1.0, 0.25, 0.05)
    st.info("💡 Mẹo: Nếu AI không nhận diện được, hãy thử GIẢM độ tin cậy này xuống khoảng 0.15 - 0.2.")

# 5. Lựa chọn phương thức nhập liệu
tab1, tab2 = st.tabs(["📁 Tải ảnh lên", "📸 Chụp ảnh trực tiếp"])

with tab1:
    st.markdown("### 📥 Tải ảnh từ máy")
    uploaded_file = st.file_uploader("Chọn ảnh từ thư viện (JPG, PNG)...", type=["jpg", "jpeg", "png"])

with tab2:
    st.markdown("### 📸 Chụp ảnh từ Camera")
    camera_file = st.camera_input("Chụp biển báo để nhận diện")

# Ưu tiên lấy file từ camera nếu có, nếu không thì lấy từ uploader
input_file = camera_file if camera_file is not None else uploaded_file

# Chia cột cho Desktop, sẽ tự động stack trên Mobile
col1, col2 = st.columns([1, 1])

with col1:
    st.markdown("### 🖼️ Ảnh đầu vào")
    if input_file is not None:
        image = Image.open(input_file)
        st.image(image, caption='Ảnh đã chọn', use_container_width=True)
    else:
        st.info("💡 Bạn có thể tải ảnh lên hoặc dùng camera để chụp trực tiếp.")

with col2:
    st.markdown("### 🖥️ AI Phân tích")
    if input_file is None:
        st.warning("👈 Chờ dữ liệu đầu vào...")
    else:
        if st.button('🚀 KÍCH HOẠT NHẬN DIỆN', use_container_width=True):
            with st.spinner('Đang dùng YOLOv8 quét hình ảnh... ⏳'):
                # Chạy dự đoán với độ tin cậy được chọn
                results = model.predict(image, conf=conf_threshold)
                
                # Kiểm tra số lượng vật thể phát hiện được
                boxes = results[0].boxes
                if len(boxes) > 0:
                    # Trích xuất hình ảnh đã vẽ khung
                    res_plotted = results[0].plot()
                    res_image = cv2.cvtColor(res_plotted, cv2.COLOR_BGR2RGB)
                    
                    # Hiển thị kết quả
                    st.success(f"✅ Đã phát hiện {len(boxes)} biển báo thành công!")
                    st.image(res_image, caption='Dữ liệu đã được AI phân loại', use_container_width=True)
                    
                    # Hiển thị chi tiết từng biển báo
                    st.markdown("### 📄 Thông tin chi tiết:")
                    for box in boxes:
                        cls = int(box.cls[0])
                        conf = float(box.conf[0])
                        code = model.names[cls]
                        
                        desc, css_class = get_sign_info(code)
                        
                        st.markdown(f"""
                            <div class="sign-card {css_class}">
                                <strong>{desc}</strong><br>
                                <small>Mã hiệu: {code} | Độ tin cậy: {conf:.2%}</small>
                            </div>
                        """, unsafe_allow_html=True)
                    
                    # Hiệu ứng bóng bay
                    st.balloons()
                else:
                    # Thông báo khi không tìm thấy gì
                    st.warning("⚠️ Không tìm thấy biển báo nào!")
                    st.error("AI không tìm thấy biển báo nào với độ tin cậy hiện tại. Vui lòng thử GIẢM 'Độ tin cậy tối thiểu' ở thanh bên trái rồi nhấn nút chạy lại.")
                    st.image(image, caption='Ảnh gốc (Không phát hiện được vật thể)', use_container_width=True)