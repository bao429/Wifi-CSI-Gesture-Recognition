import os
import time
import serial
import numpy as np
import re
import threading
import csv
from scipy.signal import butter, filtfilt
import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtWidgets

# ==========================================
# 1. THAY ĐỔI CỔNG COM Ở ĐÂY CHO MÁY MỚI
# ==========================================
SERIAL_PORT = 'COM7'  
BAUD_RATE = 921600
WINDOW_SIZE = 150
SUB_CARRIERS = 64

# Giao diện Terminal lấy tên nhãn
print("="*50)
print("CÔNG CỤ THU THẬP DATASET BẰNG PYQTGRAPH (GPU)")
print("="*50)
label_input = input("Nhập tên nhãn muốn thu (vd: waving, push): ").strip()
if not label_input: label_input = "unknown"

SAVE_DIR = os.path.join("dataset", label_input)
os.makedirs(SAVE_DIR, exist_ok=True)

# Khởi tạo Buffer và Bộ lọc
raw_buffer = np.full((SUB_CARRIERS, WINDOW_SIZE), -20.0)
data_lock = threading.Lock()
running = True
b, a = butter(N=3, Wn=0.15, btype='lowpass')

# --- LUỒNG ĐỌC SERIAL SIÊU TỐC ---
def serial_reader():
    global raw_buffer, running
    try:
        ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=0.1)
        print(f"✅ Đã kết nối {SERIAL_PORT}! Mở cửa sổ đồ họa...")
        while running:
            # Đọc vét máng toàn bộ buffer
            while ser.in_waiting > 0 and running:
                line = ser.readline().decode('utf-8', 'ignore').strip()
                if "CSI_DATA" in line:
                    try:
                        raw_data = re.search(r"\[(.*)\]", line).group(1)
                        csi_raw = np.fromstring(raw_data, dtype=int, sep=' ')
                        if len(csi_raw) == 128:
                            # Tính Amplitude và Dịch dải FFT
                            amp = np.fft.fftshift(np.sqrt(csi_raw[0::2]**2 + csi_raw[1::2]**2))
                            with data_lock:
                                raw_buffer = np.roll(raw_buffer, -1, axis=1)
                                raw_buffer[:, -1] = np.clip(amp, -20, None)
                    except: pass
            time.sleep(0.001)
    except Exception as e:
        print(f"❌ Lỗi Serial: {e}")
    finally: 
        if 'ser' in locals() and ser.is_open: ser.close()

thread = threading.Thread(target=serial_reader, daemon=True)
thread.start()

# --- GIAO DIỆN ĐỒ HỌA PYQTGRAPH (SỬ DỤNG GPU) ---
app = QtWidgets.QApplication([])
win = pg.GraphicsLayoutWidget(show=True, title="Wi-Fi CSI Sensing")
win.resize(1000, 500)

plot_title = f"Đang thu: {label_input.upper()} (BẤM PHÍM SPACE ĐỂ CHỤP 150 FRAMES)"
plot = win.addPlot(title=plot_title)
plot.setLabel('bottom', "Frames (Cuộn liên tục)")
plot.setLabel('left', "Subcarrier Index")

# Tạo ảnh Heatmap
img = pg.ImageItem()
plot.addItem(img)

# Phối màu Inferno giống hệt báo cáo
colormap = pg.colormap.get('inferno')
img.setColorMap(colormap)

# Hàm chụp và lưu Data khi bấm Space
def save_data():
    with data_lock:
        sample_data = raw_buffer.copy().T  # Shape: 150x64
        
    ts = int(time.time() * 1000)
    fname = os.path.join(SAVE_DIR, f"sample_{ts}.csv")
    with open(fname, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([f"Sub_{i}" for i in range(SUB_CARRIERS)])
        writer.writerows(np.round(sample_data, 3))
        
    # Đổi chữ thành màu xanh lá báo hiệu lưu thành công
    plot.setTitle(f"<span style='color: #00FF00; font-weight: bold;'>✅ ĐÃ LƯU: {fname}</span>")
    # Tự động trả lại tiêu đề cũ sau 1 giây
    QtCore.QTimer.singleShot(1000, lambda: plot.setTitle(plot_title))
    print(f"[{time.strftime('%H:%M:%S')}] Đã xuất xưởng -> {fname}")

# Bắt sự kiện bấm phím Space
def keyPressEvent(ev):
    if ev.text() == ' ':
        save_data()
    else:
        pg.GraphicsLayoutWidget.keyPressEvent(win, ev)
win.keyPressEvent = keyPressEvent

# Hàm Cập nhật màn hình ở 30 FPS
def update_gui():
    with data_lock:
        display_data = raw_buffer.copy()
    
    # Lọc mịn đồ thị (Không ảnh hưởng data thật lưu trong CSV)
    try:
        display_data = filtfilt(b, a, display_data, axis=1)
    except: pass
    
    # PyQtGraph nhận ma trận ngược chiều X-Y, nên phải Transpose (.T)
    img.setImage(display_data.T, autoLevels=True)

# Bộ đếm nhịp đồ họa (33ms ~ 30 FPS)
timer = QtCore.QTimer()
timer.timeout.connect(update_gui)
timer.start(33)

# Khởi chạy App
app.exec()
running = False
thread.join()