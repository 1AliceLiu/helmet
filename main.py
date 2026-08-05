import cv2
import threading
import time
from pathlib import Path
from ultralytics import YOLO

class RTSPStreamer:
    """多线程 RTSP 读取类：支持线程安全读写与断线自动重连"""
    def __init__(self, rtsp_url):
        self.rtsp_url = int(rtsp_url) if str(rtsp_url).isdigit() else rtsp_url
        self.cap = cv2.VideoCapture(self.rtsp_url)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        
        self.lock = threading.Lock()
        self.frame = None
        self.ret = False
        self.stopped = False
        
        self.ret, self.frame = self.cap.read()
        self.thread = threading.Thread(target=self.update, daemon=True)
        self.thread.start()

    def update(self):
        while not self.stopped:
            if not self.cap.isOpened():
                time.sleep(1)
                self.cap.open(self.rtsp_url)
                continue
                
            ret, frame = self.cap.read()
            if ret and frame is not None:
                with self.lock:
                    self.frame = frame
                    self.ret = True
            else:
                self.ret = False
                time.sleep(0.01)

    def read(self):
        with self.lock:
            if self.ret and self.frame is not None:
                return True, self.frame.copy()
            return False, None

    def stop(self):
        self.stopped = True
        if self.thread.is_alive():
            self.thread.join(timeout=1.0)
        if self.cap.isOpened():
            self.cap.release()

def main():
    script_dir = Path(__file__).parent
    model_path = script_dir / "runs" / "detect" / "yolo26s_helm_20260804_0844" / "weights" / "best.pt"
    
    if not model_path.exists():
        print(f"错误：找不到模型文件 {model_path}")
        return

    print("加载安全帽检测模型...")
    helmet_model = YOLO(str(model_path), task="detect")
    
    rtsp_url = "rtsp://118.140.234.166:8554/dahua1000330"
    # rtsp_url = 0  # 本地摄像头测试

    streamer = RTSPStreamer(rtsp_url)
    
    window_name = "Helmet Detection"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1280, 720)
    
    frame_count = 0
    fps_timer = time.time()
    fps_display = 0.0

    print("开始实时检测，按 'q' 退出...")

    try:
        while True:
            t1 = time.time()
            success, frame = streamer.read()
            
            if not success or frame is None:
                time.sleep(0.005)
                continue
            
            # 【更新预测参数】
            # 1. 移除废弃的 half=True，改为 quantize="fp16"（半精度浮点量化，加速 GPU 推理）
            # 2. 提高推理分辨率：imgsz 从 640 提升至 1280（如果显存充足，亦可调整为 1080 或 1920）
            results = helmet_model.predict(
                frame, 
                conf=0.35, 
                imgsz=1280,       # 提高推理分辨率（小目标识别更准确）
                quantize="fp16",  # 替代原有的 half=True（解决 Deprecation 警告）
                verbose=False, 
                device=0
            )
            
            annotated_frame = results[0].plot()
            
            inference_ms = (time.time() - t1) * 1000
            frame_count += 1
            
            now = time.time()
            if now - fps_timer >= 1.0:
                fps_display = frame_count / (now - fps_timer)
                frame_count = 0
                fps_timer = now
            
            cv2.putText(
                annotated_frame, 
                f"Latency: {inference_ms:.1f}ms | FPS: {fps_display:.1f}", 
                (20, 40), 
                cv2.FONT_HERSHEY_SIMPLEX, 
                0.7, 
                (0, 255, 0), 
                2
            )
            
            cv2.imshow(window_name, annotated_frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:
                break

            if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                break

    except Exception as e:
        print(f"\n[运行异常] {e}")
    finally:
        print("正在清理资源并退出...")
        streamer.stop()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()