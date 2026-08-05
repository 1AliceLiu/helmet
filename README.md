tar -czvf data.tar.gz .\data
tar -zxvf data.tar.gz

## Dataset
https://www.kaggle.com/datasets/vodan37/yolo-helmethead?resource=download

是的，完全可以做到，而且这是 DeepStream 最标准、最典型的工业落地玩法。

整个流程的核心逻辑是：**YOLO 模型转 TensorRT 负责高性能检测，DeepStream 管道（Pipeline）中的回调函数（Probe/元数据提取）负责执行你的自定义报警逻辑。**

---

### 一、 整体架构流程

```text
[RTSP 视频流] 
    ↓
[nvv4l2decoder] (解码 / 可选解码端抽帧)
    ↓
[nvstreammux]   (多路视频 Batch 合并)
    ↓
[nvinfer]       (加载 YOLO TensorRT 模型进行检测/推理)
    ↓
[Gst-Probe 探针]  <-- 你的自定义报警逻辑在这里（提取元数据、判定类别、异步推送）
    ↓
[fakesink]      (直接丢弃画面，不占预览/显示资源)

```

---

### 二、 具体实施步骤

#### 第一步：将 YOLO 模型转换为 TensorRT (`.engine` / `.onnx`)

DeepStream 支持通过 `nvinfer` 插件直接加载 `.onnx` 模型并自动转换为 `.engine`，或者加载你自己已经用 `trtexec` 转好的 `.engine` 文件。
目前开源社区（如 MarcosRamos 或 TripleMu 的 `DeepStream-Yolo` 项目）提供了完美适配 YOLOv5/v8/v9/v10/v11 的解析库（Custom Parser），只需要提供 ONNX 和配置文件即可。

#### 第二步：在 DeepStream 中编写自定义报警逻辑（Probe 函数）

在 GStreamer 管道中，`nvinfer` 完成推理后，会将检测到的目标信息（边界框、类别 ID、置信度等）打包附加在视频缓冲区上，称为 **NvDsMeta（元数据）**。

你只需要在 `nvinfer` 后面的 Element（或者 `fakesink` 的 Sink Pad）上挂载一个 **Buffer Probe（数据探针）**，在这里解析 NvDsMeta 并触发报警。

##### Python 实现代码示例：

```python
import pyds


def osd_sink_pad_buffer_probe(pad, info, u_data):
    # 1. 从 Gst.Buffer 获取 DeepStream 元数据 (NvDsBatchMeta)
    gst_buffer = info.get_buffer()
    if not gst_buffer:
        return Gst.PadProbeReturn.OK

    batch_meta = pyds.gst_buffer_get_nvds_batch_meta(hash(gst_buffer))
    l_frame = batch_meta.frame_meta_list

    # 2. 遍历 Batch 中的每一帧
    while l_frame is not None:
        try:
            frame_meta = pyds.NvDsFrameMeta.cast(l_frame.data)
        except StopIteration:
            break

        camera_id = frame_meta.pad_index  # 获取是第几路摄像头/视频流
        l_obj = frame_meta.obj_meta_list

        # 3. 遍历当前帧中的所有检测目标
        while l_obj is not None:
            try:
                obj_meta = pyds.NvDsObjectMeta.cast(l_obj.data)
            except StopIteration:
                break

            # -------------------- 你的自定义报警逻辑 --------------------
            # 假设 Class ID == 0 代表 "Person" 或 "Fire"
            TARGET_CLASS_ID = 0
            CONFidence_THRESHOLD = 0.65

            if (
                obj_meta.class_id == TARGET_CLASS_ID
                and obj_meta.confidence > CONFidence_THRESHOLD
            ):

                alarm_data = {
                    "camera_id": camera_id,
                    "class_id": obj_meta.class_id,
                    "label": obj_meta.obj_label,
                    "confidence": float(obj_meta.confidence),
                    "rect": {
                        "left": obj_meta.rect_params.left,
                        "top": obj_meta.rect_params.top,
                        "width": obj_meta.rect_params.width,
                        "height": obj_meta.rect_params.height,
                    },
                }

                # 4. 异步推送报警（切记：不要在此处阻塞 DeepStream 主线程！）
                send_alarm_async(alarm_data)
            # ------------------------------------------------------------

            try:
                l_obj = l_obj.next
            except StopIteration:
                break

        try:
            l_frame = l_frame.next
        except StopIteration:
            break

    return Gst.PadProbeReturn.OK

```

---

### 三、 避坑指南：高并发报警的性能注意事项

在单卡 100~200 路的高并发场景下，如果报警频率较高，探针函数中的代码很容易变成系统瓶颈。请注意以下两点：

1. **切勿阻塞回调线程（必须异步推送）**：
探针函数（Probe）是在 GStreamer 的视频流处理主线程中同步执行的。**绝对不能**在里面直接调用同步的 `requests.post()` HTTP 请求或阻塞式 MQTT/Redis 写入，否则会导致视频流堆积卡死。
* **推荐做法**：在 Probe 内部将报警 JSON 扔进一个 Python 的 `queue.Queue` 或内存队列中，开一个单独的后台工作线程（Worker Thread）专门从队列取数据并发送给你的指定连接。


2. **添加报警频控 / 去重（Cool-down）**：
如果一个目标连续 100 帧都被检测到，你不希望在 1 秒内收到 30 次重复报警。通常建议在内存中维护一个轻量级的状态，如 `camera_id + class_id` 的上一次报警时间戳，限制同一通道同一类别 3~5 秒内只触发一次推送。

---

### 四、 总结

* **模型部分**：YOLO -> ONNX -> TensorRT (nvinfer 插件加载)；
* **业务逻辑部分**：挂载 Probe 探针回调，解析 `NvDsObjectMeta` 中的 `class_id`；
* **推送部分**：命中目标后将数据写入队列，后台异步 POST 到你的后端服务；
* **渲染部分**：末端接 `fakesink`，全过程静默无界面运行，性能跑满。

官方在 GitHub 上有非常多关于 Python Probe 提取元数据的范例（如 `deepstream-test1-fakesink`），只需在此基础上加上你的 HTTP/MQTT 推送代码即可实现生产部署。