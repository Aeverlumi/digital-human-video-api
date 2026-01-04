# 数字人长视频生产 API

基于 Index-TTS2 和 ComfyUI 的数字人长视频自动化生成服务。

## 功能

- **TTS 语音生成**：使用 Index-TTS2 将文本转换为语音
- **数字人视频驱动**：使用音频驱动数字人形象生成视频
- **智能文本分段**：本地标点分段算法，基于 P75+10% 平衡策略
- **时长控制**：strict 模式 ≤26s，relaxed 模式 ≤30s
- **长视频生成**：自动分段 → TTS → 视频 → 裁剪 → 拼接成完整长视频
- **重试机制**：音频超时自动缩短文本重试

## 快速开始

### 1. 配置 DeepSeek API Key

编辑 `.env` 文件：
```
DEEPSEEK_API_KEY=你的API密钥
```

### 2. 启动服务
```bash
python main.py
```

### 3. 访问 API 文档
打开浏览器访问：http://localhost:8000/docs

## 配置

- **ComfyUI 服务器**: `http://192.168.50.171:8188`
- **参考音频目录**: `../参考音色音频/`
- **人物首帧图片**: `../人物首帧图片/`

## 可用人物

| 人物 | 参考音频 | 可用形象 |
|------|----------|----------|
| 中国女1 | 中国女1.wav | 侧坐(牛仔外套), 全身前侧(白衣粉裙), 前侧(白色针织衫), 正坐(牛仔外套) |
| 中国女2 | 中国女2.wav | 侧坐, 正坐 |
| 中国男1 | 中国男1.wav | 正坐 |
| 美国男1 | 美国男1.wav | 正坐 |

## 启动

```bash
cd new-fastapi
pip install -r requirements.txt
python main.py
```

或使用 uvicorn：

```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

## API 端点

### 基础

- `GET /` - API 信息
- `GET /health` - 健康检查
- `GET /characters` - 获取可用人物列表

### 上传参考音频

- `POST /upload_ref_audio/{character}` - 上传指定人物的参考音频到 ComfyUI
- `POST /upload_all_ref_audio` - 上传所有参考音频到 ComfyUI

### TTS 语音生成

- `POST /tts` - 同步生成语音（等待完成）
- `POST /tts/async` - 异步生成语音（立即返回）
- `GET /status/{prompt_id}` - 查询任务状态

## 使用示例

### 1. 首次使用：上传参考音频

```bash
curl -X POST http://localhost:8000/upload_all_ref_audio
```

### 2. 生成语音

```bash
curl -X POST http://localhost:8000/tts \
  -H "Content-Type: application/json" \
  -d '{
    "text": "家人们！爱玩 Switch2 的注意啦！",
    "character": "中国女1"
  }'
```

### 3. 异步生成

```bash
# 提交任务
curl -X POST http://localhost:8000/tts/async \
  -H "Content-Type: application/json" \
  -d '{
    "text": "这是一段测试文本",
    "character": "中国女1"
  }'

# 查询状态
curl http://localhost:8000/status/{prompt_id}
```

## 长视频生成

### 工作流程

```
长文本 → DeepSeek分段 → 逐段TTS → 逐段视频（首尾帧连续）→ ffmpeg拼接 → 最终长视频
```

### 使用方法

```bash
# 提交长视频生成任务
curl -X POST http://localhost:8000/long_video \
  -H "Content-Type: application/json" \
  -d '{
    "text": "你的长文本内容...",
    "character": "中国女1",
    "language": "chinese"
  }'

# 查询进度
curl http://localhost:8000/long_video/status/{task_id}
```

### 分段策略

基于 P75+10% 平衡策略，使用本地标点分段算法：

| 模式 | 最终限制 | 预估限制 | 字数上限 |
|------|----------|----------|----------|
| strict | 26s | 24s | 100 字/词 |
| relaxed | 30s | 28s | 120 字/词 |

- **中文**：0.23 秒/字（基于 34 个样本校准）
- **英文**：0.32 秒/词（基于 25 个样本校准）
- 每段在自然停顿处结束，语义完整
- 约 85% 样本估算准确，剩余靠重试机制处理

### 视频生成模式

| 模式 | 说明 |
|------|------|
| frame_mode=fixed | 固定首帧，每段使用相同首帧图片 |
| frame_mode=continuous | 连续尾帧，下一段首帧 = 上一段尾帧 |

## API 端点

### 核心接口

- `POST /tts` - TTS 语音生成
- `POST /split_script` - 文本智能分段
- `POST /long_video` - 长视频生成（完整流程）
- `GET /long_video/status/{task_id}` - 查询长视频任务状态

### 辅助接口

- `POST /translate` - 翻译并重写为口播风格
- `POST /shorten_text` - 缩短文本（用于重试）
- `GET /characters` - 获取可用人物列表
- `POST /upload_all_ref_audio` - 上传所有参考音频到 ComfyUI

## 注意事项

1. **首次使用前**，需要先调用 `/upload_all_ref_audio` 将参考音频上传到 ComfyUI 服务器
2. 生成的音频文件保存在本地 `output/audio/` 目录
3. 长视频任务文件保存在 `output/task_{task_id}/` 目录
4. Index-TTS2 显存占用约 8-10GB
5. 数字人视频生成每段约需 40-50 分钟（25秒视频）

## 核心文件

| 文件 | 说明 |
|------|------|
| `main.py` | FastAPI 主服务，包含所有 API 端点 |
| `deepseek_api.py` | 文本分段、翻译、时长估算 |
| `comfyui_api.py` | ComfyUI 工作流调用 |

## 更新日志

### 2026-01-04
- 实现 P75+10% 平衡策略估算时长
- 更新时长限制：strict 26s/24s，relaxed 30s/28s
- 基于 59 个实测样本校准估算参数
- 中文 0.23 秒/字，英文 0.32 秒/词
