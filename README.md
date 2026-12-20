# 漠北离线语音引擎 (Mobei TTS Engine)

轻量级纯本地端侧神经网络 TTS 推理引擎与音素前端库，专为 **Android** 与 **JVM** 桌面/服务端设计，基于 **ONNX Runtime (CPU)** 运行，零 Python 依赖、零云端接口、开箱即用。

## 特性亮点

- **多架构原生支持**：统一封装 `Suxin-Light`（苏心轻语中英双语蒸馏模型，22.05 kHz）、`Piper VITS`（如小雅女声、超文男声）、`Kokoro-82M` 多音色语音包。
- **零外部 FST 的纯 Kotlin 中文前端 (`MobeiTextNormalizer` + `MobeiLexicon`)**：
  - 自动规范化年份、日期、时间、章节号、百分比、温度（`38.5℃`）、小数倍率与中英混读数字。
  - 首载词典后自动生成毫秒级二进制前缀树缓存（`.mobei_*_lex_v1.bin`），二次冷启动 `<15 ms`。
  - 内置中文普通话**语流变调与多音字上下文消歧**（`一/不` 变调、AABB/AA式副词轻声 `"冷冷地/慢慢地"` vs 名词 `"原地"`、能愿/补语 `"我得先走 děi"` vs `"跑得飞快 de5"`、小说高频缺词 `"传来/传出/差一点"` 纠偏）。
- **自然度与有声书韵律优化（去机器腔）**：
  - **跨逗号连贯合成**：整句优先推理，不在短逗号处切碎语调；仅对超长句做高阈值自然意群分块。
  - **戏剧化呼吸停顿**：自动识别叠词结巴（`"你、你别过来"`）与句内省略号迟疑（`"他停了一下……慢慢说道"`），并按句末标点（`。`/`！`/`？`/`……`）、段落结尾、男女角色对话切换自动编排分层停顿与微调语速。
  - **无失真声学后处理 DSP**：针对不同声线做轻量声学均衡（柔和收敛高刺金属感、补充薄亮女声胸腔感），配合响度平稳化、C1 连续软膝限幅器与 8ms 余弦淡入淡出。
- **端侧安全流式播放 (`MobeiAudioTrackPlayer`)**：首包即播 + 4 字节对齐安全缓冲修复，兼容全机型 22050 Hz / 24000 Hz `AudioTrack`。
- **极致 APK 体积**：内置 `.github/onnxruntime/` 精简裁剪方案，可将 Android ONNX Runtime `.aar` 压至约 **10 MB**。

## 模块结构

| 模块 | 说明 |
|---|---|
| `:mobei-tts-core` | 纯 Kotlin/JVM 核心库（文本规范化、词典与上下文音素化、ONNX 引擎、小说角色拆分） |
| `:mobei-tts-android` | Android 封装库（模型包多路镜像下载安装器、`AudioTrack` 流式播放器） |
| `:examples:jvm-cli-demo` | 命令行 4 个可运行示例（基础 WAV 合成、流式首包/RTF 测速、多角色小说整章合成、`JavaQuickStart` Java 原生示例） |
| `:examples:android-demo` | Android Jetpack Compose 最小完整演示 App（下载包、选音色、调语速、实时朗读） |

## 快速上手

### 1. JVM / 桌面 Kotlin 调用

```kotlin
import com.storm.mobei.tts.core.MobeiTtsEngine
import java.io.File

MobeiTtsEngine.open(File("/path/to/model_dir")).use { engine ->
    val result = engine.synthesizePcm16(
        text = "第128章 08:05，她微微一怔，冷冷地说道：“今天室外38.5℃！”",
        sid = engine.defaultFemaleSid(),
        speed = 1.0f,
    )
    val wavBytes = MobeiTtsEngine.encodeWavBytes(result.samples, result.sampleRate)
    File("output.wav").writeBytes(wavBytes)
}
```

### 2. 流式推理 + 小说多角色分轨

```kotlin
import com.storm.mobei.tts.core.MobeiRoleSplitter
import com.storm.mobei.tts.core.MobeiTtsEngine

val segments = MobeiRoleSplitter.splitByRules(
    listOf(
        "走廊里突然传出轻微的脚步声。",
        "少女警觉地问道：“是谁在外面？”",
        "少年叹了口气：“是我……我得赶紧走。”",
    )
)

MobeiTtsEngine.open(modelDir).use { engine ->
    for ((idx, seg) in segments.withIndex()) {
        val sid = engine.pickSpeakerForGender(engine.defaultFemaleSid(), seg.gender)
        val effSpeed = MobeiTtsEngine.expressiveSpeed(1.0f, seg)
        val pauseMs = MobeiTtsEngine.recommendedPauseMs(seg, segments.getOrNull(idx + 1), 1.0f)
        engine.synthesizePcm16Streaming(seg.text, sid = sid, speed = effSpeed) { chunk, gapBefore ->
            // 将 gapBefore 个静音采样与 chunk 推入音频流
        }
    }
}
```

### 3. Android Compose 接入 (`MobeiModelDownloader` + `MobeiAudioTrackPlayer`)

```kotlin
// 1. 下载预设模型包（支持 Suxin-Light / XiaoYa / Chaowen 男声增补包 / Kokoro-82M）
val modelDir = File(context.filesDir, "mobei_models/active")
MobeiModelDownloader.installPack(MobeiVoicePack.SUXIN_LIGHT, modelDir) { progress ->
    println("${(progress.fraction * 100).toInt()}% - ${progress.message}")
}

// 2. 打开引擎并用 AudioTrack 流式播放器朗读整篇小说
val engine = MobeiTtsEngine.open(modelDir)
val player = MobeiAudioTrackPlayer(engine, lifecycleScope)
player.speakArticle(novelChapterText, speakerId = engine.defaultFemaleSid(), speed = 1.05f)
```

## 运行仓库内置“栗子”

1. 运行核心库单元测试：

```bash
./gradlew :mobei-tts-core:test
```

2. 运行 JVM 命令行 3 合 1 示例（需准备含 `.onnx` + `tokens.txt`/`.onnx.json` + `lexicon.txt` 的模型目录）：

```bash
./gradlew :examples:jvm-cli-demo:run --args="all /path/to/your_model_dir ./out"
```

查看 `./out/demo1_basic.wav`、`./out/demo2_streaming.wav`、`./out/demo3_dialogue.wav`。

3. 编译 Android 演示 App：

```bash
./gradlew :examples:android-demo:assembleDebug
```

## 客观跑分 (Benchmark)

测试环境：`2-vCPU Intel Xeon @ 2.30 GHz`（纯 CPU 推理，无 GPU），评测集为内置 **12 句中文小说标准语料**（覆盖旁白、情绪对话、多音字消歧、三声变调、数字/时间/温度规范化、结巴/省略号停顿与长句），中文 CER 使用 `faster-whisper (small, int8)` 评测：

| 语音包 | 架构 | 模型体积 | 冷 / 热加载 | 平均首包 TTFA | 实时率 RTF | 吞吐率 | 中文 CER* | 响度 / 削波 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Suxin-Light**（苏心轻语 INT8） | `PIPER_VITS` | 64.1 MB | 5121ms / **959ms** | **147 ms** | **0.041** (24.1x) | **127.4 字/秒** | **14.05%** | -19.7 dBFS / 0.00% |
| **XiaoYa**（小雅女声） | `PIPER_VITS` | 60.3 MB | 1865ms / **769ms** | 436 ms | 0.101 (9.9x) | 49.4 字/秒 | 16.05% | -19.7 dBFS / 0.00% |
| **Chaowen**（超文男声） | `PIPER_VITS` | 60.3 MB | 1905ms / **721ms** | 455 ms | 0.102 (9.8x) | 46.3 字/秒 | 17.73% | -19.6 dBFS / 0.00% |

> \* 注：`whisper-small` 对中文文学同音词（如「呢喃/泥南」「细雪/吸血」「长剑/常见」）存在约 5%~8% 的固有 ASR 同音字误差；三套语音包经漠北 DSP 处理后响度均稳定在 `-19.6 ~ -19.7 dBFS`，全程 `0.00%` 削波失真。

### Android 真机实测（Mobei Bench）

使用内置手机端跑分 App（`:examples:android-demo`）跑同一套 12 句标准中文小说语料（4 线程纯 CPU 离线推理）：

| 设备 / 芯片 | 语音包 | 冷 / 热加载 | 平均首包 TTFA | 实时率 RTF | 吞吐率 | 综合得分 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Xiaomi 21121210G**（骁龙 8 Gen 1 / SM8450） | **Suxin-Light**（INT8） | 3318ms / **1141ms** | **234 ms**（最低 46ms） | **0.059** (16.9x) | **88.1 字/秒** | **5347**（A 畅快离线） |

复现跑分命令：

```bash
# 1. 运行 JVM 12 句标准语料测速并导出 WAV + benchmark_report.json
./gradlew :examples:jvm-cli-demo:run --args="bench /path/to/model_dir ./bench_out/suxin"

# 2. 运行自动化声学指标与中文 CER 评测（需 python3 + faster-whisper + numpy）
python3 benchmark/eval_benchmark.py ./bench_out/suxin
```

## 裁剪 ONNX Runtime Android 体积

默认配置直接引用 Maven Central 上的完整 `onnxruntime-android:1.23.0`。如需将 `.aar` 缩减到约 `10 MB`：
1. 在 GitHub Actions 手动触发工作流 `.github/workflows/build-ort-android-aar.yml`；
2. 将产出的 `onnxruntime-android-1.23.0.aar` 放入根目录 `libs/`，`mobei-tts-android` 会自动优先链接本地裁剪版 `.aar`。

## License

MIT License. 模型权重各自遵循其原始发布许可（如 Suxin-Light MIT / Piper VITS / Kokoro-82M）。
