# 漠北 TTS 示例集合 ("栗子")

本目录包含开箱即用的 4 个完整示例，覆盖 JVM 桌面/服务端命令行、Java 原生调用以及 Android Jetpack Compose 实时朗读：

## 1. JVM 命令行三合一示例 (`jvm-cli-demo` - Kotlin)

文件：[DemoMain.kt](jvm-cli-demo/src/main/kotlin/com/storm/mobei/demo/DemoMain.kt)

内置三个模式：
- `basic`: 文本规范化 + 单句合成为 16-bit WAV 文件 (`demo1_basic.wav`)
- `streaming`: 低延迟流式分块回调，展示首包延迟、结巴停顿与省略号迟疑停顿 (`demo2_streaming.wav`)
- `dialogue`: 使用 `MobeiRoleSplitter` 自动切分小说旁白、男声、女声角色，按语气停顿拼接整章音频 (`demo3_dialogue.wav`)

运行方法（以 Suxin-Light / XiaoYa 模型目录为例）：

```bash
./gradlew :examples:jvm-cli-demo:run --args="all /path/to/model_dir ./mobei_demo_out"
```

## 2. Java 原生调用示例 (`jvm-cli-demo` - Java)

文件：[JavaQuickStart.java](jvm-cli-demo/src/main/java/com/storm/mobei/demo/JavaQuickStart.java)

展示无需 Kotlin 语法或协程，在纯 Java 代码中通过 `MobeiTtsEngine.open`、`synthesizePcm16`、`encodeWavBytes` 完成合成：

```bash
./gradlew :examples:jvm-cli-demo:run -PmainClass=com.storm.mobei.demo.JavaQuickStart --args="/path/to/model_dir"
```

## 3. Android Jetpack Compose 演示 App (`android-demo`)

文件：[MainActivity.kt](android-demo/src/main/kotlin/com/storm/mobei/demo/android/MainActivity.kt)

完整演示了：
- 使用 `MobeiModelDownloader` 一键拉取并安装苏心轻语 / 小雅女声 / 超文男声增补包（带进度条与镜像回退）
- 使用 `MobeiAudioTrackPlayer` 自动按引号区分小说角色、微调语速、4 字节安全对齐流式播放与实时暂停/停止

编译 Debug APK：

```bash
./gradlew :examples:android-demo:assembleDebug
```
