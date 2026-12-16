package com.storm.mobei.demo;

import com.storm.mobei.tts.core.MobeiTtsEngine;
import java.io.File;
import java.nio.file.Files;

/**
 * 栗子 4（Java 原生调用）：
 * 展示无需 Kotlin 协程/语法糖，如何在纯 Java 项目中调用 漠北 TTS 核心引擎并保存 WAV。
 */
public class JavaQuickStart {
    public static void main(String[] args) throws Exception {
        File modelDir = new File(args.length > 0 ? args[0] : "./suxin-light");
        try (MobeiTtsEngine engine = MobeiTtsEngine.open(modelDir)) {
            MobeiTtsEngine.PcmResult pcm = engine.synthesizePcm16(
                "第1章，室外温度38.5℃！Hello world，欢迎使用漠北离线语音引擎。",
                engine.defaultFemaleSid(),
                1.0f
            );
            byte[] wav = MobeiTtsEngine.encodeWavBytes(pcm.getSamples(), pcm.getSampleRate());
            File out = new File("java_quickstart.wav");
            Files.write(out.toPath(), wav);
            System.out.printf("Done: %.2fs, infer=%dms -> %s%n",
                pcm.getDurationSec(), pcm.getInferenceMs(), out.getAbsolutePath());
        }
    }
}
