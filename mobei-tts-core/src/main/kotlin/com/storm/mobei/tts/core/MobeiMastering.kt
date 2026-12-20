package com.storm.mobei.tts.core

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.log10
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.math.tan
import kotlin.math.tanh

/**
 * 整段母带处理（用于一次性合成整段音频的路径，如 Windows GUI 与 [MobeiTtsEngine.synthesizePcm16]）：
 *
 * 1. ITU-R BS.1770-4 / EBU R128 整体响度：K 加权（高架 + RLB 高通）+ 400 ms 分块 75% 重叠 +
 *    -70 LUFS 绝对门限与 -10 LU 相对门限；
 * 2. 整段响度归一到 [TARGET_LUFS]：迭代增益 + C1 连续软膝限幅，消除逐块 RMS 归一带来的块间响度跳变；
 * 3. 全片叠加 -60 dBFS 极轻粉红噪声底（确定性种子 + 80 Hz 高通 + 首尾 30 ms 淡入淡出），
 *    让逗号/句间停顿处不再是数字纯零（极微弱自然底噪），同时避免耳机可闻的嘶声。
 *
 * 流式接口 [MobeiTtsEngine.synthesizePcm16Streaming] 无法预知整段响度，仍保留逐块 RMS 均衡。
 */
object MobeiMastering {
    /** 整段目标响度（LUFS）。 */
    const val TARGET_LUFS: Double = -16.0

    /** 叠加到整段音频上的粉红噪声 RMS 电平（dBFS）。 */
    const val PINK_NOISE_RMS_DBFS: Double = -60.0

    private const val LIMITER_KNEE = 0.84f
    private const val LIMITER_HEADROOM = 0.145f // 与逐块后处理一致：渐近上限 0.985
    private const val OUTPUT_CEILING = 0.9995f
    private const val NOISE_FADE_SEC = 0.030f
    private const val NOISE_HPF_HZ = 80.0
    private const val PINK_SEED = 0x4D4F42454C4C494FL
    private const val SILENCE_PEAK = 1e-4f
    private const val SILENCE_LUFS = -60.0
    private const val LUFS_ABS_GATE = -70.0
    private const val LUFS_REL_GATE_LU = -10.0

    /** 计算 16-bit 单声道 PCM 的整段积分响度（LUFS）；全静音或非法输入返回负无穷。 */
    @JvmStatic
    fun integratedLufs(pcm: ShortArray, sampleRate: Int): Double {
        if (pcm.isEmpty() || sampleRate <= 0) return Double.NEGATIVE_INFINITY
        val x = FloatArray(pcm.size) { pcm[it] / 32768f }
        return integratedLufs(x, sampleRate)
    }

    internal fun integratedLufs(samples: FloatArray, sampleRate: Int): Double {
        val n = samples.size
        if (n == 0 || sampleRate <= 0) return Double.NEGATIVE_INFINITY
        val kw = kWeight(samples, sampleRate)
        // 与 libebur128 一致：以 100ms 为粒度，400ms 块、75% 重叠
        val step = ((sampleRate + 5) / 10).coerceAtLeast(1)
        val block = step * 4
        val blockZ = ArrayList<Double>()
        if (n < block) {
            var sum = 0.0
            for (i in 0 until n) {
                val v = kw[i].toDouble()
                sum += v * v
            }
            blockZ.add(sum / n)
        } else {
            var start = 0
            while (start + block <= n) {
                var sum = 0.0
                val end = start + block
                for (i in start until end) {
                    val v = kw[i].toDouble()
                    sum += v * v
                }
                blockZ.add(sum / block)
                start += step
            }
        }
        if (blockZ.isEmpty()) return Double.NEGATIVE_INFINITY

        val absThresh = 10.0.pow((LUFS_ABS_GATE + 0.691) / 10.0)
        var sum = 0.0
        var count = 0
        for (z in blockZ) {
            if (z > absThresh) {
                sum += z
                count++
            }
        }
        if (count == 0) return Double.NEGATIVE_INFINITY
        val relThresh = (sum / count) * 10.0.pow(LUFS_REL_GATE_LU / 10.0)
        sum = 0.0
        count = 0
        for (z in blockZ) {
            if (z > absThresh && z > relThresh) {
                sum += z
                count++
            }
        }
        if (count == 0) return Double.NEGATIVE_INFINITY
        return -0.691 + 10.0 * log10(sum / count)
    }

    /**
     * 对整段 PCM 做母带处理：整体响度归一到 [TARGET_LUFS] + 软膝限幅，再叠加 -60 dBFS 粉红噪声底。
     * 输入近乎静音或过短导致无法测出响度时原样返回（不叠加噪声）。
     */
    @JvmStatic
    fun masterWholeClip(pcm: ShortArray, sampleRate: Int): ShortArray {
        if (pcm.isEmpty() || sampleRate <= 0) return pcm.copyOf()
        val n = pcm.size
        val x = FloatArray(n) { pcm[it] / 32768f }
        var peak = 0f
        for (v in x) {
            val a = abs(v)
            if (a > peak) peak = a
        }
        if (peak < SILENCE_PEAK) return pcm.copyOf()
        val sourceLufs = integratedLufs(x, sampleRate)
        if (!sourceLufs.isFinite() || sourceLufs < SILENCE_LUFS) return pcm.copyOf()

        var gain = 10.0.pow((TARGET_LUFS - sourceLufs) / 20.0).coerceIn(0.05, 32.0)
        var best: FloatArray? = null
        var bestErr = Double.MAX_VALUE
        for (iter in 0 until 6) {
            val work = FloatArray(n) { (x[it] * gain).toFloat() }
            softLimitInPlace(work)
            val measured = integratedLufs(work, sampleRate)
            val err = TARGET_LUFS - measured
            if (err.isFinite() && abs(err) < bestErr) {
                bestErr = abs(err)
                best = work
            }
            if (!err.isFinite() || abs(err) <= 0.03) break
            gain = (gain * 10.0.pow(err / 20.0)).coerceIn(0.05, 32.0)
        }
        val mastered = best ?: FloatArray(n) { (x[it] * gain.toFloat()).toFloat() }

        val noise = pinkNoise(n, sampleRate, PINK_SEED)
        val out = ShortArray(n)
        for (i in 0 until n) {
            var v = mastered[i] + noise[i]
            if (v > OUTPUT_CEILING) v = OUTPUT_CEILING else if (v < -OUTPUT_CEILING) v = -OUTPUT_CEILING
            out[i] = (v * 32767f).roundToInt().coerceIn(-32768, 32767).toShort()
        }
        return out
    }

    /**
     * 生成确定性粉红噪声（RMS 精确归一到 [PINK_NOISE_RMS_DBFS]，80 Hz 高通，首尾 30 ms 余弦淡入淡出）。
     * 同一 seed 在不同平台/次运行输出完全一致。
     */
    internal fun pinkNoise(count: Int, sampleRate: Int, seed: Long = PINK_SEED): FloatArray {
        if (count <= 0) return FloatArray(0)
        val raw = FloatArray(count)
        // SplitMix64 白噪声 -> Paul Kellet 粉红滤波
        var state = seed
        var b0 = 0.0
        var b1 = 0.0
        var b2 = 0.0
        var b3 = 0.0
        var b4 = 0.0
        var b5 = 0.0
        var b6 = 0.0
        val inv53 = 1.0 / (1L shl 53).toDouble()
        for (i in 0 until count) {
            state += -0x61C8864680B583EBL // 0x9E3779B97F4A7C15
            var z = state
            z = (z xor (z ushr 30)) * -0x40A7B892E31B1A47L // 0xBF58476D1CE4E5B9
            z = (z xor (z ushr 27)) * -0x6B2FB644ECCEEE15L // 0x94D049BB133111EB
            z = z xor (z ushr 31)
            val white = ((z ushr 11).toDouble() * inv53) * 2.0 - 1.0
            b0 = 0.99886 * b0 + white * 0.0555179
            b1 = 0.99332 * b1 + white * 0.0750759
            b2 = 0.96900 * b2 + white * 0.1538520
            b3 = 0.86650 * b3 + white * 0.3104856
            b4 = 0.55000 * b4 + white * 0.5329522
            b5 = -0.7616 * b5 - white * 0.0168980
            raw[i] = (b0 + b1 + b2 + b3 + b4 + b5 + b6 + white * 0.5362).toFloat()
            b6 = white * 0.115926
        }

        // 二阶高通（RBJ HPF，Q=0.707），切掉粉红噪声在 80 Hz 以下堆积的次声能量
        run {
            val w0 = 2.0 * PI * NOISE_HPF_HZ / sampleRate
            val cosW = cos(w0)
            val alpha = sin(w0) / (2.0 * sqrt(0.5))
            val a0 = 1.0 + alpha
            val c0 = (1.0 + cosW) / 2.0 / a0
            val c1 = -(1.0 + cosW) / a0
            val c2 = c0
            val a1 = -2.0 * cosW / a0
            val a2 = (1.0 - alpha) / a0
            var z1 = 0.0
            var z2 = 0.0
            for (i in 0 until count) {
                val v = raw[i].toDouble()
                val y = c0 * v + z1
                z1 = c1 * v - a1 * y + z2
                z2 = c2 * v - a2 * y
                raw[i] = y.toFloat()
            }
        }

        val fade = min((sampleRate * NOISE_FADE_SEC).toInt().coerceAtLeast(1), count / 2)
        if (fade > 0) {
            for (i in 0 until fade) {
                val g = (0.5 * (1.0 - cos(PI * i / fade))).toFloat()
                raw[i] *= g
                raw[count - 1 - i] *= g
            }
        }

        var sqSum = 0.0
        for (v in raw) sqSum += v.toDouble() * v.toDouble()
        val rms = sqrt(sqSum / count)
        if (rms > 1e-12) {
            val targetRms = 10.0.pow(PINK_NOISE_RMS_DBFS / 20.0)
            val g = (targetRms / rms).toFloat()
            for (i in 0 until count) raw[i] *= g
        }
        return raw
    }

    /** C1 连续软膝限幅（原地）：|x|<=knee 时透明，超过后以 tanh 渐近到 knee+headroom。 */
    internal fun softLimitInPlace(x: FloatArray, knee: Float = LIMITER_KNEE, headroom: Float = LIMITER_HEADROOM) {
        for (i in x.indices) {
            val v = x[i]
            val a = abs(v)
            if (a > knee) {
                val soft = knee + headroom * tanh(((a - knee) / headroom).toDouble()).toFloat()
                x[i] = if (v >= 0f) soft else -soft
            }
        }
    }

    /** libebur128 推导的 BS.1770 K 加权：高架（~1682 Hz，+4 dB）+ RLB 高通（~38 Hz），系数按采样率实时推导。 */
    private fun kWeight(samples: FloatArray, sampleRate: Int): FloatArray {
        val n = samples.size
        val fs = sampleRate.toDouble()
        val shelfOut = FloatArray(n)
        run {
            val f0 = 1681.974450955533
            val g = 3.999843853973347
            val q = 0.7071752369554196
            val k = tan(PI * f0 / fs)
            val vh = 10.0.pow(g / 20.0)
            val vb = vh.pow(0.4996667741545416)
            val a0 = 1.0 + k / q + k * k
            val b0 = (vh + vb * k / q + k * k) / a0
            val b1 = 2.0 * (k * k - vh) / a0
            val b2 = (vh - vb * k / q + k * k) / a0
            val a1 = 2.0 * (k * k - 1.0) / a0
            val a2 = (1.0 - k / q + k * k) / a0
            var z1 = 0.0
            var z2 = 0.0
            for (i in 0 until n) {
                val x = samples[i].toDouble()
                val y = b0 * x + z1
                z1 = b1 * x - a1 * y + z2
                z2 = b2 * x - a2 * y
                shelfOut[i] = y.toFloat()
            }
        }
        val out = FloatArray(n)
        run {
            val f0 = 38.13547087602444
            val q = 0.5003270373238773
            val k = tan(PI * f0 / fs)
            val a0 = 1.0 + k / q + k * k
            val b0 = 1.0 / a0
            val b1 = -2.0 / a0
            val b2 = 1.0 / a0
            val a1 = 2.0 * (k * k - 1.0) / a0
            val a2 = (1.0 - k / q + k * k) / a0
            var z1 = 0.0
            var z2 = 0.0
            for (i in 0 until n) {
                val x = shelfOut[i].toDouble()
                val y = b0 * x + z1
                z1 = b1 * x - a1 * y + z2
                z2 = b2 * x - a2 * y
                out[i] = y.toFloat()
            }
        }
        return out
    }
}
